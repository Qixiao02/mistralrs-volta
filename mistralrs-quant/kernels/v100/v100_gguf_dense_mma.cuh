// Tensor-core dense GEMV for up to 8 tokens over the row-tiled byte planes: weights are the B operand of mma.m8n8k4 (one
// 32-row tile = one warp, lane = row), the activations of the tokens are the A operand, FP32 accumulation.
// Every coefficient is exactly the F16 value operand() would give, built without float<->int conversions where the
// format allows it: d * (1024 + p) - 1024 * d with a small integer p is one HFMA2 with a single rounding.
// Included by v100_gguf_iq.cu after its tables and EncodedBlock helpers, and by the standalone bench.
#pragma once
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace dense_mma {
constexpr int kWarp = 32;
constexpr int kBlockK = 256;
constexpr int kMaxTokens = 8;
constexpr int kCtaWarps = 4;
constexpr int kCtaThreads = kCtaWarps * kWarp;
constexpr int kMaxParts = 20;
constexpr int kSplitCounters = 320;
// Groups of a superblock the compiler unrolls together: fully unrolled they overflow the instruction cache.
constexpr int kGroupUnroll = 2;
// Resident CTAs per SM the kernels are compiled for.
constexpr int kMinCtasPerSm = 6;
constexpr uint32_t kBias1024 = 0x64006400u;  // two f16 lanes holding 1024.0
constexpr uint32_t kBias512 = 0x60006000u;   // two f16 lanes holding 512.0: 0x6000 | p is 512 + p / 2

struct Args {
    const uint8_t* weight;
    const half* input;
    void* output;
    uint32_t* split;
    uint64_t row_bytes;
    int n, k, tokens, f32_output, parts;
};

struct Acc {
    float even[8];
    float odd[8];
};

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// The step-th k quad of a block goes to alternating accumulator sets, so consecutive MMAs do not wait on each other.
__device__ __forceinline__ void mma_step(Acc& acc, int step, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    if (step & 1) mma884(acc.odd, a0, a1, b0, b1);
    else mma884(acc.even, a0, a1, b0, b1);
}

__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// Two f32 values rounded to f16 (to nearest even) into the low and high lanes.
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    return uint32_t(__half_as_ushort(__float2half_rn(lo))) | (uint32_t(__half_as_ushort(__float2half_rn(hi))) << 16);
}

// f16 of the integer v < 1024 in both lanes.
__device__ __forceinline__ uint32_t half_int(uint32_t v) {
    uint32_t r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"((v * 0x00010001u) | kBias1024), "r"(kBias1024));
    return r;
}

// Token of the lane in the quad-pair fragments of m8n8k4.
__device__ __forceinline__ int fragment_token(int lane) { return (lane & 3) + 4 * (lane >> 4); }

__device__ __forceinline__ int fragment_output_token(int lane, int reg) {
    return 4 * (lane >> 4) + 2 * ((reg >> 1) & 1) + (lane & 1);
}

__device__ __forceinline__ int fragment_output_row(int lane, int reg) {
    return 4 * ((lane >> 2) & 3) + 2 * ((lane >> 1) & 1) + (reg & 1) + 16 * (reg >> 2);
}

template <int MPad>
__device__ __forceinline__ int fragment_reduce_index(int warp, int lane, int reg) {
    if constexpr (MPad == kMaxTokens) return (warp * kMaxTokens + reg) * kWarp + lane;
    constexpr int lanes_per_reg = MPad == 1 ? kWarp / 4 : kWarp / 2;
    const int compact_reg = MPad < 4 ? (reg & 1) | ((reg >> 1) & 2) : reg;
    const int compact_lane = MPad == 1 ? lane >> 1 : lane & (kWarp / 2 - 1);
    return warp * MPad * kWarp + compact_reg * lanes_per_reg + compact_lane;
}

// Sign bits of four consecutive elements (the low or high nibble of a sign byte) as bit 15 of the two f16 lanes of each pair.
// The two shifted copies of the byte never overlap, so a multiply does both shifts and the mask keeps only the sign bits.
__device__ __forceinline__ uint32_t sign_mask01(uint32_t byte, int high) {
    return (byte * (high ? 0x04000800u : 0x40008000u)) & 0x80008000u;
}
__device__ __forceinline__ uint32_t sign_mask23(uint32_t byte, int high) {
    return (byte * (high ? 0x01000200u : 0x10002000u)) & 0x80008000u;
}

// The eighth sign bit of a 7-bit sign field is the parity of the other seven.
__device__ __forceinline__ uint32_t with_parity(uint32_t sign7) { return sign7 | ((__popc(sign7) & 1) << 7); }

// The activations of a K range as [k/4][MPad] uint2 (the token index wraps modulo MPad, so for fewer tokens the
// surplus A rows of the fragment repeat real ones and their outputs are never read): a lane's A fragment is one
// conflict-free 8-byte load.
template <int MPad>
__device__ __forceinline__ void stage_activations(const Args& a, int k_begin, int k_count, uint2* xs) {
    const int quads = k_count / 4;
    for (int i = threadIdx.x; i < quads * MPad; i += kCtaThreads) {
        const int quad = i / MPad, token = i % MPad;
        uint2 value = make_uint2(0u, 0u);
        if (token < a.tokens)
            value = *reinterpret_cast<const uint2*>(a.input + uint64_t(token) * a.k + k_begin + quad * 4);
        xs[i] = value;
    }
}

// Writes this lane's accumulators to the tile's partial slot of `part`: (token, row) of register `reg`.
__device__ __forceinline__ void store_partials(const Acc& acc, float* slot, int lane, int tokens) {
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) {
        const int token = fragment_output_token(lane, reg);
        const int row = fragment_output_row(lane, reg);
        if (token < tokens) slot[token * kWarp + row] = acc.even[reg] + acc.odd[reg];
    }
}

// The tile's last warp to arrive sums the parts in order and writes the output.
__device__ __forceinline__ void store_outputs(const Args& a, int tile, const Acc& acc, int lane) {
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) {
        const int token = fragment_output_token(lane, reg);
        const int row = tile * kWarp + fragment_output_row(lane, reg);
        if (token < a.tokens && row < a.n) {
            const float sum = acc.even[reg] + acc.odd[reg];
            if (a.f32_output) static_cast<float*>(a.output)[uint64_t(token) * a.n + row] = sum;
            else static_cast<half*>(a.output)[uint64_t(token) * a.n + row] = __float2half_rn(sum);
        }
    }
}

// Sums the parts of one tile's slot in order: all of a token's loads are issued before the first add.
__device__ __forceinline__ float sum_parts(const float* slot, int token, int lane, int parts) {
    float v[kMaxParts];
#pragma unroll
    for (int w = 0; w < kMaxParts; ++w)
        if (w < parts) v[w] = __ldcg(slot + (w * kMaxTokens + token) * kWarp + lane);
    float sum = v[0];
#pragma unroll
    for (int w = 1; w < kMaxParts; ++w)
        if (w < parts) sum += v[w];
    return sum;
}

__device__ __forceinline__ void finish_tile(const Args& a, int tile, int part, const Acc& acc, int lane) {
    if (a.parts == 1) {
        store_outputs(a, tile, acc, lane);
        return;
    }
    uint32_t* counter = a.split + tile;
    float* partials = reinterpret_cast<float*>(a.split + kSplitCounters) + uint64_t(tile) * kMaxParts * kMaxTokens * kWarp;
    store_partials(acc, partials + part * kMaxTokens * kWarp, lane, a.tokens);
    __threadfence();
    __syncwarp();
    uint32_t last = 0;
    if (lane == 0) last = atomicAdd(counter, 1u) == uint32_t(a.parts - 1);
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    const int row = tile * kWarp + lane;
    for (int t = 0; t < a.tokens; ++t) {
        const float sum = sum_parts(partials, t, lane, a.parts);
        if (row < a.n) {
            if (a.f32_output) static_cast<float*>(a.output)[uint64_t(t) * a.n + row] = sum;
            else static_cast<half*>(a.output)[uint64_t(t) * a.n + row] = __float2half_rn(sum);
        }
    }
    if (lane == 0) *counter = 0;
}

// Every format is one superblock of 256 elements per block() call: `bp` is the lane's byte at plane 0 of the block (planes
// are 32 bytes apart), `xs_lane` the lane's activations from the block's first quad.
// Byte `plane` of the lane's row in the block at `src`.
__device__ __forceinline__ uint32_t plane_byte(const uint8_t* src, int plane) { return uint32_t(__ldg(src + plane * kWarp)); }

// Every format keeps the loads of the next group (the next block's first group after the last) in flight while the current
// group is consumed, and its State carries the block's header and first group in from the previous call.
struct Iq3S {
    static constexpr int kBytes = 110;
    static constexpr int kTableBytes = 512 * 8;
    static_assert(kCtaThreads * 4 == 512, "four table entries per thread");

    // 512 entries of two words, the four grid magnitudes as f16-lane integers [m0 | m1 << 16], [m2 | m3 << 16].
    __device__ __forceinline__ static void init_tables(uint32_t* table) {
        uint32_t grid[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            grid[j] = *reinterpret_cast<const uint32_t*>(iq_codebooks + 15360 + 4 * (threadIdx.x + j * kCtaThreads));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = threadIdx.x + j * kCtaThreads;
            *reinterpret_cast<uint2*>(table + i * 2) = make_uint2(prmt(grid[j], 0u, 0x4140u), prmt(grid[j], 0u, 0x4342u));
        }
    }

    struct Group {
        uint32_t qs[8], qh, sg[4];
    };
    struct Header {
        uint32_t d_bits, scales;  // the four scale bytes, group g's nibble at bit 4 g
    };
    struct State {
        Header header;
        Group group;
    };

    __device__ __forceinline__ static Header load_header(const uint8_t* src) {
        Header h;
        h.d_bits = plane_byte(src, 0) | (plane_byte(src, 1) << 8);
        h.scales = plane_byte(src, 106) | (plane_byte(src, 107) << 8) | (plane_byte(src, 108) << 16) | (plane_byte(src, 109) << 24);
        return h;
    }

    __device__ __forceinline__ static Group load_group(const uint8_t* src, int g) {
        const uint8_t* qs = src + g * (8 * kWarp);
        const uint8_t* qh = src + g * kWarp;
        const uint8_t* sg = src + g * (4 * kWarp);
        Group r;
#pragma unroll
        for (int c = 0; c < 8; ++c) r.qs[c] = plane_byte(qs, 2 + c);
        r.qh = plane_byte(qh, 66);
#pragma unroll
        for (int o = 0; o < 4; ++o) r.sg[o] = plane_byte(sg, 74 + o);
        return r;
    }

    __device__ __forceinline__ static State load_first(const uint8_t* src) { return State{load_header(src), load_group(src, 0)}; }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t* next, const uint32_t* table,
                                                 const uint2* xs_lane, Acc& acc, State& st) {
        const uint32_t d2 = st.header.d_bits | (st.header.d_bits << 16);
        const uint32_t nd2 = hmul2(d2, 0xe400e400u);  // -1024 * d in both lanes
        Header next_header = st.header;
        Group cur = st.group;
#pragma unroll kGroupUnroll
        for (int g = 0; g < 8; ++g) {
            const bool last = g == 7;
            const Group following = load_group(last ? next : bp, last ? 0 : g + 1);
            if (last) next_header = load_header(next);
            const uint32_t s = 1 + 2 * ((st.header.scales >> (4 * g)) & 15);
            const uint2* xg = xs_lane + g * 8 * MPad;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t idx = cur.qs[c] | ((cur.qh << (8 - c)) & 0x100u);
                const uint2 e = *reinterpret_cast<const uint2*>(table + idx * 2);
                const uint32_t c01 = hfma2(d2, e.x * s + kBias1024, nd2) ^ sign_mask01(cur.sg[c >> 1], c & 1);
                const uint32_t c23 = hfma2(d2, e.y * s + kBias1024, nd2) ^ sign_mask23(cur.sg[c >> 1], c & 1);
                const uint2 x = xg[c * MPad];
                mma_step(acc, c, x.x, x.y, c01, c23);
            }
            cur = following;
        }
        st.header = next_header;
        st.group = cur;
    }
};

struct Iq3Xxs {
    static constexpr int kBytes = 98;
    static constexpr int kTableBytes = 256 * 8;
    static_assert(kCtaThreads * 2 == 256, "two table entries per thread");

    // The grid magnitudes are 2 * {2, 6, 10, 14, 18, 22, 26, 31}; the table holds half of them, and for the integer
    // p = (2 s + 1) * (g / 2) < 1024 the coefficient is d * p / 2 = d * ((512 + p / 2) - 512): half(0x6000 | p) is exactly
    // 512 + p / 2.
    __device__ __forceinline__ static void init_tables(uint32_t* table) {
        uint32_t grid[2];
#pragma unroll
        for (int j = 0; j < 2; ++j)
            grid[j] = *reinterpret_cast<const uint32_t*>(iq_codebooks + 14336 + 4 * (threadIdx.x + j * kCtaThreads));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = threadIdx.x + j * kCtaThreads;
            const uint32_t halves = (grid[j] >> 1) & 0x7f7f7f7fu;
            *reinterpret_cast<uint2*>(table + i * 2) = make_uint2(prmt(halves, 0u, 0x4140u), prmt(halves, 0u, 0x4342u));
        }
    }

    struct Group {
        uint32_t idx[8], meta;
    };
    struct State {
        uint32_t d_bits;
        Group group;
    };

    __device__ __forceinline__ static uint32_t load_d(const uint8_t* src) { return plane_byte(src, 0) | (plane_byte(src, 1) << 8); }

    __device__ __forceinline__ static Group load_group(const uint8_t* src, int g) {
        const uint8_t* idx = src + g * (8 * kWarp);
        const uint8_t* meta = src + g * (4 * kWarp);
        Group r;
#pragma unroll
        for (int c = 0; c < 8; ++c) r.idx[c] = plane_byte(idx, 2 + c);
        r.meta = plane_byte(meta, 66) | (plane_byte(meta, 67) << 8) | (plane_byte(meta, 68) << 16) | (plane_byte(meta, 69) << 24);
        return r;
    }

    __device__ __forceinline__ static State load_first(const uint8_t* src) { return State{load_d(src), load_group(src, 0)}; }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t* next, const uint32_t* table,
                                                 const uint2* xs_lane, Acc& acc, State& st) {
        const uint32_t d2 = st.d_bits | (st.d_bits << 16);
        const uint32_t nd2 = hmul2(d2, 0xe000e000u);  // -512 * d
        uint32_t next_d = st.d_bits;
        Group cur = st.group;
#pragma unroll kGroupUnroll
        for (int g = 0; g < 8; ++g) {
            const bool last = g == 7;
            const Group following = load_group(last ? next : bp, last ? 0 : g + 1);
            if (last) next_d = load_d(next);
            const uint32_t s = 2 * (cur.meta >> 28) + 1;
            const uint2* xg = xs_lane + g * 8 * MPad;
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const uint32_t sb = with_parity((cur.meta >> (7 * o)) & 127u);
#pragma unroll
                for (int pr = 0; pr < 2; ++pr) {
                    const int c = o * 2 + pr;
                    const uint2 e = *reinterpret_cast<const uint2*>(table + cur.idx[c] * 2);
                    const uint32_t c01 = hfma2(d2, e.x * s + kBias512, nd2) ^ sign_mask01(sb, pr);
                    const uint32_t c23 = hfma2(d2, e.y * s + kBias512, nd2) ^ sign_mask23(sb, pr);
                    const uint2 x = xg[c * MPad];
                    mma_step(acc, c, x.x, x.y, c01, c23);
                }
            }
            cur = following;
        }
        st.d_bits = next_d;
        st.group = cur;
    }
};

// IQ2_XXS (Kind 0), IQ2_XS (Kind 1) and IQ2_S (Kind 2): 8-element codewords over the grid {8, 25, 43}, so a coefficient is
// d * (2 l + 1) * (g / 8) with g / 8 = 1, 3.125, 5.375: (2 l + 1) * (g / 8) has at most 11 significant bits, and the
// product with d is one HMUL2 with a single rounding. Per scale the three class coefficients are built once, and each
// element pair then picks its two with one PRMT whose selector the grid table stores.
template <int Kind>
struct Iq2 {
    static constexpr int kBytes = Kind == 0 ? 66 : Kind == 1 ? 74 : 82;
    static constexpr int kEntries = Kind == 0 ? 256 : Kind == 1 ? 512 : 1024;
    static constexpr int kGridOffset = Kind == 0 ? 0 : Kind == 1 ? 2048 : 6144;
    static constexpr int kTableBytes = kEntries * 8;
    static constexpr int kEntriesPerThread = kEntries / kCtaThreads;

    // Two words per grid entry: the PRMT selectors of its element pairs, pairs 0 and 1 in the first word, 2 and 3 in the
    // second. The grid values 8, 25 and 43 are class (value >> 4) = 0, 1, 2, whose coefficient sits at bytes 2 c and 2 c + 1
    // of the class registers.
    __device__ __forceinline__ static void init_tables(uint32_t* table) {
        uint2 grid[kEntriesPerThread];
#pragma unroll
        for (int j = 0; j < kEntriesPerThread; ++j)
            grid[j] = *reinterpret_cast<const uint2*>(iq_codebooks + kGridOffset + 8 * (threadIdx.x + j * kCtaThreads));
#pragma unroll
        for (int j = 0; j < kEntriesPerThread; ++j) {
            const int i = threadIdx.x + j * kCtaThreads;
            const uint32_t lo = ((grid[j].x >> 4) & 0x0f0f0f0fu) * 0x22u + 0x10101010u;
            const uint32_t hi = ((grid[j].y >> 4) & 0x0f0f0f0fu) * 0x22u + 0x10101010u;
            *reinterpret_cast<uint2*>(table + i * 2) = make_uint2(lo, hi);
        }
    }

    // index: grid entries of the group's four codewords, sign: their sign bytes, scale: Kind 0 the level source of the
    // whole group, otherwise the byte whose nibbles are the levels of the codeword pairs.
    struct Group {
        uint32_t index[4], sign[4], scale;
    };
    struct State {
        uint32_t d_bits;
        Group group;
    };

    __device__ __forceinline__ static uint32_t load_d(const uint8_t* src) { return plane_byte(src, 0) | (plane_byte(src, 1) << 8); }

    __device__ __forceinline__ static Group load_group(const uint8_t* src, int g) {
        Group r;
        if (Kind == 0) {
            const uint8_t* p = src + g * (8 * kWarp);
            const uint32_t meta = plane_byte(p, 6) | (plane_byte(p, 7) << 8) | (plane_byte(p, 8) << 16) | (plane_byte(p, 9) << 24);
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                r.index[o] = plane_byte(p, 2 + o);
                r.sign[o] = with_parity((meta >> (7 * o)) & 127u);
            }
            r.scale = meta >> 28;
        } else if (Kind == 1) {
            const uint8_t* p = src + g * (8 * kWarp);
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const uint32_t code = plane_byte(p, 2 + 2 * o) | (plane_byte(p, 3 + 2 * o) << 8);
                r.index[o] = code & 511u;
                r.sign[o] = with_parity(code >> 9);
            }
            r.scale = plane_byte(src + g * kWarp, 66);
        } else {
            const uint8_t* qs = src + g * (4 * kWarp);
            const uint32_t high = plane_byte(src + g * kWarp, 66);
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                r.index[o] = plane_byte(qs, 2 + o) | (((high >> (2 * o)) & 3u) << 8);
                r.sign[o] = plane_byte(qs, 34 + o);
            }
            r.scale = plane_byte(src + g * kWarp, 74);
        }
        return r;
    }

    __device__ __forceinline__ static State load_first(const uint8_t* src) { return State{load_d(src), load_group(src, 0)}; }

    // The class coefficients of one scale: r0 = [C0 | C1 << 16], r1 = [C2 | C2 << 16], C_k = d * level * (g_k / 8).
    struct Levels {
        uint32_t r0, r1;
    };
    __device__ __forceinline__ static Levels levels(uint32_t d2, uint32_t level) {
        const uint32_t l2 = half_int(level);
        Levels r;
        r.r0 = hmul2(d2, hmul2(l2, 0x42403c00u));
        r.r1 = hmul2(d2, hmul2(l2, 0x45604560u));
        return r;
    }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t* next, const uint32_t* table,
                                                 const uint2* xs_lane, Acc& acc, State& st) {
        const uint32_t d2 = st.d_bits | (st.d_bits << 16);
        uint32_t next_d = st.d_bits;
        Group cur = st.group;
#pragma unroll kGroupUnroll
        for (int g = 0; g < 8; ++g) {
            const bool last = g == 7;
            const Group following = load_group(last ? next : bp, last ? 0 : g + 1);
            if (last) next_d = load_d(next);
            Levels lo, hi;
            if (Kind == 0) {
                lo = levels(d2, 2 * cur.scale + 1);
                hi = lo;
            } else {
                lo = levels(d2, 2 * (cur.scale & 15) + 1);
                hi = levels(d2, 2 * (cur.scale >> 4) + 1);
            }
            const uint2* xg = xs_lane + g * 8 * MPad;
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const Levels& lv = o < 2 ? lo : hi;
                const uint2 e = *reinterpret_cast<const uint2*>(table + cur.index[o] * 2);
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const uint32_t w = part ? e.y : e.x;
                    const uint32_t c01 = prmt(lv.r0, lv.r1, w) ^ sign_mask01(cur.sign[o], part);
                    const uint32_t c23 = prmt(lv.r0, lv.r1, w >> 16) ^ sign_mask23(cur.sign[o], part);
                    const uint2 x = xg[(o * 2 + part) * MPad];
                    mma_step(acc, o * 2 + part, x.x, x.y, c01, c23);
                }
            }
            cur = following;
        }
        st.d_bits = next_d;
        st.group = cur;
    }
};

// Signed int8 byte `i` of `v` as an int32.
template <int I>
__device__ __forceinline__ int sext_byte(uint32_t v) {
    return int(prmt(v, 0u, 0x8880u | (uint32_t(I) * 0x1111u)));
}

struct Iq4Xs {
    static constexpr int kBytes = 136;
    static constexpr int kTableBytes = 0;
    __device__ __forceinline__ static void init_tables(uint32_t*) {}

    // The 16 int8 values of kIq4 as four little-endian words.
    static constexpr uint32_t kKvA = 0xbfad9881u, kKvB = 0xf6eaddcfu, kKvC = 0x26190d01u, kKvD = 0x71594535u;

    // kv bytes for the four nibbles (one per byte, 0..15) of n4.
    __device__ __forceinline__ static uint32_t lookup(uint32_t n4) {
        const uint32_t low = n4 & 0x07070707u;
        const uint32_t w = low | (low >> 4);
        const uint32_t sel = prmt(w, 0u, 0x4420u);
        const uint32_t lo = prmt(kKvA, kKvB, sel);
        const uint32_t hi = prmt(kKvC, kKvD, sel);
        const uint32_t mask = ((n4 >> 3) & 0x01010101u) * 0xffu;
        return (lo & ~mask) | (hi & mask);
    }

    struct State {};
    __device__ __forceinline__ static State load_first(const uint8_t*) { return {}; }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t*, const uint32_t*, const uint2* xs_lane,
                                                 Acc& acc, State&) {
        auto at = [&](int i) { return uint32_t(__ldg(bp + i * kWarp)); };
        const uint32_t d_bits = at(0) | (at(1) << 8);
        const float d = __half2float(__ushort_as_half(uint16_t(d_bits)));
        const uint32_t scales_h = at(2) | (at(3) << 8);
        const uint32_t scales_l = at(4) | (at(5) << 8) | (at(6) << 16) | (at(7) << 24);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int local = int((scales_l >> (4 * g)) & 15) | int(((scales_h >> (2 * g)) & 3) << 4);
            const float dl = d * float(local - 32);
            const float offset = -dl * 12582912.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                // bytes 4q..4q+3 of the group's 16: low nibbles are elements 4q.., high nibbles 16 + 4q..
                const uint32_t packed = at(8 + g * 16 + q * 4) | (at(9 + g * 16 + q * 4) << 8) |
                                        (at(10 + g * 16 + q * 4) << 16) | (at(11 + g * 16 + q * 4) << 24);
#pragma unroll
                for (int half_nibble = 0; half_nibble < 2; ++half_nibble) {
                    const uint32_t kv = lookup((packed >> (4 * half_nibble)) & 0x0f0f0f0fu);
                    const float f0 = fmaf(dl, __int_as_float(0x4b400000 + sext_byte<0>(kv)), offset);
                    const float f1 = fmaf(dl, __int_as_float(0x4b400000 + sext_byte<1>(kv)), offset);
                    const float f2 = fmaf(dl, __int_as_float(0x4b400000 + sext_byte<2>(kv)), offset);
                    const float f3 = fmaf(dl, __int_as_float(0x4b400000 + sext_byte<3>(kv)), offset);
                    const int step = g * 8 + half_nibble * 4 + q;
                    const uint2 x = xs_lane[step * MPad];
                    mma_step(acc, step, x.x, x.y, pack_half2(f0, f1), pack_half2(f2, f3));
                }
            }
        }
    }
};

struct Q4K {
    static constexpr int kBytes = 144;
    static constexpr int kTableBytes = 0;
    __device__ __forceinline__ static void init_tables(uint32_t*) {}

    struct State {};
    __device__ __forceinline__ static State load_first(const uint8_t*) { return {}; }

    // Byte `i` of the three words holding block bytes 4..15, i in 0..11.
    __device__ __forceinline__ static uint32_t scale_byte(uint32_t w0, uint32_t w1, uint32_t w2, int i) {
        const uint32_t w = i < 4 ? w0 : i < 8 ? w1 : w2;
        return (w >> (8 * (i & 3))) & 0xffu;
    }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t*, const uint32_t*, const uint2* xs_lane,
                                                 Acc& acc, State&) {
        auto at = [&](int i) { return uint32_t(__ldg(bp + i * kWarp)); };
        const float d = __half2float(__ushort_as_half(uint16_t(at(0) | (at(1) << 8))));
        const float dmin = __half2float(__ushort_as_half(uint16_t(at(2) | (at(3) << 8))));
        const uint32_t w0 = at(4) | (at(5) << 8) | (at(6) << 16) | (at(7) << 24);
        const uint32_t w1 = at(8) | (at(9) << 8) | (at(10) << 16) | (at(11) << 24);
        const uint32_t w2 = at(12) | (at(13) << 8) | (at(14) << 16) | (at(15) << 24);
#pragma unroll 1
        for (int pr = 0; pr < 4; ++pr) {
            uint32_t packed[8];
#pragma unroll
            for (int u = 0; u < 8; ++u)
                packed[u] = at(16 + pr * 32 + u * 4) | (at(17 + pr * 32 + u * 4) << 8) | (at(18 + pr * 32 + u * 4) << 16) |
                            (at(19 + pr * 32 + u * 4) << 24);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * pr + h;
                const uint32_t scale = g < 4 ? scale_byte(w0, w1, w2, g) & 63
                                             : (scale_byte(w0, w1, w2, 4 + g) & 15) | ((scale_byte(w0, w1, w2, g - 4) >> 6) << 4);
                const uint32_t min = g < 4 ? scale_byte(w0, w1, w2, 4 + g) & 63
                                           : (scale_byte(w0, w1, w2, 4 + g) >> 4) | ((scale_byte(w0, w1, w2, g) >> 6) << 4);
                const float scaled = d * float(scale);
                const float offset = dmin * float(min);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t n4 = (packed[u] >> (4 * h)) & 0x0f0f0f0fu;
                    float f[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float q = __int_as_float(int(prmt(n4, 0x4b000000u, 0x7440u + i))) - 8388608.0f;
                        f[i] = __fsub_rn(__fmul_rn(scaled, q), offset);
                    }
                    const int step = pr * 16 + h * 8 + u;
                    const uint2 x = xs_lane[step * MPad];
                    mma_step(acc, u, x.x, x.y, pack_half2(f[0], f[1]), pack_half2(f[2], f[3]));
                }
            }
        }
    }
};

struct Q4KChunk {
    static constexpr int kBytes = Q4K::kBytes;
    static constexpr int kChunkBytes = sizeof(uint4);
    static constexpr int kChunks = kBytes / kChunkBytes;
    static constexpr int kTableBytes = 0;
    static_assert(kChunks == 9, "Q4_K has one header and eight payload chunks");

    __device__ __forceinline__ static void init_tables(uint32_t*) {}
    struct State {};
    __device__ __forceinline__ static State load_first(const uint8_t*) { return {}; }

    __device__ __forceinline__ static uint32_t pin(uint32_t v) {
        asm volatile("" : "+r"(v));
        return v;
    }

    __device__ __forceinline__ static uint4 load_chunk(const uint4* chunks, int chunk) {
        const uint4 v = __ldg(chunks + chunk * kWarp);
        // Keep all four words live so ptxas retains LDG.128.
        return make_uint4(pin(v.x), pin(v.y), pin(v.z), pin(v.w));
    }

    template <int MPad>
    __device__ __forceinline__ static void block(const uint8_t* bp, const uint8_t*, const uint32_t*, const uint2* xs_lane,
                                                 Acc& acc, State&) {
        const int lane = threadIdx.x % kWarp;
        // tile_dot's lane offset is in bytes; chunks use one uint4 per lane.
        const uint4* chunks = reinterpret_cast<const uint4*>(bp - lane) + lane;
        const uint4 head = load_chunk(chunks, 0);
        const float d = __half2float(__ushort_as_half(uint16_t(head.x)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(head.x >> 16)));
        const uint32_t w0 = head.y, w1 = head.z, w2 = head.w;
#pragma unroll 1
        for (int pr = 0; pr < 4; ++pr) {
            const uint4 lo = load_chunk(chunks, 1 + pr * 2);
            const uint4 hi = load_chunk(chunks, 2 + pr * 2);
            const uint32_t packed[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * pr + h;
                const uint32_t scale = g < 4 ? Q4K::scale_byte(w0, w1, w2, g) & 63
                                             : (Q4K::scale_byte(w0, w1, w2, 4 + g) & 15) |
                                                   ((Q4K::scale_byte(w0, w1, w2, g - 4) >> 6) << 4);
                const uint32_t min = g < 4 ? Q4K::scale_byte(w0, w1, w2, 4 + g) & 63
                                           : (Q4K::scale_byte(w0, w1, w2, 4 + g) >> 4) |
                                                 ((Q4K::scale_byte(w0, w1, w2, g) >> 6) << 4);
                const float scaled = d * float(scale);
                const float offset = dmin * float(min);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t n4 = (packed[u] >> (4 * h)) & 0x0f0f0f0fu;
                    float f[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float q = __int_as_float(int(prmt(n4, 0x4b000000u, 0x7440u + i))) - 8388608.0f;
                        f[i] = __fsub_rn(__fmul_rn(scaled, q), offset);
                    }
                    const int step = pr * 16 + h * 8 + u;
                    const uint2 x = xs_lane[step * MPad];
                    mma_step(acc, u, x.x, x.y, pack_half2(f[0], f[1]), pack_half2(f[2], f[3]));
                }
            }
        }
    }
};

// Shared memory of one tile CTA: the format tables, the activations of the CTA's K range, the warps' accumulators.
constexpr int kCtaMaxBlocks = 8;

// Superblocks one CTA part holds in shared memory at a time.
__host__ __device__ constexpr int cta_blocks(int blocks, int parts) {
    const int per_part = (blocks + parts - 1) / parts;
    return per_part < kCtaMaxBlocks ? per_part : kCtaMaxBlocks;
}
constexpr int reduce_bytes(int mpad) { return kCtaWarps * mpad * kWarp * int(sizeof(float)); }

constexpr int mpad_of(int tokens) { return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8; }

// Bytes of grid table the format of a GGML type keeps in shared memory.
__host__ __device__ constexpr int table_bytes_of(int type) {
    switch (type) {
    case 16: return Iq2<0>::kTableBytes;
    case 17: return Iq2<1>::kTableBytes;
    case 18: return Iq3Xxs::kTableBytes;
    case 21: return Iq3S::kTableBytes;
    case 22: return Iq2<2>::kTableBytes;
    default: return 0;
    }
}

// One 32-row tile over the blocks [b0, b1) of the CTA part, in chunks of kCtaMaxBlocks whose activations pass through
// shared memory; in each chunk the four warps take consecutive slices of the blocks. The accumulators of the warps are
// summed in warp order into the `out` of warp 0.
template <typename Format, int MPad>
__device__ __forceinline__ bool tile_dot(const Args& a, const uint8_t* weight, uint64_t row_bytes, int tile, int b0, int b1,
                                         uint32_t* table, uint2* xs, float* reduce, Acc& out) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const uint8_t* bp = weight + uint64_t(tile) * row_bytes * kWarp + lane;
    const uint2* xs_lane = xs + (fragment_token(lane) & (MPad - 1));
    Acc acc = {};
    for (int c0 = b0; c0 < b1; c0 += kCtaMaxBlocks) {
        const int c1 = c0 + kCtaMaxBlocks < b1 ? c0 + kCtaMaxBlocks : b1;
        const int nb = c1 - c0;
        const int w0 = c0 + warp * nb / kCtaWarps, w1 = c0 + (warp + 1) * nb / kCtaWarps;
        typename Format::State state;
        if (w0 < w1) state = Format::load_first(bp + uint64_t(w0) * Format::kBytes * kWarp);
        if (c0 == b0) Format::init_tables(table);
        else __syncthreads();
        stage_activations<MPad>(a, c0 * kBlockK, nb * kBlockK, xs);
        __syncthreads();
        for (int b = w0; b < w1; ++b)
            Format::template block<MPad>(bp + uint64_t(b) * Format::kBytes * kWarp,
                                         bp + uint64_t(b + 1 < w1 ? b + 1 : b) * Format::kBytes * kWarp, table,
                                         xs_lane + (b - c0) * 64 * MPad, acc, state);
    }
#pragma unroll
    for (int reg = 0; reg < 8; ++reg)
        if (MPad == kMaxTokens || fragment_output_token(lane, reg) < MPad)
            reduce[fragment_reduce_index<MPad>(warp, lane, reg)] = acc.even[reg] + acc.odd[reg];
    __syncthreads();
    if (warp != 0) return false;
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) {
        if (MPad != kMaxTokens && fragment_output_token(lane, reg) >= MPad) continue;
        float sum = reduce[fragment_reduce_index<MPad>(0, lane, reg)];
#pragma unroll
        for (int w = 1; w < kCtaWarps; ++w) sum += reduce[fragment_reduce_index<MPad>(w, lane, reg)];
        out.even[reg] = sum;
        out.odd[reg] = 0.0f;
    }
    return true;
}

// grid: (tiles, parts); a CTA is one 32-row tile over the blocks of its part.
template <typename Format, int MPad>
__global__ void __launch_bounds__(kCtaThreads, kMinCtasPerSm) iq_dense_mma(Args a) {
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* table = smem;
    uint2* xs = reinterpret_cast<uint2*>(smem + Format::kTableBytes / 4);
    const int blocks = a.k / kBlockK;
    float* reduce = reinterpret_cast<float*>(xs + cta_blocks(blocks, a.parts) * (kBlockK / 4) * MPad);
    const int part = blockIdx.y;
    const int tile = blockIdx.x;
    Acc out;
    if (tile_dot<Format, MPad>(a, a.weight, a.row_bytes, tile, part * blocks / a.parts, (part + 1) * blocks / a.parts, table,
                               xs, reduce, out))
        finish_tile(a, tile, part, out, threadIdx.x % kWarp);
}

template <typename Format, int MPad>
inline cudaError_t launch_mpad(const Args& a, cudaStream_t stream) {
    const int tiles = (a.n + kWarp - 1) / kWarp;
    const size_t smem = Format::kTableBytes + size_t(cta_blocks(a.k / kBlockK, a.parts)) * (kBlockK / 4) * MPad * sizeof(uint2) + reduce_bytes(MPad);
    iq_dense_mma<Format, MPad><<<dim3(tiles, a.parts), kCtaThreads, smem, stream>>>(a);
    return cudaGetLastError();
}

template <typename Format>
inline cudaError_t launch(const Args& a, cudaStream_t stream, int = 1) {
    switch (mpad_of(a.tokens)) {
    case 1: return launch_mpad<Format, 1>(a, stream);
    case 2: return launch_mpad<Format, 2>(a, stream);
    case 4: return launch_mpad<Format, 4>(a, stream);
    default: return launch_mpad<Format, 8>(a, stream);
    }
}

// Gate and up of one input (formats may differ) with silu(gate) * up as the epilogue; grid.z picks the projection.
struct GluArgs {
    const uint8_t* weight[2];
    const half* input;
    half* output;
    uint32_t* split;
    uint64_t row_bytes[2];
    int type[2];
    int n, k, tokens, parts;
    int chunk_mask = 0;
};

constexpr int kGluSlice = kMaxParts * kMaxTokens * kWarp;

__host__ __device__ constexpr int glu_table_bytes(int type0, int type1) {
    return table_bytes_of(type0) > table_bytes_of(type1) ? table_bytes_of(type0) : table_bytes_of(type1);
}

template <typename Format, int MPad>
__device__ __forceinline__ bool glu_dot(const GluArgs& a, const uint8_t* weight, uint64_t row_bytes, int tile, int b0, int b1,
                                        uint32_t* table, uint2* xs, float* reduce, Acc& out) {
    const Args x_args{nullptr, a.input, nullptr, nullptr, 0, a.n, a.k, a.tokens, 0, a.parts};
    return tile_dot<Format, MPad>(x_args, weight, row_bytes, tile, b0, b1, table, xs, reduce, out);
}

template <int MPad, bool Chunked>
__global__ void __launch_bounds__(kCtaThreads, kMinCtasPerSm) iq_dense_mma_glu(GluArgs a) {
    extern __shared__ __align__(16) uint32_t smem[];
    const int projection = blockIdx.z;
    const int type = projection ? a.type[1] : a.type[0];
    uint32_t* table = smem;
    uint2* xs = reinterpret_cast<uint2*>(smem + glu_table_bytes(a.type[0], a.type[1]) / 4);
    float* reduce = reinterpret_cast<float*>(xs + cta_blocks(a.k / kBlockK, a.parts) * (kBlockK / 4) * MPad);
    const uint8_t* weight = projection ? a.weight[1] : a.weight[0];
    const uint64_t row_bytes = projection ? a.row_bytes[1] : a.row_bytes[0];
    const int blocks = a.k / kBlockK;
    const int part = blockIdx.y;
    const int tile = blockIdx.x;
    const int b0 = part * blocks / a.parts, b1 = (part + 1) * blocks / a.parts;
    Acc out;
    bool holds;
    switch (type) {
    case 12:
        if constexpr (Chunked) {
            if (a.chunk_mask & (1 << projection))
                holds = glu_dot<Q4KChunk, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out);
            else
                holds = glu_dot<Q4K, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out);
        } else {
            holds = glu_dot<Q4K, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out);
        }
        break;
    case 16: holds = glu_dot<Iq2<0>, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    case 17: holds = glu_dot<Iq2<1>, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    case 18: holds = glu_dot<Iq3Xxs, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    case 21: holds = glu_dot<Iq3S, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    case 22: holds = glu_dot<Iq2<2>, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    default: holds = glu_dot<Iq4Xs, MPad>(a, weight, row_bytes, tile, b0, b1, table, xs, reduce, out); break;
    }
    if (!holds) return;
    const int lane = threadIdx.x % kWarp;
    uint32_t* counter = a.split + tile;
    float* gate_partials = reinterpret_cast<float*>(a.split + kSplitCounters) + uint64_t(tile) * 2 * kGluSlice;
    float* up_partials = gate_partials + kGluSlice;
    store_partials(out, (projection ? up_partials : gate_partials) + part * kMaxTokens * kWarp, lane, a.tokens);
    __threadfence();
    __syncwarp();
    uint32_t last = 0;
    if (lane == 0) last = atomicAdd(counter, 1u) == uint32_t(2 * a.parts - 1);
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    const int row = tile * kWarp + lane;
    for (int t = 0; t < a.tokens; ++t) {
        const float g = sum_parts(gate_partials, t, lane, a.parts);
        const float u = sum_parts(up_partials, t, lane, a.parts);
        if (row < a.n) {
            const half gh = __float2half_rn(g);
            const half uh = __float2half_rn(u);
            const float gv = __half2float(gh);
            const half act = __float2half_rn(gv / (1.0f + __expf(-gv)));
            a.output[uint64_t(t) * a.n + row] = __float2half_rn(__half2float(uh) * __half2float(act));
        }
    }
    if (lane == 0) *counter = 0;
}

template <int MPad>
inline cudaError_t launch_glu_mpad(const GluArgs& a, cudaStream_t stream) {
    const int tiles = (a.n + kWarp - 1) / kWarp;
    const size_t smem = glu_table_bytes(a.type[0], a.type[1]) + size_t(cta_blocks(a.k / kBlockK, a.parts)) * (kBlockK / 4) * MPad * sizeof(uint2) + reduce_bytes(MPad);
    if (a.chunk_mask != 0)
        iq_dense_mma_glu<MPad, true><<<dim3(tiles, a.parts, 2), kCtaThreads, smem, stream>>>(a);
    else
        iq_dense_mma_glu<MPad, false><<<dim3(tiles, a.parts, 2), kCtaThreads, smem, stream>>>(a);
    return cudaGetLastError();
}

inline cudaError_t launch_glu(const GluArgs& a, cudaStream_t stream) {
    switch (mpad_of(a.tokens)) {
    case 1: return launch_glu_mpad<1>(a, stream);
    case 2: return launch_glu_mpad<2>(a, stream);
    case 4: return launch_glu_mpad<4>(a, stream);
    default: return launch_glu_mpad<8>(a, stream);
    }
}
}  // namespace dense_mma
