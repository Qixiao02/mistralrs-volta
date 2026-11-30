// Tensor-core dense GEMV of up to 8 tokens for the DeepSeek-V4.1 projections on SM70: the Q5_K row-tiled byte planes of
// v100_gguf_iq.cu and the Q8_0 planes of v100_gguf_q8.cu. A 32-row tile is one warp (lane = row), the weights are the B operand
// of mma.m8n8k4, the activations of the tokens the A operand, FP32 accumulation. Every coefficient is exactly the F16 value
// operand() gives, and every token sums in one fixed order (units of a warp in order, warps of a CTA in order, parts in order)
// that depends on the plan alone, so M = 1..8 agree bit for bit as long as the plan is chosen from (n, k, groups).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace dsv41_dense {
constexpr int kWarp = 32;
constexpr int kMaxTokens = 8;
constexpr int kMaxWarps = 20;
constexpr int kMaxCtaThreads = kMaxWarps * kWarp;
constexpr int kMaxParts = 20;
// Tiles that own a counter and a partial slot in the split workspace (the layout of kSplitWords in v100_gguf_iq.cu).
constexpr int kSplitCounters = 320;
constexpr int kSumChunk = 5;
// Dynamic shared memory a launch may use without opting in.
constexpr size_t kMaxDefaultSmem = 48 * 1024;
// Elements of activations one CTA stages at a time, at most.
constexpr int kStageElements = 2048;
constexpr int kQ5kBlock = 256;
constexpr int kQ5kBytes = 176;
constexpr int kQ8Unit = 128;  // four Q8_0 blocks: the span of one scale vector
constexpr uint32_t kFloatMagic = 0x4b000000u;  // 2^23 as float bits: kFloatMagic | q is 2^23 + q for q < 2^23
constexpr float kFloatMagicValue = 8388608.0f;
constexpr uint32_t kNibbles = 0x0f0f0f0fu;
constexpr uint32_t kFifthBits = 0x10101010u;
constexpr uint32_t kHalfBias1024 = 0x64646464u;  // f16 1024.0 = 0x6400 in the high byte of every lane
constexpr uint32_t kHalfBias1152 = 0x64806480u;  // f16 1152.0 in both lanes
constexpr uint32_t kSignFlip = 0x80808080u;

struct Args {
    const uint8_t* weight;
    const uint8_t* aux;  // Q8_0: the scale vectors
    const half* input;   // [tokens][groups][k]
    void* output;        // [tokens][groups][n], f16 or f32
    uint32_t* split;
    uint64_t row_bytes;
    uint64_t group_bytes;
    int n, k, tokens, groups, f32_output, parts, slices;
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

// Consecutive k quads go to alternating accumulator sets, so back-to-back MMAs do not wait on each other.
__device__ __forceinline__ void mma_step(Acc& acc, int step, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    if (step & 1) mma884(acc.odd, a0, a1, b0, b1);
    else mma884(acc.even, a0, a1, b0, b1);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Two f32 values rounded to f16 (to nearest even) into the low and high lanes.
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float half_bits_to_float(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }

// Pins a loaded value in a register, so the compiler cannot reload it later instead of keeping it.
__device__ __forceinline__ uint32_t pinned(uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}

__device__ __forceinline__ uint4 pinned(uint4 v) {
    v.x = pinned(v.x);
    v.y = pinned(v.y);
    v.z = pinned(v.z);
    v.w = pinned(v.w);
    return v;
}

// Token of the lane in the quad-pair fragments of m8n8k4 (the A operand).
__device__ __forceinline__ int fragment_token(int lane) { return (lane & 3) + 4 * (lane >> 4); }

// Token of register `reg` in the D fragment of the lane.
__device__ __forceinline__ int fragment_out_token(int lane, int reg) { return 4 * (lane >> 4) + 2 * ((reg >> 1) & 1) + (lane & 1); }

// The activations of a K range as [k/4][MPad] uint2 (the token index wraps modulo MPad, so for fewer tokens the surplus A
// rows of the fragment repeat real ones and their outputs are never read): a lane's A fragment is one conflict-free load.
template <int MPad>
__device__ __forceinline__ void stage_activations(const half* x, uint64_t token_stride, int tokens, int k_begin, int k_count,
                                                  uint2* xs) {
    const int quads = k_count / 4;
    for (int i = threadIdx.x; i < quads * MPad; i += blockDim.x) {
        const int quad = i / MPad, token = i % MPad;
        uint2 value = make_uint2(0u, 0u);
        if (token < tokens) value = *reinterpret_cast<const uint2*>(x + uint64_t(token) * token_stride + k_begin + quad * 4);
        xs[i] = value;
    }
}

template <typename Format>
__device__ __forceinline__ void store_partials(const Acc& acc, float* slot, int lane, int tokens) {
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) {
        const int token = fragment_out_token(lane, reg);
        if (token < tokens) slot[token * kWarp + Format::out_row(lane, reg)] = acc.even[reg] + acc.odd[reg];
    }
}

__device__ __forceinline__ void store_value(void* output, int f32_output, uint64_t index, float sum) {
    if (f32_output) static_cast<float*>(output)[index] = sum;
    else static_cast<half*>(output)[index] = __float2half_rn(sum);
}

// Sums the parts of one tile's slot in order, the loads of kSumChunk parts in flight at a time.
__device__ __forceinline__ float sum_parts(const float* slot, int token, int lane, int parts) {
    float sum = 0.0f;
#pragma unroll
    for (int w0 = 0; w0 < kMaxParts; w0 += kSumChunk) {
        if (w0 >= parts) break;
        float v[kSumChunk];
#pragma unroll
        for (int i = 0; i < kSumChunk; ++i)
            if (w0 + i < parts) v[i] = __ldcg(slot + ((w0 + i) * kMaxTokens + token) * kWarp + lane);
#pragma unroll
        for (int i = 0; i < kSumChunk; ++i) {
            if (w0 + i < parts) sum = w0 + i == 0 ? v[i] : sum + v[i];
        }
    }
    return sum;
}

// The tile's last part to arrive sums the parts in order and writes the output rows of every token. Slot rows are laid out by
// `slot_row` (a function of the format's row mapping): the partial of tile row r sits at lane r.
template <typename Format>
__device__ __forceinline__ void finish_tile(const Args& a, int tile, int group, int part, const Acc& acc, int lane) {
    const uint64_t out_stride = uint64_t(a.groups) * a.n;
    if (a.parts == 1) {
#pragma unroll
        for (int reg = 0; reg < 8; ++reg) {
            const int token = fragment_out_token(lane, reg);
            const int row = tile * kWarp + Format::out_row(lane, reg);
            if (token < a.tokens && row < a.n)
                store_value(a.output, a.f32_output, uint64_t(token) * out_stride + uint64_t(group) * a.n + row,
                            acc.even[reg] + acc.odd[reg]);
        }
        return;
    }
    const int slot_tile = group * gridDim.x + tile;
    uint32_t* counter = a.split + slot_tile;
    float* partials =
        reinterpret_cast<float*>(a.split + kSplitCounters) + uint64_t(slot_tile) * kMaxParts * kMaxTokens * kWarp;
    store_partials<Format>(acc, partials + part * kMaxTokens * kWarp, lane, a.tokens);
    __threadfence();
    __syncwarp();
    uint32_t last = 0;
    if (lane == 0) last = atomicAdd(counter, 1u) == uint32_t(a.parts - 1);
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    const int row = tile * kWarp + lane;
    for (int t = 0; t < a.tokens; ++t) {
        const float sum = sum_parts(partials, t, lane, a.parts);
        if (row < a.n) store_value(a.output, a.f32_output, uint64_t(t) * out_stride + uint64_t(group) * a.n + row, sum);
    }
    if (lane == 0) *counter = 0;
}

// Byte `i` of the lane's row in the block at `bp` (planes are 32 bytes apart); constant `i` folds into the load address.
__device__ __forceinline__ uint32_t plane_byte(const uint8_t* bp, int i) { return uint32_t(__ldg(bp + i * kWarp)); }

__device__ __forceinline__ uint32_t plane_word(const uint8_t* bp, int i) {
    return plane_byte(bp, i) | (plane_byte(bp, i + 1) << 8) | (plane_byte(bp, i + 2) << 16) | (plane_byte(bp, i + 3) << 24);
}

// Q5_K: d, dmin (f16), 12 bytes of 6-bit scales and mins, 32 bytes of fifth bits, 128 bytes of nibbles. Element 32 g + l of
// the block is (nibble | bit g of qh[l] << 4) with scale sc[g] and min mn[g]; its coefficient is
// f16(d * sc[g] * q - dmin * mn[g]) with one f32 rounding, which fmaf(d * sc, q, -(dmin * mn)) reproduces because d * sc * q
// (at most 22 significant bits) and dmin * mn (at most 17) are exact in f32.
struct Q5K {
    static constexpr int kUnitK = kQ5kBlock;
    static constexpr int kBytes = kQ5kBytes;
    static constexpr int kScalesAt = 4;
    static constexpr int kHighAt = 16;
    static constexpr int kDataAt = 48;

    // Plane lane = tile row.
    __device__ __forceinline__ static int out_row(int lane, int reg) {
        return 4 * ((lane >> 2) & 3) + 2 * ((lane >> 1) & 1) + (reg & 1) + 16 * (reg >> 2);
    }

    // What a block needs besides its nibbles, kept in registers while the block decodes.
    struct Head {
        const uint8_t* bp;
        float d, dmin;
        uint32_t sc_lo, sc_hi, mn_lo, mn_hi;  // scales and mins of groups 0..3 and 4..7, one byte each
        uint32_t qh[8];
        uint32_t packed[8];  // the nibbles of the first pair of groups of the slice
    };

    __device__ __forceinline__ static Head load_head(const Args& a, const uint8_t* weight, int tile, int unit, int lane, int slice,
                                                     int slices) {
        Head h;
        h.bp = weight + (uint64_t(tile) * a.row_bytes + uint64_t(unit) * kBytes) * kWarp + lane;
        const uint8_t* bp = h.bp;
        const float d = half_bits_to_float(plane_byte(bp, 0) | (plane_byte(bp, 1) << 8));
        const float dmin = half_bits_to_float(plane_byte(bp, 2) | (plane_byte(bp, 3) << 8));
        const uint32_t w0 = plane_word(bp, kScalesAt), w1 = plane_word(bp, kScalesAt + 4), w2 = plane_word(bp, kScalesAt + 8);
        h.d = __uint_as_float(pinned(__float_as_uint(d)));
        h.dmin = __uint_as_float(pinned(__float_as_uint(dmin)));
        h.sc_lo = pinned(w0 & 0x3f3f3f3fu);
        h.mn_lo = pinned(w1 & 0x3f3f3f3fu);
        h.sc_hi = pinned((w2 & kNibbles) | ((w0 >> 2) & 0x30303030u));
        h.mn_hi = pinned(((w2 >> 4) & kNibbles) | ((w1 >> 2) & 0x30303030u));
#pragma unroll
        for (int u = 0; u < 8; ++u) h.qh[u] = pinned(plane_word(bp, kHighAt + 4 * u));
        const uint8_t* q = bp + (kDataAt + slice * (4 / slices) * 32) * kWarp;
#pragma unroll
        for (int u = 0; u < 8; ++u) h.packed[u] = pinned(plane_word(q, 4 * u));
        return h;
    }

    // The block's four pairs of groups, `slice` of `slices` equal runs of them; the nibbles of the next pair load while the
    // current one decodes.
    template <int MPad>
    __device__ __forceinline__ static void body(const Head& h, const uint2* xs_lane, Acc& acc, int slice, int slices) {
        const int per_slice = 4 / slices;
        const int first_pair = slice * per_slice, last_pair = (slice + 1) * per_slice;
        uint32_t packed[8], current[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) packed[u] = h.packed[u];
        // One group (eight quads) per pass, so the loop body stays small enough for the instruction cache.
#pragma unroll 1
        for (int group = 2 * first_pair; group < 2 * last_pair; ++group) {
            const int pr = group >> 1, half_index = group & 1;
            if (half_index == 0) {
#pragma unroll
                for (int u = 0; u < 8; ++u) current[u] = packed[u];
                if (pr + 1 < last_pair) {
                    const uint8_t* q = h.bp + (kDataAt + (pr + 1) * 32) * kWarp;
#pragma unroll
                    for (int u = 0; u < 8; ++u) packed[u] = pinned(plane_word(q, 4 * u));
                }
            }
            const uint32_t sc_word = pr < 2 ? h.sc_lo : h.sc_hi;
            const uint32_t mn_word = pr < 2 ? h.mn_lo : h.mn_hi;
            const uint32_t pick = 0x7440u + 2 * (pr & 1) + half_index;
            const float scaled = h.d * (__uint_as_float(prmt(sc_word, kFloatMagic, pick)) - kFloatMagicValue);
            const float neg_offset = -(h.dmin * (__uint_as_float(prmt(mn_word, kFloatMagic, pick)) - kFloatMagicValue));
            // Rotating qh left by 4 - g puts bit g of every byte at bit 4 of that byte.
            const int rotate = (4 - group) & 31;
            const int shift = 4 * half_index;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t fifth = __funnelshift_l(h.qh[u], h.qh[u], rotate) & kFifthBits;
                const uint32_t n4 = ((current[u] >> shift) & kNibbles) | fifth;
                float f[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    f[i] = fmaf(scaled, __uint_as_float(prmt(n4, kFloatMagic, 0x7440u + i)) - kFloatMagicValue, neg_offset);
                const uint2 x = xs_lane[(group * 8 + u) * MPad];
                mma_step(acc, u, x.x, x.y, pack_half2(f[0], f[1]), pack_half2(f[2], f[3]));
            }
        }
    }
};

// Q5_K in lane-contiguous chunks: per 32-row tile and block the 176 bytes of a row are eleven 16-byte chunks, chunk c of lane l at
// uint4 ((tile * blocks + block) * 11 + c) * 32 + l, so every load is one coalesced LDG.128 (a plane byte costs a load and a
// merge of its own). Chunk 0 is d, dmin and the scales, 1 and 2 the fifth bits, 3 + 2 p and 4 + 2 p the nibbles of pair p.
// The same coefficients as Q5K; `chunk_pack` converts the planes.
struct Q5Kv {
    static constexpr int kUnitK = kQ5kBlock;
    static constexpr int kChunks = kQ5kBytes / 16;
    static constexpr int kNibbleChunks = 3;

    __device__ __forceinline__ static int out_row(int lane, int reg) { return Q5K::out_row(lane, reg); }

    struct Head {
        const uint4* chunks;
        float d, dmin;
        uint32_t sc_lo, sc_hi, mn_lo, mn_hi;
        uint32_t qh[8];
        uint32_t packed[8];
    };

    __device__ __forceinline__ static void load_pair(const uint4* chunks, int pair, uint32_t (&packed)[8]) {
        const uint4 a = __ldg(chunks + (kNibbleChunks + 2 * pair) * kWarp);
        const uint4 b = __ldg(chunks + (kNibbleChunks + 2 * pair + 1) * kWarp);
        packed[0] = pinned(a.x);
        packed[1] = pinned(a.y);
        packed[2] = pinned(a.z);
        packed[3] = pinned(a.w);
        packed[4] = pinned(b.x);
        packed[5] = pinned(b.y);
        packed[6] = pinned(b.z);
        packed[7] = pinned(b.w);
    }

    __device__ __forceinline__ static Head load_head(const Args& a, const uint8_t* weight, int tile, int unit, int lane, int slice,
                                                     int slices) {
        Head h;
        const int blocks = a.k / kQ5kBlock;
        h.chunks = reinterpret_cast<const uint4*>(weight) + (uint64_t(tile) * blocks + unit) * kChunks * kWarp + lane;
        const uint4 head = pinned(__ldg(h.chunks));
        const uint4 high0 = pinned(__ldg(h.chunks + kWarp)), high1 = pinned(__ldg(h.chunks + 2 * kWarp));
        h.d = __uint_as_float(pinned(__float_as_uint(half_bits_to_float(head.x))));
        h.dmin = __uint_as_float(pinned(__float_as_uint(half_bits_to_float(head.x >> 16))));
        h.sc_lo = head.y & 0x3f3f3f3fu;
        h.mn_lo = head.z & 0x3f3f3f3fu;
        h.sc_hi = (head.w & kNibbles) | ((head.y >> 2) & 0x30303030u);
        h.mn_hi = ((head.w >> 4) & kNibbles) | ((head.z >> 2) & 0x30303030u);
        h.qh[0] = high0.x;
        h.qh[1] = high0.y;
        h.qh[2] = high0.z;
        h.qh[3] = high0.w;
        h.qh[4] = high1.x;
        h.qh[5] = high1.y;
        h.qh[6] = high1.z;
        h.qh[7] = high1.w;
        load_pair(h.chunks, slice * (4 / slices), h.packed);
        return h;
    }

    template <int MPad>
    __device__ __forceinline__ static void body(const Head& h, const uint2* xs_lane, Acc& acc, int slice, int slices) {
        const int per_slice = 4 / slices;
        const int first_pair = slice * per_slice, last_pair = (slice + 1) * per_slice;
        uint32_t packed[8], current[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) packed[u] = h.packed[u];
#pragma unroll 1
        for (int group = 2 * first_pair; group < 2 * last_pair; ++group) {
            const int pr = group >> 1, half_index = group & 1;
            if (half_index == 0) {
#pragma unroll
                for (int u = 0; u < 8; ++u) current[u] = packed[u];
                if (pr + 1 < last_pair) load_pair(h.chunks, pr + 1, packed);
            }
            const uint32_t sc_word = pr < 2 ? h.sc_lo : h.sc_hi;
            const uint32_t mn_word = pr < 2 ? h.mn_lo : h.mn_hi;
            const uint32_t pick = 0x7440u + 2 * (pr & 1) + half_index;
            const float scaled = h.d * (__uint_as_float(prmt(sc_word, kFloatMagic, pick)) - kFloatMagicValue);
            const float neg_offset = -(h.dmin * (__uint_as_float(prmt(mn_word, kFloatMagic, pick)) - kFloatMagicValue));
            const int rotate = (4 - group) & 31;
            const int shift = 4 * half_index;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t fifth = __funnelshift_l(h.qh[u], h.qh[u], rotate) & kFifthBits;
                const uint32_t n4 = ((current[u] >> shift) & kNibbles) | fifth;
                float f[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    f[i] = fmaf(scaled, __uint_as_float(prmt(n4, kFloatMagic, 0x7440u + i)) - kFloatMagicValue, neg_offset);
                const uint2 x = xs_lane[(group * 8 + u) * MPad];
                mma_step(acc, u, x.x, x.y, pack_half2(f[0], f[1]), pack_half2(f[2], f[3]));
            }
        }
    }
};

// Converts Q5_K planes (byte i of a row's block at (tile * row_bytes + block * 176 + i) * 32 + lane) into Q5Kv chunks.
__global__ void chunk_pack_kernel(const uint8_t* planes, uint4* chunks, uint64_t row_bytes, int tiles, int blocks) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = uint64_t(tiles) * blocks * Q5Kv::kChunks * kWarp;
    if (index >= total) return;
    const int lane = index % kWarp;
    const int chunk = (index / kWarp) % Q5Kv::kChunks;
    const uint64_t unit = index / kWarp / Q5Kv::kChunks;  // tile * blocks + block
    const uint64_t tile = unit / blocks, block = unit % blocks;
    const uint8_t* source = planes + (tile * row_bytes + block * kQ5kBytes + chunk * 16) * kWarp + lane;
    uint32_t words[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) words[w] = plane_word(source, 4 * w);
    chunks[index] = make_uint4(words[0], words[1], words[2], words[3]);
}

// Q8_0 in the planes of Q8Planes::pack: per 32-row tile and block of 32 elements two uint4 per lane (16 codes each, element
// order), per group of four blocks one uint4 of scale words (the f16 scale in both halves). A coefficient is f16(d * code),
// exactly the product of the sign-flipped code (an f16 integer) and the scale, rounded once.
struct Q8 {
    static constexpr int kUnitK = kQ8Unit;

    // The lane holds tile row ((lane >> 2) & 3) * 8 + (lane & 3) + 4 * (lane >> 4) of its 32 columns of the MMA.
    __device__ __forceinline__ static int out_row(int lane, int reg) {
        return 8 * ((lane >> 2) & 3) + (reg & 1) + 2 * ((lane >> 1) & 1) + 4 * (reg >> 2);
    }

    struct Head {
        uint4 scale;
        uint4 codes[8];
    };

    __device__ __forceinline__ static Head load_head(const Args& a, const uint8_t* codes_bytes, int tile, int unit, int lane, int, int) {
        const uint4* codes = reinterpret_cast<const uint4*>(codes_bytes);
        const uint4* scales = reinterpret_cast<const uint4*>(a.aux);
        const int units = a.k / kQ8Unit;
        Head h;
        h.scale = pinned(__ldg(scales + (uint64_t(tile) * units + unit) * kWarp + lane));
        const uint4* base = codes + (uint64_t(tile) * units + unit) * 8 * kWarp + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) h.codes[i] = pinned(__ldg(base + i * kWarp));
        return h;
    }

    __device__ __forceinline__ static uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

    // The unit's four blocks, `slice` of `slices` equal runs of them.
    template <int MPad>
    __device__ __forceinline__ static void body(const Head& h, const uint2* xs_lane, Acc& acc, int slice, int slices) {
        const int per_slice = 4 / slices;
#pragma unroll
        for (int block = 0; block < 4; ++block) {
            if (block / per_slice != slice) continue;
            const uint32_t scale = word(h.scale, block);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint32_t code = word(h.codes[2 * block + (m >> 2)], m & 3) ^ kSignFlip;
                const uint32_t c01 = hmul2(hsub2(prmt(code, kHalfBias1024, 0x4140u), kHalfBias1152), scale);
                const uint32_t c23 = hmul2(hsub2(prmt(code, kHalfBias1024, 0x4342u), kHalfBias1152), scale);
                const uint2 x = xs_lane[(block * 8 + m) * MPad];
                mma_step(acc, m, x.x, x.y, c01, c23);
            }
        }
    }
};

constexpr int mpad_of(int tokens) { return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8; }

// Units whose activations a CTA stages at a time: the most that fit kStageElements and give every warp the same number of
// (unit, slice) items in every full chunk.
template <typename Format>
__host__ __device__ constexpr int chunk_units(int warps, int slices) {
    const int most = kStageElements / Format::kUnitK;
    for (int c = most; c >= 1; --c)
        if (c * slices % warps == 0) return c;
    return most;
}

// Units one CTA part holds in shared memory at a time.
template <typename Format>
__host__ __device__ constexpr int cta_units(int units, int parts, int warps, int slices) {
    const int per_part = (units + parts - 1) / parts;
    return per_part < chunk_units<Format>(warps, slices) ? per_part : chunk_units<Format>(warps, slices);
}

__host__ __device__ constexpr size_t reduce_bytes(int warps) { return size_t(warps) * 8 * kWarp * sizeof(float); }

template <typename Format>
__host__ __device__ constexpr size_t smem_bytes(int units, int parts, int warps, int slices, int mpad) {
    return size_t(cta_units<Format>(units, parts, warps, slices)) * (Format::kUnitK / 4) * mpad * sizeof(uint2) + reduce_bytes(warps);
}

// One 32-row tile over the units [u0, u1) of the CTA part, in chunks whose activations pass through shared memory; a chunk's
// items are (unit, slice) pairs, item i = unit * slices + slice, and warp w takes items w, w + warps, ... The accumulators of
// the warps are summed in warp order into the `out` of warp 0.
template <typename Format, int MPad>
__device__ __forceinline__ bool tile_dot(const Args& a, const half* x, const uint8_t* weight, int tile, int u0, int u1, uint2* xs,
                                         float* reduce, Acc& out) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int warps = blockDim.x / kWarp;
    const uint64_t token_stride = uint64_t(a.groups) * a.k;
    const uint2* xs_lane = xs + (fragment_token(lane) & (MPad - 1));
    constexpr int kQuadsPerUnit = Format::kUnitK / 4;
    Acc acc = {};
    const int slices = a.slices;
    const int chunk = chunk_units<Format>(warps, slices);
    for (int c0 = u0; c0 < u1; c0 += chunk) {
        const int c1 = c0 + chunk < u1 ? c0 + chunk : u1;
        const int items = (c1 - c0) * slices;
        typename Format::Head head;
        if (warp < items) head = Format::load_head(a, weight, tile, c0 + warp / slices, lane, warp % slices, slices);
        if (c0 != u0) __syncthreads();
        stage_activations<MPad>(x, token_stride, a.tokens, c0 * Format::kUnitK, (c1 - c0) * Format::kUnitK, xs);
        __syncthreads();
        for (int i = warp; i < items; i += warps) {
            Format::template body<MPad>(head, xs_lane + (i / slices) * kQuadsPerUnit * MPad, acc, i % slices, slices);
            const int next = i + warps;
            if (next < items) head = Format::load_head(a, weight, tile, c0 + next / slices, lane, next % slices, slices);
        }
    }
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) reduce[(warp * 8 + reg) * kWarp + lane] = acc.even[reg] + acc.odd[reg];
    __syncthreads();
    if (warp != 0) return false;
#pragma unroll
    for (int reg = 0; reg < 8; ++reg) {
        float sum = reduce[reg * kWarp + lane];
        for (int w = 1; w < warps; ++w) sum += reduce[(w * 8 + reg) * kWarp + lane];
        out.even[reg] = sum;
        out.odd[reg] = 0.0f;
    }
    return true;
}

// grid: (tiles, parts, groups); a CTA is one 32-row tile of one group over the units of its part.
template <typename Format, int MPad>
__global__ void __launch_bounds__(kMaxCtaThreads) dense_kernel(Args a) {
    extern __shared__ __align__(16) uint32_t smem[];
    uint2* xs = reinterpret_cast<uint2*>(smem);
    const int units = a.k / Format::kUnitK;
    float* reduce =
        reinterpret_cast<float*>(xs + cta_units<Format>(units, a.parts, blockDim.x / kWarp, a.slices) * (Format::kUnitK / 4) * MPad);
    const int part = blockIdx.y, tile = blockIdx.x, group = blockIdx.z;
    const half* x = a.input + uint64_t(group) * a.k;
    Acc out;
    if (tile_dot<Format, MPad>(a, x, a.weight + uint64_t(group) * a.group_bytes, tile, part * units / a.parts, (part + 1) * units / a.parts,
                               xs, reduce, out))
        finish_tile<Format>(a, tile, group, part, out, threadIdx.x % kWarp);
}

template <typename Format, int MPad>
inline cudaError_t launch_mpad(const Args& a, int warps, cudaStream_t stream) {
    const int tiles = (a.n + kWarp - 1) / kWarp;
    const size_t smem = smem_bytes<Format>(a.k / Format::kUnitK, a.parts, warps, a.slices, MPad);
    if (smem > kMaxDefaultSmem || warps < 1 || warps > kMaxWarps) return cudaErrorInvalidValue;
    dense_kernel<Format, MPad><<<dim3(tiles, a.parts, a.groups), warps * kWarp, smem, stream>>>(a);
    return cudaGetLastError();
}

template <typename Format>
inline cudaError_t launch(const Args& a, int warps, cudaStream_t stream) {
    switch (mpad_of(a.tokens)) {
    case 1: return launch_mpad<Format, 1>(a, warps, stream);
    case 2: return launch_mpad<Format, 2>(a, warps, stream);
    case 4: return launch_mpad<Format, 4>(a, warps, stream);
    default: return launch_mpad<Format, 8>(a, warps, stream);
    }
}

// Gate and up of one input with silu(min(gate, limit)) * clamp(up, -limit, limit) as the epilogue (no clamp for limit <= 0);
// grid.z picks the projection. Both projections sum as the plain kernel does and the epilogue starts from their f32 sums.
struct GluArgs {
    const uint8_t* weight[2];
    const half* input;
    half* output;
    uint32_t* split;
    uint64_t row_bytes;
    float limit;
    int n, k, tokens, parts, slices;
};

constexpr int kGluSlice = kMaxParts * kMaxTokens * kWarp;

template <typename Format, int MPad>
__global__ void __launch_bounds__(kMaxCtaThreads) glu_kernel(GluArgs g) {
    extern __shared__ __align__(16) uint32_t smem[];
    uint2* xs = reinterpret_cast<uint2*>(smem);
    const int units = g.k / Format::kUnitK;
    float* reduce =
        reinterpret_cast<float*>(xs + cta_units<Format>(units, g.parts, blockDim.x / kWarp, g.slices) * (Format::kUnitK / 4) * MPad);
    const int projection = blockIdx.z, part = blockIdx.y, tile = blockIdx.x;
    // A select, not a runtime index: indexing the by-value argument array copies the struct to the stack.
    const uint8_t* weight = projection ? g.weight[1] : g.weight[0];
    const Args a{weight, nullptr, g.input, nullptr, nullptr, g.row_bytes, 0, g.n, g.k, g.tokens, 1, 0, g.parts, g.slices};
    Acc out;
    if (!tile_dot<Format, MPad>(a, g.input, weight, tile, part * units / g.parts, (part + 1) * units / g.parts, xs, reduce, out)) return;
    const int lane = threadIdx.x % kWarp;
    uint32_t* counter = g.split + tile;
    float* gate_partials = reinterpret_cast<float*>(g.split + kSplitCounters) + uint64_t(tile) * 2 * kGluSlice;
    float* up_partials = gate_partials + kGluSlice;
    store_partials<Format>(out, (projection ? up_partials : gate_partials) + part * kMaxTokens * kWarp, lane, g.tokens);
    __threadfence();
    __syncwarp();
    uint32_t last = 0;
    if (lane == 0) last = atomicAdd(counter, 1u) == uint32_t(2 * g.parts - 1);
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    const int row = tile * kWarp + lane;
    for (int t = 0; t < g.tokens; ++t) {
        float gate = sum_parts(gate_partials, t, lane, g.parts);
        float up = sum_parts(up_partials, t, lane, g.parts);
        if (g.limit > 0.0f) {
            gate = fminf(gate, g.limit);
            up = fminf(fmaxf(up, -g.limit), g.limit);
        }
        if (row < g.n) g.output[uint64_t(t) * g.n + row] = __float2half_rn(gate / (1.0f + expf(-gate)) * up);
    }
    if (lane == 0) *counter = 0;
}

template <typename Format, int MPad>
inline cudaError_t launch_glu_mpad(const GluArgs& g, int warps, cudaStream_t stream) {
    const int tiles = (g.n + kWarp - 1) / kWarp;
    const size_t smem = smem_bytes<Format>(g.k / Format::kUnitK, g.parts, warps, g.slices, MPad);
    if (smem > kMaxDefaultSmem || warps < 1 || warps > kMaxWarps) return cudaErrorInvalidValue;
    glu_kernel<Format, MPad><<<dim3(tiles, g.parts, 2), warps * kWarp, smem, stream>>>(g);
    return cudaGetLastError();
}

template <typename Format>
inline cudaError_t launch_glu(const GluArgs& g, int warps, cudaStream_t stream) {
    switch (mpad_of(g.tokens)) {
    case 1: return launch_glu_mpad<Format, 1>(g, warps, stream);
    case 2: return launch_glu_mpad<Format, 2>(g, warps, stream);
    case 4: return launch_glu_mpad<Format, 4>(g, warps, stream);
    default: return launch_glu_mpad<Format, 8>(g, warps, stream);
    }
}
}  // namespace dsv41_dense
