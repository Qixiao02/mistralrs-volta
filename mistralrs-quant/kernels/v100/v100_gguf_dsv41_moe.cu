// SPDX-License-Identifier: MIT AND Apache-2.0
// Fused routed-expert decode of DeepSeek-V4.1 (IQ2_XXS, IQ2_XS and IQ1_M experts, hidden 5120, clamped SwiGLU with the route
// weight multiplied into the activation): gate and up of every route with the tail as the epilogue in one launch, then down
// with the route sum in another. Both read the row-tiled planes of iq_expert_gemv in place, and each projection sums exactly
// as iq_expert_gemv does (warps = min(blocks, 16)), so the result is bit for bit that kernel followed by the same tail.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "v100_gguf_iq_tables.cuh"
#include "v100_gguf_raw_tile.cuh"

extern "C" int mistralrs_v100_dsv41_raw_expert_tile(
    uint8_t* bank, size_t bank_bytes, size_t slot_stride, uint32_t bank_slots,
    uint32_t rows, uint32_t row_bytes, const uint32_t* destinations, uint32_t count,
    cudaStream_t stream) {
    return int(dsv41_raw_tile::launch(bank, bank_bytes, slot_stride, bank_slots, rows, row_bytes,
                                     destinations, count, 1, stream));
}

// Decoders of the DeepSeek-V4.1 routed-expert formats (IQ2_XXS, IQ2_XS, IQ1_M) and the clamped SwiGLU tail. Each decoder reads one
// superblock of one lane's row from a 32-row byte plane (byte i of row r at i * 32 + r) and adds `x * f16(decoded)` into four f32
// accumulators in the slot order of the matching *Gemv::accumulate of v100_gguf_iq.cu, so every projection sums exactly as
// iq_expert_gemv does.
namespace dsv41 {

constexpr int kWarp = 32;
constexpr int kSuperBlock = 256;
constexpr int kAccumulators = 4;
constexpr int kXVector = 8;
constexpr int kIq2XxsBytes = 66;
constexpr int kIq2XsBytes = 74;
constexpr int kIq1MBytes = 56;
constexpr int kTypeIq2Xxs = 16;
constexpr int kTypeIq2Xs = 17;
constexpr int kTypeIq1M = 29;
// Offsets of the lattice codebooks in iq_codebooks.
constexpr int kIq2XxsGrid = 0;
constexpr int kIq2XsGrid = 2048;
constexpr int kIq1Grid = 17408;
constexpr int kIq2XxsEntries = 256;
constexpr int kIq2XsEntries = 512;
constexpr int kIq1Entries = 2048;
constexpr int kGridEntryBytes = 8;
constexpr float kSwigluLimit = 10.0f;

__host__ __device__ constexpr int block_bytes(int type) {
    return type == kTypeIq2Xxs ? kIq2XxsBytes : type == kTypeIq2Xs ? kIq2XsBytes : kIq1MBytes;
}
__host__ __device__ constexpr int book_words(int type) {
    return (type == kTypeIq2Xxs ? kIq2XxsEntries : type == kTypeIq2Xs ? kIq2XsEntries : kIq1Entries) * kGridEntryBytes / 4;
}

struct EncodedBlock {
    const uint8_t* data;
    __device__ __forceinline__ uint8_t operator[](int index) const { return data[index * kWarp]; }
};
__device__ __forceinline__ uint16_t word16(EncodedBlock b, int p) { return uint16_t(b[p]) | (uint16_t(b[p + 1]) << 8); }
__device__ __forceinline__ uint32_t word32(EncodedBlock b, int p) { return uint32_t(word16(b, p)) | (uint32_t(word16(b, p + 2)) << 16); }
// The seven stored sign bits plus their parity as bit 7, as the llama.cpp ksigns table.
__device__ __forceinline__ uint32_t signs(uint32_t x) { return x | ((__popc(x) & 1) << 7); }

// The lattice codebook of a format as 32-bit words in shared memory.
template<int Type> struct Book { static constexpr int kWords = 0; };
template<> struct Book<kTypeIq2Xxs> { static constexpr int kWords = kIq2XxsEntries * kGridEntryBytes / 4; };
template<> struct Book<kTypeIq2Xs> { static constexpr int kWords = kIq2XsEntries * kGridEntryBytes / 4; };
// IQ1 grid values are -1, 0, 1 as int8; the staged copy holds g + 1 in each byte so a byte is a non-negative f16 mantissa offset.
template<> struct Book<kTypeIq1M> { static constexpr int kWords = kIq1Entries * kGridEntryBytes / 4; };

// IQ1_M books hold one byte per grid value: g + 1 (0, 1, 2) for the arithmetic decode, or the PRMT selector byte of that value
// (iq1_selector) for the table-driven one.
__host__ __device__ constexpr uint32_t iq1_selector(uint32_t u) { return 0x10 + 0x22 * u; }

template<int Type, bool kTable>
__device__ __forceinline__ void stage_book(uint32_t* book) {
    constexpr int kOffset = Type == kTypeIq2Xxs ? kIq2XxsGrid : Type == kTypeIq2Xs ? kIq2XsGrid : kIq1Grid;
    for (int i = threadIdx.x; i < Book<Type>::kWords; i += blockDim.x) {
        const uint32_t word = *reinterpret_cast<const uint32_t*>(iq_codebooks + kOffset + 4 * i);
        if (Type != kTypeIq1M) {
            book[i] = word;
        } else if (!kTable) {
            book[i] = __vadd4(word, 0x01010101u);
        } else {
            uint32_t selectors = 0;
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) selectors |= iq1_selector(((word >> (8 * byte)) + 1) & 0xff) << (8 * byte);
            book[i] = selectors;
        }
    }
}

// A decoded weight is the f16 rounding of d * m * g, with m the block's odd integer scale and g the grid value: the f32 product
// is exact, so one rounding of the exact product is the whole story. 1024 + g is an exact f16 (0x64gg); the fused multiply-add
// by m / 2^s then cancels the 1024 and leaves g * m / 2^s exactly, and multiplying by d rounds once.
constexpr uint32_t kHalfExponentBytes = 0x64646464u;
constexpr uint32_t kHalf1024Pair = 0x64006400u;
constexpr uint32_t kHalfSignPair = 0x80008000u;
// The sign byte S copied 15 bits up: bit e of the first copy and bit e + 1 of the second are 16 positions apart.
constexpr uint32_t kSignPairCopy = 0x8001u;
constexpr uint32_t kHalfEighthPair = 0x30003000u;
constexpr uint32_t kHalfNegative1024Pair = 0xe400e400u;
constexpr uint32_t kHalfNegativeSevenEighthsPair = 0xbb00bb00u;
constexpr uint32_t kHalfNegativeNineEighthsPair = 0xbc80bc80u;
// PRMT selectors of the two halves of a word of four grid bytes.
constexpr uint32_t kSelectLowPair = 0x5140;
constexpr uint32_t kSelectHighPair = 0x5342;

__device__ __forceinline__ half2 as_half2(uint32_t bits) { return *reinterpret_cast<const half2*>(&bits); }
__device__ __forceinline__ uint32_t as_bits(half2 pair) { return *reinterpret_cast<const uint32_t*>(&pair); }

// m (below 1024) in both halves, exact.
__device__ __forceinline__ half2 splat_count(int m) {
    return __hsub2(as_half2(kHalf1024Pair | (uint32_t(m) * 0x00010001u)), as_half2(kHalf1024Pair));
}

// m / 8 and -1024 m / 8, both halves each.
struct LatticeScale {
    half2 factor;
    half2 bias;
};

__device__ __forceinline__ LatticeScale lattice_scale_eighth(int m) {
    const half2 factor = __hmul2(splat_count(m), as_half2(kHalfEighthPair));
    return {factor, __hmul2(factor, as_half2(kHalfNegative1024Pair))};
}

// Two grid values (bytes 2 * pair, 2 * pair + 1 of the word) times the scale and d, rounded once.
__device__ __forceinline__ uint32_t lattice_pair(uint32_t word, int pair, const LatticeScale& scale, half2 d) {
    const uint32_t biased = __byte_perm(word, kHalfExponentBytes, pair ? kSelectHighPair : kSelectLowPair);
    return as_bits(__hmul2(__hfma2(as_half2(biased), scale.factor, scale.bias), d));
}

// acc0 += x0 * c0 and acc1 += x1 * c1 for the two f16 halves of `coefficients`.
__device__ __forceinline__ void fma_pair(uint32_t coefficients, float x0, float x1, float& acc0, float& acc1) {
    const float2 c = __half22float2(as_half2(coefficients));
    acc0 = fmaf(x0, c.x, acc0);
    acc1 = fmaf(x1, c.y, acc1);
}

// Signs of an octet: lane j is negated when bit j of S (the seven stored bits plus their parity as bit 7) is set. A pair of
// lanes (2q, 2q + 1) flips the f16 sign bits of one coefficient pair. SignArith derives the masks from S in registers (`copies`
// is S * kSignPairCopy, so bit e of the first copy and bit e + 1 of the second sit 16 positions apart); SignLut reads the four
// masks of the seven stored bits from a table in shared memory.
struct SignArith {
    __device__ __forceinline__ uint32_t prepare(uint32_t index7) const { return signs(index7) * kSignPairCopy; }
    __device__ __forceinline__ static uint32_t flip(uint32_t copies, int pair, uint32_t coefficients) {
        return coefficients ^ ((copies << (15 - 2 * pair)) & kHalfSignPair);
    }
};

constexpr int kSignEntries = 128;

struct SignLut {
    const uint4* table;
    __device__ __forceinline__ uint4 prepare(uint32_t index7) const { return table[index7]; }
    __device__ __forceinline__ static uint32_t flip(const uint4& masks, int pair, uint32_t coefficients) {
        return coefficients ^ (pair == 0 ? masks.x : pair == 1 ? masks.y : pair == 2 ? masks.z : masks.w);
    }
};

__device__ __forceinline__ uint32_t sign_pair_mask(uint32_t s, int pair) {
    return (((s >> (2 * pair)) & 1) << 15) | (((s >> (2 * pair + 1)) & 1) << 31);
}

__device__ __forceinline__ void stage_signs(uint4* table) {
    for (int i = threadIdx.x; i < kSignEntries; i += blockDim.x) {
        const uint32_t s = signs(i);
        table[i] = make_uint4(sign_pair_mask(s, 0), sign_pair_mask(s, 1), sign_pair_mask(s, 2), sign_pair_mask(s, 3));
    }
}

// IQ1_M: the coefficient is base * s * (g + delta) with s = 2 l + 1 (odd, below 16), g in {-1, 0, 1} and delta = +-1/8. With
// u = g + 1 the exact f16 t = s * (g + delta) comes from two exact steps: fma((1024 + u), s, -1024 s) = u s, then adding
// (delta - 1) s; both are small multiples of 1/8, so only the final product by base rounds.
struct Iq1Scale {
    half2 factor;
    half2 bias;
};

__device__ __forceinline__ Iq1Scale iq1_scale(int s) {
    const half2 factor = splat_count(s);
    return {factor, __hmul2(factor, as_half2(kHalfNegative1024Pair))};
}

__device__ __forceinline__ half2 iq1_delta_term(const Iq1Scale& scale, bool negative) {
    return __hmul2(scale.factor, as_half2(negative ? kHalfNegativeNineEighthsPair : kHalfNegativeSevenEighthsPair));
}

__device__ __forceinline__ uint32_t iq1_pair(uint32_t word, int pair, const Iq1Scale& scale, half2 delta_term, half2 base) {
    const uint32_t biased = __byte_perm(word, kHalfExponentBytes, pair ? kSelectHighPair : kSelectLowPair);
    const half2 steps = __hfma2(as_half2(biased), scale.factor, scale.bias);
    return as_bits(__hmul2(__hadd2(steps, delta_term), base));
}

// Table-driven IQ1_M: for each (3-bit scale l, delta sign) the exact f16 values t_u = (2 l + 1) * (u - 1 + delta) of the three grid
// values u as the two PRMT source words (t0 | t1 << 16, t2), so a pair of grid selector bytes picks its two t halves with one
// PRMT and only the product by the base rounds.
constexpr int kIq1LutEntries = 16;

__device__ __forceinline__ void stage_iq1_lut(uint2* table) {
    for (int i = threadIdx.x; i < kIq1LutEntries; i += blockDim.x) {
        const float scale = float(2 * (i >> 1) + 1);
        const float delta = (i & 1) ? -0.125f : 0.125f;
        const uint32_t t0 = __half_as_ushort(__float2half_rn(scale * (-1.0f + delta)));
        const uint32_t t1 = __half_as_ushort(__float2half_rn(scale * delta));
        const uint32_t t2 = __half_as_ushort(__float2half_rn(scale * (1.0f + delta)));
        table[i] = make_uint2(t0 | (t1 << 16), t2);
    }
}

__device__ __forceinline__ uint32_t iq1_table_pair(uint32_t selectors, int pair, uint2 lut, half2 base) {
    return as_bits(__hmul2(as_half2(__byte_perm(lut.x, lut.y, pair ? selectors >> 16 : selectors)), base));
}

// Activation sources of the decoders: eight consecutive values as f32.
struct XHalf {
    const half* p;
    __device__ __forceinline__ void load8(int offset, float (&v)[kXVector]) const {
        const uint4 packed = *reinterpret_cast<const uint4*>(p + offset);
        const half2* h = reinterpret_cast<const half2*>(&packed);
#pragma unroll
        for (int i = 0; i < kXVector / 2; ++i) {
            const float2 f = __half22float2(h[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
};

// The same activations pre-converted to f32 in shared memory.
struct XSmem {
    const float* p;
    __device__ __forceinline__ void load8(int offset, float (&v)[kXVector]) const {
        const float4 a = *reinterpret_cast<const float4*>(p + offset);
        const float4 b = *reinterpret_cast<const float4*>(p + offset + 4);
        v[0] = a.x;
        v[1] = a.y;
        v[2] = a.z;
        v[3] = a.w;
        v[4] = b.x;
        v[5] = b.y;
        v[6] = b.z;
        v[7] = b.w;
    }
};

// `count` consecutive f16 values of global memory (a multiple of 8, 16-byte aligned) as f32 in shared memory, by the whole CTA.
__device__ __forceinline__ void stage_x(const half* source, float* target, int count) {
    for (int i = threadIdx.x; i < count / kXVector; i += blockDim.x) {
        float v[kXVector];
        XHalf{source}.load8(i * kXVector, v);
        *reinterpret_cast<float4*>(target + i * kXVector) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(target + i * kXVector + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

// One superblock of one lane's row, with the coefficients, slots and order of the matching *Gemv::accumulate.
template<int Type> struct ExpertRows;

template<> struct ExpertRows<kTypeIq2Xxs> {
    static constexpr int kBytes = kIq2XxsBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg& sg,
                                                      float (&acc)[kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const uint32_t meta = word32(b, 6 + group * 8);
            const LatticeScale scale = lattice_scale_eighth(1 + 2 * int(meta >> 28));
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const auto s = sg.prepare((meta >> (7 * octet)) & 127);
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
                const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * b[2 + group * 8 + octet]);
                const uint32_t words[2] = {entry.x, entry.y};
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    fma_pair(Sg::flip(s, 2 * part, lattice_pair(words[part], 0, scale, d)), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                    fma_pair(Sg::flip(s, 2 * part + 1, lattice_pair(words[part], 1, scale, d)), xv[4 * part + 2], xv[4 * part + 3], acc[2],
                             acc[3]);
                }
            }
        }
    }
};

struct Iq2XxsPairRows {
    template<typename X>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X (&x)[2],
                                                      float (&acc)[2][kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
        const SignArith sg;
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const uint32_t meta = word32(b, 6 + group * 8);
            const LatticeScale scale = lattice_scale_eighth(1 + 2 * int(meta >> 28));
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const auto s = sg.prepare((meta >> (7 * octet)) & 127);
                const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * b[2 + group * 8 + octet]);
                const uint32_t coefficients[4] = {
                    SignArith::flip(s, 0, lattice_pair(entry.x, 0, scale, d)),
                    SignArith::flip(s, 1, lattice_pair(entry.x, 1, scale, d)),
                    SignArith::flip(s, 2, lattice_pair(entry.y, 0, scale, d)),
                    SignArith::flip(s, 3, lattice_pair(entry.y, 1, scale, d)),
                };
#pragma unroll
                for (int row = 0; row < 2; ++row) {
                    float xv[kXVector];
                    x[row].load8(group * 32 + octet * 8, xv);
                    fma_pair(coefficients[0], xv[0], xv[1], acc[row][0], acc[row][1]);
                    fma_pair(coefficients[1], xv[2], xv[3], acc[row][2], acc[row][3]);
                    fma_pair(coefficients[2], xv[4], xv[5], acc[row][0], acc[row][1]);
                    fma_pair(coefficients[3], xv[6], xv[7], acc[row][2], acc[row][3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq2Xs> {
    static constexpr int kBytes = kIq2XsBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg& sg,
                                                      float (&acc)[kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const int scales = b[66 + group];
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const uint16_t code = word16(b, 2 + (group * 4 + octet) * 2);
                const LatticeScale scale = lattice_scale_eighth(1 + 2 * ((scales >> (4 * (octet / 2))) & 15));
                const auto s = sg.prepare(code >> 9);
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
                const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * (code & 511));
                const uint32_t words[2] = {entry.x, entry.y};
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    fma_pair(Sg::flip(s, 2 * part, lattice_pair(words[part], 0, scale, d)), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                    fma_pair(Sg::flip(s, 2 * part + 1, lattice_pair(words[part], 1, scale, d)), xv[4 * part + 2], xv[4 * part + 3], acc[2],
                             acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq1M> {
    static constexpr int kBytes = kIq1MBytes;
    // `Sg` is SignLut for the table-driven decode (its table points at the kIq1LutEntries entries of stage_iq1_lut) and anything
    // else for the arithmetic one.
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg& sg,
                                                      float (&acc)[kAccumulators]) {
        const uint16_t w0 = word16(b, 48), w1 = word16(b, 50), w2 = word16(b, 52), w3 = word16(b, 54);
        const half2 base = __half2half2(__ushort_as_half((w0 >> 12) | ((w1 >> 8) & 0xf0) | ((w2 >> 4) & 0xf00) | (w3 & 0xf000)));
#pragma unroll 1
        for (int quarter = 0; quarter < 4; ++quarter) {
            const int scales = word16(b, 48 + quarter * 2);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int local = (scales >> (3 * pair)) & 7;
                const int high = b[32 + quarter * 4 + pair];
#pragma unroll
                for (int odd = 0; odd < 2; ++odd) {
                    const int octet = quarter * 8 + pair * 2 + odd;
                    const int nibble = high >> (4 * odd);
                    const int index = b[octet] | ((nibble & 7) << 8);
                    float xv[kXVector];
                    x.load8(octet * 8, xv);
                    const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * index);
                    const uint32_t words[2] = {entry.x, entry.y};
                    if constexpr (std::is_same<Sg, SignLut>::value) {
                        const uint2 lut = reinterpret_cast<const uint2*>(sg.table)[(local << 1) | ((nibble >> 3) & 1)];
#pragma unroll
                        for (int part = 0; part < 2; ++part) {
                            fma_pair(iq1_table_pair(words[part], 0, lut, base), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                            fma_pair(iq1_table_pair(words[part], 1, lut, base), xv[4 * part + 2], xv[4 * part + 3], acc[2], acc[3]);
                        }
                    } else {
                        const Iq1Scale scale = iq1_scale(2 * local + 1);
                        const half2 delta_term = iq1_delta_term(scale, nibble & 8);
#pragma unroll
                        for (int part = 0; part < 2; ++part) {
                            fma_pair(iq1_pair(words[part], 0, scale, delta_term, base), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                            fma_pair(iq1_pair(words[part], 1, scale, delta_term, base), xv[4 * part + 2], xv[4 * part + 3], acc[2], acc[3]);
                        }
                    }
                }
            }
        }
    }
};

// Clamped SwiGLU of the routed experts: gate is clamped above, up on both sides (NaN stays NaN, as torch.clamp), the route
// weight multiplies the activation before down, and the activation rounds to f16 once. gate and up are the f16-rounded
// projections, as the unfused expert GEMVs produce them.
__device__ __forceinline__ float clamp_gate(float g) { return g > kSwigluLimit ? kSwigluLimit : g; }
__device__ __forceinline__ float clamp_up(float u) { return u > kSwigluLimit ? kSwigluLimit : (u < -kSwigluLimit ? -kSwigluLimit : u); }
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ half swiglu_act(half gate, half up, float weight) {
    const float g = clamp_gate(__half2float(gate));
    const float u = clamp_up(__half2float(up));
    return __float2half_rn((silu(g) * u) * weight);
}

}  // namespace dsv41


struct Dsv41MoeArgs {
    const half* x;
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    const uint32_t* ids;
    const float* route_weights;
    const half* shared_out;
    half* act;
    float* out;
    uint64_t gate_row_bytes;
    uint64_t down_row_bytes;
    int gate_type, down_type, tokens, topk, hidden, inter;
};

namespace dsv41 {
constexpr int kMaxTokens = 8;
constexpr int kMaxTopk = 16;
constexpr int kHidden = 5120;
constexpr int kHiddenBlocks = kHidden / kSuperBlock;
// Virtual warps of a projection: iq_expert_gemv's min(blocks, 16), each owning blocks p, p + 16, ... of its row.
constexpr int kSplit = 16;
constexpr int kLongItems = kHiddenBlocks - kSplit;
constexpr int kShortItems = kSplit - kLongItems;
constexpr int kGateUpWarps = 20;
constexpr int kDownMaxWarps = 18;
constexpr int kMaxDownBlocks = 16;
constexpr size_t kDefaultSharedBytes = 48 * 1024;
constexpr size_t kOptInSharedBytes = 96 * 1024;
constexpr size_t kPartialBytes = 2 * kSplit * kWarp * sizeof(float);
constexpr int kElementwiseThreads = 256;
constexpr unsigned kElementwiseMaxBlocks = 4096;
// Resident down CTAs per SM the register budget is cut for: the IQ2_XXS and IQ2_XS ones fit two in shared memory.
constexpr int kDownBlocksPerSm = 2;
static_assert(kHiddenBlocks > kSplit && kHiddenBlocks < 2 * kSplit, "the item schedule below is for 17 to 31 blocks");
static_assert(2 * kLongItems + (2 * kShortItems) / 2 == kGateUpWarps, "two projections' items fill the warps with two units each");

// A warp copies a 32-row region of the tiled layout into shared memory with 16-byte loads. Lane r then reads row r's bytes at
// stride 32 as it would from global memory; a word holds one byte of four rows, so no two lanes conflict.
__device__ __forceinline__ const uint8_t* stage_region(const uint8_t* region, int bytes, uint4* staged, int lane) {
    const uint4* source = reinterpret_cast<const uint4*>(region);
    __syncwarp();
    for (int i = lane; i < bytes / int(sizeof(uint4)); i += kWarp) staged[i] = __ldcs(source + i);
    __syncwarp();
    return reinterpret_cast<const uint8_t*>(staged) + lane;
}

// The shipped shared-memory options (the other variants stay selectable for the benchmarks and tests). gate/up stages the f32
// activations (a fifth of the instructions of a weight go to converting them otherwise) and down reads them from global memory
// (its CTAs are smaller, so the staging costs more than it saves); IQ1_M decodes through the scale table, the IQ2 formats compute
// their signs (a sign table's 16-byte entries conflict in the banks).
template<int Type>
constexpr bool ship_gate_up_x_smem() { return true; }
template<int Type>
constexpr bool ship_down_x_smem() { return false; }
__host__ __device__ constexpr bool ship_table_for(int type) { return type == kTypeIq1M; }
template<int Type>
constexpr bool ship_table() { return ship_table_for(Type); }

// Words of the sign table of the IQ2 formats or of the IQ1_M scale table, when the kernel is table-driven.
template<int Type, bool kSignLut>
__host__ __device__ constexpr int lut_words() {
    return !kSignLut ? 0 : Type == kTypeIq1M ? kIq1LutEntries * 2 : kSignEntries * 4;
}

// The table of the table-driven decode: the sign masks of the IQ2 formats, the scale entries of IQ1_M.
template<int Type, bool kSignLut>
__device__ __forceinline__ void stage_table(uint4* lut) {
    if (!kSignLut) return;
    if (Type == kTypeIq1M) stage_iq1_lut(reinterpret_cast<uint2*>(lut));
    else stage_signs(lut);
}

template<bool kSignLut>
__device__ __forceinline__ auto sign_source(uint4* lut) {
    if constexpr (kSignLut) return SignLut{lut};
    else return SignArith{};
}

// The activation and sign sources of a kernel over its shared memory: `x` is the CTA's f16 row (or its f32 copy `x32`).
template<bool kXSmem>
struct Activations;

template<>
struct Activations<false> {
    using Source = XHalf;
    __device__ __forceinline__ static Source at(const half* x, const float*, int offset) { return XHalf{x + offset}; }
};

template<>
struct Activations<true> {
    using Source = XSmem;
    __device__ __forceinline__ static Source at(const half*, const float* x32, int offset) { return XSmem{x32 + offset}; }
};

template<int Type, bool kXSmem, bool kSignLut>
__device__ __forceinline__ void gate_up_body(const Dsv41MoeArgs& a, uint32_t* shared) {
    constexpr int kRegion = ExpertRows<Type>::kBytes * kWarp;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    uint32_t* book = shared;
    uint4* lut = reinterpret_cast<uint4*>(book + Book<Type>::kWords);
    float* x32 = reinterpret_cast<float*>(lut) + lut_words<Type, kSignLut>();
    float* partial = x32 + (kXSmem ? kHidden : 0);
    uint4* staged = reinterpret_cast<uint4*>(partial + 2 * kSplit * kWarp) + warp * (kRegion / int(sizeof(uint4)));
    const int route = blockIdx.y;
    const half* x = a.x + uint64_t(route / a.topk) * a.hidden;
    stage_book<Type, kSignLut>(book);
    stage_table<Type, kSignLut>(lut);
    if (kXSmem) stage_x(x, x32, kHidden);
    __syncthreads();
    const auto sg = sign_source<kSignLut>(lut);
    const uint64_t row0 = uint64_t(a.ids[route]) * a.inter + blockIdx.x * kWarp;
    const uint64_t tile = row0 / kWarp * a.gate_row_bytes * kWarp;
    // Every warp walks two blocks through one inlined copy of the decoder (a second copy per warp kind overran the instruction cache).
    // Warps 0 to 7 continue one accumulator chain over blocks p and p + 16; the others finish an item per block.
    float acc[kAccumulators] = {};
#pragma unroll 1
    for (int step = 0; step < 2; ++step) {
        const bool chained = warp < 2 * kLongItems;
        const int item = 2 * (warp - 2 * kLongItems) + step;
        const int projection = chained ? warp / kLongItems : item / kShortItems;
        const int p = chained ? warp % kLongItems : kLongItems + item % kShortItems;
        const int block = chained ? p + step * kSplit : p;
        const uint8_t* plane = (projection ? a.up : a.gate) + tile;
        const uint8_t* row = stage_region(plane + uint64_t(block) * kRegion, kRegion, staged, lane);
        ExpertRows<Type>::accumulate(EncodedBlock{row}, book, Activations<kXSmem>::at(x, x32, block * kSuperBlock), sg, acc);
        if (!chained || step == 1) {
            partial[(projection * kSplit + p) * kWarp + lane] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
#pragma unroll
            for (int i = 0; i < kAccumulators; ++i) acc[i] = 0.0f;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    float g = partial[lane];
    float u = partial[kSplit * kWarp + lane];
    for (int w = 1; w < kSplit; ++w) {
        g += partial[w * kWarp + lane];
        u += partial[(kSplit + w) * kWarp + lane];
    }
    a.act[uint64_t(route) * a.inter + blockIdx.x * kWarp + lane] =
        swiglu_act(__float2half_rn(g), __float2half_rn(u), a.route_weights[route]);
}

// grid: (inter / 32, tokens * topk), block: kGateUpWarps warps. Warps 0 to 7 each own one of the eight two-block virtual warps
// (blocks p and p + 16 of gate or up), warps 8 to 19 two of the 24 one-block ones, so every warp walks two blocks.
template<int Type, bool kXSmem, bool kSignLut>
__global__ void __launch_bounds__(kGateUpWarps* kWarp, 1) dsv41_moe_gate_up(Dsv41MoeArgs a) {
    extern __shared__ __align__(16) uint32_t gate_up_shared[];
    gate_up_body<Type, kXSmem, kSignLut>(a, gate_up_shared);
}

constexpr int kPairTokens = 4;
constexpr int kPairTopk = 6;
constexpr int kPairInter = 576;
constexpr int kPairRows = 2;
constexpr int kPairMetadataWords = 4;
constexpr uint32_t kNoPartner = UINT32_MAX;
constexpr size_t kPairPartialValues = 2 * kSplit * kWarp;
constexpr size_t kPairGateUpSharedBytes =
    (kPairMetadataWords + Book<kTypeIq2Xxs>::kWords + kPairRows * kHidden) * sizeof(uint32_t) +
    kPairRows * kPartialBytes + size_t(kGateUpWarps) * kIq2XxsBytes * kWarp;
static_assert(kPairGateUpSharedBytes == 93456 && kPairGateUpSharedBytes <= kOptInSharedBytes,
              "the paired gate/up block includes both partial buffers and its metadata");

struct PairRoute {
    uint32_t partner;
    uint32_t skip;
    uint32_t expert;
    uint32_t reserved;
};
static_assert(sizeof(PairRoute) == kPairMetadataWords * sizeof(uint32_t), "pair metadata is 16-byte aligned");

__host__ __device__ __forceinline__ PairRoute pair_route(const uint32_t* ids, int route, int routes) {
    const uint32_t expert = ids[route];
    int earlier = 0;
    for (int i = 0; i < route; ++i) earlier += ids[i] == expert;
    PairRoute result{kNoPartner, uint32_t(earlier & 1), expert, 0};
    if (!result.skip)
        for (int i = route + 1; i < routes; ++i)
            if (ids[i] == expert) {
                result.partner = uint32_t(i);
                break;
            }
    return result;
}

struct PairGateUpProbe {
    float* partials = nullptr;
    float* projections = nullptr;
    uint32_t* writes = nullptr;
};

__device__ __forceinline__ void record_pair_partials(const Dsv41MoeArgs& a, const PairGateUpProbe& probe, int route,
                                                    const float* partial) {
    const uint64_t base = (uint64_t(route) * (a.inter / kWarp) + blockIdx.x) * kPairPartialValues;
    for (int i = threadIdx.x; i < int(kPairPartialValues); i += blockDim.x) probe.partials[base + i] = partial[i];
}

template<bool kProbe>
__device__ __forceinline__ void paired_gate_up_body(const Dsv41MoeArgs& a, uint32_t* shared, const PairGateUpProbe& probe) {
    constexpr int kRegion = kIq2XxsBytes * kWarp;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    PairRoute* pairing = reinterpret_cast<PairRoute*>(shared);
    if (threadIdx.x == 0) *pairing = pair_route(a.ids, blockIdx.y, a.tokens * a.topk);
    __syncthreads();
    if (pairing->skip) return;
    uint32_t* book = shared + kPairMetadataWords;
    if (pairing->partner == kNoPartner) {
        gate_up_body<kTypeIq2Xxs, true, false>(a, book);
        if constexpr (kProbe) {
            __syncthreads();
            const float* partial = reinterpret_cast<float*>(book + Book<kTypeIq2Xxs>::kWords) + kHidden;
            record_pair_partials(a, probe, blockIdx.y, partial);
            if (warp == 0) {
                float g = partial[lane];
                float u = partial[kSplit * kWarp + lane];
                for (int w = 1; w < kSplit; ++w) {
                    g += partial[w * kWarp + lane];
                    u += partial[(kSplit + w) * kWarp + lane];
                }
                const uint64_t col = blockIdx.x * kWarp + lane;
                probe.projections[(uint64_t(blockIdx.y) * 2) * a.inter + col] = g;
                probe.projections[(uint64_t(blockIdx.y) * 2 + 1) * a.inter + col] = u;
                atomicAdd(probe.writes + uint64_t(blockIdx.y) * a.inter + col, 1u);
            }
        }
        return;
    }
    float* x32 = reinterpret_cast<float*>(book + Book<kTypeIq2Xxs>::kWords);
    float* partial = x32 + kPairRows * kHidden;
    uint4* staged = reinterpret_cast<uint4*>(partial + kPairRows * kPairPartialValues) + warp * (kRegion / int(sizeof(uint4)));
    stage_book<kTypeIq2Xxs, false>(book);
    stage_x(a.x + uint64_t(blockIdx.y / a.topk) * a.hidden, x32, kHidden);
    stage_x(a.x + uint64_t(pairing->partner / a.topk) * a.hidden, x32 + kHidden, kHidden);
    __syncthreads();
    const uint64_t row0 = uint64_t(pairing->expert) * a.inter + blockIdx.x * kWarp;
    const uint64_t tile = row0 / kWarp * a.gate_row_bytes * kWarp;
    float acc[kPairRows][kAccumulators] = {};
#pragma unroll 1
    for (int step = 0; step < 2; ++step) {
        const bool chained = warp < 2 * kLongItems;
        const int item = 2 * (warp - 2 * kLongItems) + step;
        const int projection = chained ? warp / kLongItems : item / kShortItems;
        const int p = chained ? warp % kLongItems : kLongItems + item % kShortItems;
        const int block = chained ? p + step * kSplit : p;
        const uint8_t* plane = (projection ? a.up : a.gate) + tile;
        const uint8_t* row = stage_region(plane + uint64_t(block) * kRegion, kRegion, staged, lane);
        const XSmem x[kPairRows] = {{x32 + block * kSuperBlock}, {x32 + kHidden + block * kSuperBlock}};
        Iq2XxsPairRows::accumulate(EncodedBlock{row}, book, x, acc);
        if (!chained || step == 1) {
#pragma unroll
            for (int t = 0; t < kPairRows; ++t) {
                partial[t * kPairPartialValues + (projection * kSplit + p) * kWarp + lane] =
                    ((acc[t][0] + acc[t][1]) + acc[t][2]) + acc[t][3];
#pragma unroll
                for (int i = 0; i < kAccumulators; ++i) acc[t][i] = 0.0f;
            }
        }
    }
    __syncthreads();
    if constexpr (kProbe) {
        record_pair_partials(a, probe, blockIdx.y, partial);
        record_pair_partials(a, probe, pairing->partner, partial + kPairPartialValues);
    }
    if (warp != 0) return;
#pragma unroll
    for (int t = 0; t < kPairRows; ++t) {
        const int route = t == 0 ? int(blockIdx.y) : int(pairing->partner);
        const float* sums = partial + t * kPairPartialValues;
        float g = sums[lane];
        float u = sums[kSplit * kWarp + lane];
        for (int w = 1; w < kSplit; ++w) {
            g += sums[w * kWarp + lane];
            u += sums[(kSplit + w) * kWarp + lane];
        }
        const uint64_t col = blockIdx.x * kWarp + lane;
        a.act[uint64_t(route) * a.inter + col] = swiglu_act(__float2half_rn(g), __float2half_rn(u), a.route_weights[route]);
        if constexpr (kProbe) {
            probe.projections[(uint64_t(route) * 2) * a.inter + col] = g;
            probe.projections[(uint64_t(route) * 2 + 1) * a.inter + col] = u;
            atomicAdd(probe.writes + uint64_t(route) * a.inter + col, 1u);
        }
    }
}

template<bool kProbe>
__global__ void __launch_bounds__(kGateUpWarps* kWarp, 1) dsv41_moe_gate_up_pair(Dsv41MoeArgs a, PairGateUpProbe probe) {
    extern __shared__ __align__(16) uint32_t pair_shared[];
    paired_gate_up_body<kProbe>(a, pair_shared, probe);
}

template<bool kProbe = false>
int launch_gate_up_pair(const Dsv41MoeArgs& a, cudaStream_t stream, PairGateUpProbe probe = {}) {
    if (a.gate_type != kTypeIq2Xxs || a.tokens < kPairTokens || a.tokens > kMaxTokens || a.topk != kPairTopk ||
        a.hidden != kHidden || (a.inter != kPairInter && a.inter != kPairInter / 2))
        return int(cudaErrorInvalidValue);
    if constexpr (kProbe)
        if (!probe.partials || !probe.projections || !probe.writes) return int(cudaErrorInvalidValue);
    static const cudaError_t allowed = cudaFuncSetAttribute(dsv41_moe_gate_up_pair<kProbe>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                            int(kPairGateUpSharedBytes));
    if (allowed != cudaSuccess) return int(allowed);
    dsv41_moe_gate_up_pair<kProbe><<<dim3(a.inter / kWarp, a.tokens * a.topk), kGateUpWarps * kWarp, kPairGateUpSharedBytes, stream>>>(a, probe);
    return int(cudaGetLastError());
}

template<int Type, bool kXSmem, bool kSignLut>
__device__ __forceinline__ void down_body(const Dsv41MoeArgs& a, uint32_t* shared) {
    constexpr int kRegion = ExpertRows<Type>::kBytes * kWarp;
    const int blocks = a.inter / kSuperBlock;
    const int items = a.topk * blocks;
    const int warps = blockDim.x / kWarp;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int token = blockIdx.y;
    uint32_t* book = shared;
    uint4* lut = reinterpret_cast<uint4*>(book + Book<Type>::kWords);
    float* act32 = reinterpret_cast<float*>(lut) + lut_words<Type, kSignLut>();
    float* part = act32 + (kXSmem ? a.topk * a.inter : 0);
    uint4* staged = reinterpret_cast<uint4*>(part + items * kWarp) + warp * (kRegion / int(sizeof(uint4)));
    stage_book<Type, kSignLut>(book);
    stage_table<Type, kSignLut>(lut);
    if (kXSmem)
        for (int slot = 0; slot < a.topk; ++slot) stage_x(a.act + uint64_t(token * a.topk + slot) * a.inter, act32 + slot * a.inter, a.inter);
    __syncthreads();
    const auto sg = sign_source<kSignLut>(lut);
    const int col = blockIdx.x * kWarp + lane;
    for (int item = warp; item < items; item += warps) {
        const int slot = item / blocks;
        const int block = item % blocks;
        const int route = token * a.topk + slot;
        const uint64_t tile = (uint64_t(a.ids[route]) * (a.hidden / kWarp) + blockIdx.x) * a.down_row_bytes * kWarp;
        float acc[kAccumulators] = {};
        const uint8_t* row = stage_region(a.down + tile + uint64_t(block) * kRegion, kRegion, staged, lane);
        ExpertRows<Type>::accumulate(EncodedBlock{row}, book,
                                     Activations<kXSmem>::at(a.act + uint64_t(route) * a.inter, act32 + slot * a.inter, block * kSuperBlock), sg,
                                     acc);
        part[item * kWarp + lane] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
    __syncthreads();
    if (warp != 0) return;
    float total = 0.0f;
    for (int slot = 0; slot < a.topk; ++slot) {
        float v = part[slot * blocks * kWarp + lane];
        for (int block = 1; block < blocks; ++block) v += part[(slot * blocks + block) * kWarp + lane];
        total += __half2float(__float2half_rn(v));
    }
    if (a.shared_out != nullptr) total += __half2float(a.shared_out[uint64_t(token) * a.hidden + col]);
    a.out[uint64_t(token) * a.hidden + col] = total;
}

// grid: (hidden / 32, tokens), block: one warp per (route slot, K block) pair, up to 32 and then looping. The route's down
// output rounds to f16 as the unfused GEMV writes it, and the f32 route sum runs in slot order.
template<int Type, bool kXSmem, bool kSignLut>
__global__ void __launch_bounds__(kDownMaxWarps* kWarp, kDownBlocksPerSm) dsv41_moe_down(Dsv41MoeArgs a) {
    extern __shared__ __align__(16) uint32_t down_shared[];
    down_body<Type, kXSmem, kSignLut>(a, down_shared);
}

// act = swiglu of gate and up rows (f16 [rows, inter]) times each row's route weight.
__global__ void __launch_bounds__(kElementwiseThreads) dsv41_swiglu_tail(const half2* gate, const half2* up, const float* weights,
                                                                        half2* act, uint64_t pairs, int pairs_per_row) {
    for (uint64_t i = uint64_t(blockIdx.x) * kElementwiseThreads + threadIdx.x; i < pairs;
         i += uint64_t(gridDim.x) * kElementwiseThreads) {
        const float w = weights[i / pairs_per_row];
        const half2 g = gate[i];
        const half2 u = up[i];
        act[i] = __halves2half2(swiglu_act(__low2half(g), __low2half(u), w), swiglu_act(__high2half(g), __high2half(u), w));
    }
}

// out = the f32 sum over each token's topk down rows (f16 [tokens * topk, hidden]) in slot order, then the shared expert.
__global__ void __launch_bounds__(kElementwiseThreads) dsv41_route_sum(const half* down, const half* shared_out, float* out,
                                                                      int topk, int hidden, uint64_t values) {
    for (uint64_t i = uint64_t(blockIdx.x) * kElementwiseThreads + threadIdx.x; i < values;
         i += uint64_t(gridDim.x) * kElementwiseThreads) {
        const uint64_t token = i / hidden;
        const uint64_t col = i % hidden;
        float total = 0.0f;
        for (int slot = 0; slot < topk; ++slot) total += __half2float(down[(token * topk + slot) * hidden + col]);
        if (shared_out != nullptr) total += __half2float(shared_out[i]);
        out[i] = total;
    }
}

__host__ constexpr bool known_type(int type) { return type == kTypeIq2Xxs || type == kTypeIq2Xs || type == kTypeIq1M; }

template<int Type, bool kXSmem, bool kSignLut>
__host__ constexpr size_t gate_up_shared_bytes() {
    return (size_t(Book<Type>::kWords) + lut_words<Type, kSignLut>() + (kXSmem ? kHidden : 0)) * sizeof(uint32_t) + kPartialBytes +
           size_t(kGateUpWarps) * ExpertRows<Type>::kBytes * kWarp;
}

template<int Type, bool kXSmem = ship_gate_up_x_smem<Type>(), bool kSignLut = ship_table<Type>()>
int launch_gate_up(const Dsv41MoeArgs& a, cudaStream_t stream) {
    constexpr size_t kSmem = gate_up_shared_bytes<Type, kXSmem, kSignLut>();
    static_assert(kSmem <= kOptInSharedBytes, "the gate/up block fits the SM70 shared memory");
    if (kSmem > kDefaultSharedBytes) {
        static const cudaError_t allowed =
            cudaFuncSetAttribute(dsv41_moe_gate_up<Type, kXSmem, kSignLut>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kSmem));
        if (allowed != cudaSuccess) return int(allowed);
    }
    dsv41_moe_gate_up<Type, kXSmem, kSignLut><<<dim3(a.inter / kWarp, a.tokens * a.topk), kGateUpWarps * kWarp, kSmem, stream>>>(a);
    return int(cudaGetLastError());
}

// Shared memory of a down block: the codebooks, the activations as f32 when staged, one f32 partial per (slot, K block) pair and
// a staged region per warp.
constexpr int kLutWordsIq2 = kSignEntries * 4;

size_t down_shared_bytes(int type, int topk, int inter, bool x_smem, bool sign_lut) {
    const int items = topk * (inter / kSuperBlock);
    const int warps = items < kDownMaxWarps ? items : kDownMaxWarps;
    const size_t lut = !sign_lut ? 0 : type == kTypeIq1M ? kIq1LutEntries * 2 : kLutWordsIq2;
    const size_t x32 = x_smem ? size_t(topk) * inter : 0;
    return (size_t(book_words(type)) + lut + x32) * sizeof(uint32_t) + size_t(items) * kWarp * sizeof(float) +
           size_t(warps) * block_bytes(type) * kWarp;
}

template<int Type, bool kXSmem = ship_down_x_smem<Type>(), bool kSignLut = ship_table<Type>()>
int launch_down(const Dsv41MoeArgs& a, cudaStream_t stream) {
    const int items = a.topk * (a.inter / kSuperBlock);
    const int warps = items < kDownMaxWarps ? items : kDownMaxWarps;
    const size_t smem = down_shared_bytes(Type, a.topk, a.inter, kXSmem, kSignLut);
    if (smem > kOptInSharedBytes) return int(cudaErrorInvalidValue);
    if (smem > kDefaultSharedBytes) {
        static const cudaError_t allowed = cudaFuncSetAttribute(dsv41_moe_down<Type, kXSmem, kSignLut>,
                                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(kOptInSharedBytes));
        if (allowed != cudaSuccess) return int(allowed);
    }
    dsv41_moe_down<Type, kXSmem, kSignLut><<<dim3(a.hidden / kWarp, a.tokens), warps * kWarp, smem, stream>>>(a);
    return int(cudaGetLastError());
}

unsigned elementwise_blocks(uint64_t values) {
    const uint64_t blocks = (values + kElementwiseThreads - 1) / kElementwiseThreads;
    return unsigned(blocks < kElementwiseMaxBlocks ? blocks : kElementwiseMaxBlocks);
}
}  // namespace dsv41

// Gate/up and down each IQ2_XXS (16), IQ2_XS (17) or IQ1_M (29) over hidden 5120, 32-row tiles, a few tokens; inter is the
// rank's expert width, a multiple of 256 up to 16 blocks.
extern "C" bool mistralrs_v100_dsv41_moe_decode_supported(int gate_type, int down_type, int tokens, int topk, int hidden, int inter) {
    return dsv41::known_type(gate_type) && dsv41::known_type(down_type) && tokens >= 1 && tokens <= dsv41::kMaxTokens && topk >= 1 &&
           topk <= dsv41::kMaxTopk && hidden == dsv41::kHidden && inter > 0 && inter % dsv41::kSuperBlock == 0 &&
           inter / dsv41::kSuperBlock <= dsv41::kMaxDownBlocks &&
           dsv41::down_shared_bytes(down_type, topk, inter, false, dsv41::ship_table_for(down_type)) <= dsv41::kOptInSharedBytes;
}

extern "C" int mistralrs_v100_dsv41_moe_gate_up(const Dsv41MoeArgs* args, cudaStream_t stream) {
    const Dsv41MoeArgs& a = *args;
    if (!mistralrs_v100_dsv41_moe_decode_supported(a.gate_type, a.down_type, a.tokens, a.topk, a.hidden, a.inter)) return int(cudaErrorInvalidValue);
    switch (a.gate_type) {
    case dsv41::kTypeIq2Xxs: return dsv41::launch_gate_up<dsv41::kTypeIq2Xxs>(a, stream);
    case dsv41::kTypeIq2Xs: return dsv41::launch_gate_up<dsv41::kTypeIq2Xs>(a, stream);
    default: return dsv41::launch_gate_up<dsv41::kTypeIq1M>(a, stream);
    }
}

extern "C" int mistralrs_v100_dsv41_moe_down(const Dsv41MoeArgs* args, cudaStream_t stream) {
    const Dsv41MoeArgs& a = *args;
    if (!mistralrs_v100_dsv41_moe_decode_supported(a.gate_type, a.down_type, a.tokens, a.topk, a.hidden, a.inter)) return int(cudaErrorInvalidValue);
    switch (a.down_type) {
    case dsv41::kTypeIq2Xxs: return dsv41::launch_down<dsv41::kTypeIq2Xxs>(a, stream);
    case dsv41::kTypeIq2Xs: return dsv41::launch_down<dsv41::kTypeIq2Xs>(a, stream);
    default: return dsv41::launch_down<dsv41::kTypeIq1M>(a, stream);
    }
}

extern "C" int mistralrs_v100_dsv41_moe_decode(const Dsv41MoeArgs* args, cudaStream_t stream) {
    const int status = mistralrs_v100_dsv41_moe_gate_up(args, stream);
    return status ? status : mistralrs_v100_dsv41_moe_down(args, stream);
}

extern "C" int mistralrs_v100_dsv41_balanced_gate_up(const Dsv41MoeArgs* args, cudaStream_t stream) {
    const Dsv41MoeArgs& a = *args;
    if (!dsv41::known_type(a.gate_type) || a.tokens < 1 || a.tokens > dsv41::kMaxTokens || a.topk < 1 ||
        a.topk > dsv41::kMaxTopk || a.hidden != dsv41::kHidden || a.inter < 1 || a.inter % dsv41::kWarp != 0)
        return int(cudaErrorInvalidValue);
    switch (a.gate_type) {
    case dsv41::kTypeIq2Xxs: return dsv41::launch_gate_up<dsv41::kTypeIq2Xxs>(a, stream);
    case dsv41::kTypeIq2Xs: return dsv41::launch_gate_up<dsv41::kTypeIq2Xs>(a, stream);
    default: return dsv41::launch_gate_up<dsv41::kTypeIq1M>(a, stream);
    }
}

extern "C" int mistralrs_v100_dsv41_balanced_gate_up_pair(const Dsv41MoeArgs* args, cudaStream_t stream) {
    return dsv41::launch_gate_up_pair(*args, stream);
}

extern "C" int mistralrs_v100_dsv41_balanced_down(const Dsv41MoeArgs* args, cudaStream_t stream) {
    const Dsv41MoeArgs& a = *args;
    if (!dsv41::known_type(a.down_type) || a.tokens < 1 || a.tokens > dsv41::kMaxTokens || a.topk < 1 ||
        a.topk > dsv41::kMaxTopk || a.hidden < 1 || a.hidden % dsv41::kWarp != 0 || a.inter < 1 ||
        a.inter % dsv41::kSuperBlock != 0 || a.inter / dsv41::kSuperBlock > dsv41::kMaxDownBlocks)
        return int(cudaErrorInvalidValue);
    switch (a.down_type) {
    case dsv41::kTypeIq2Xxs: return dsv41::launch_down<dsv41::kTypeIq2Xxs>(a, stream);
    case dsv41::kTypeIq2Xs: return dsv41::launch_down<dsv41::kTypeIq2Xs>(a, stream);
    default: return dsv41::launch_down<dsv41::kTypeIq1M>(a, stream);
    }
}

// act [rows, inter] f16 = clamped swiglu(gate, up) * weights[row]; gate, up and act 4-byte aligned, inter even.
extern "C" int mistralrs_v100_dsv41_swiglu_tail(const void* gate, const void* up, const float* weights, void* act, uint64_t rows,
                                                int inter, cudaStream_t stream) {
    if (inter <= 0 || inter % 2 != 0 || rows == 0) return int(cudaErrorInvalidValue);
    const uint64_t pairs = rows * uint64_t(inter / 2);
    dsv41::dsv41_swiglu_tail<<<dsv41::elementwise_blocks(pairs), dsv41::kElementwiseThreads, 0, stream>>>(
        static_cast<const half2*>(gate), static_cast<const half2*>(up), weights, static_cast<half2*>(act), pairs, inter / 2);
    return int(cudaGetLastError());
}

// out [tokens, hidden] f32 = sum over slots of down [tokens * topk, hidden] f16, plus shared_out [tokens, hidden] f16 when given.
extern "C" int mistralrs_v100_dsv41_route_sum(const void* down, const void* shared_out, float* out, uint64_t tokens, int topk,
                                              int hidden, cudaStream_t stream) {
    if (topk < 1 || hidden < 1 || tokens == 0) return int(cudaErrorInvalidValue);
    const uint64_t values = tokens * uint64_t(hidden);
    dsv41::dsv41_route_sum<<<dsv41::elementwise_blocks(values), dsv41::kElementwiseThreads, 0, stream>>>(
        static_cast<const half*>(down), static_cast<const half*>(shared_out), out, topk, hidden, values);
    return int(cudaGetLastError());
}


namespace dsv41_cache {
constexpr int kAssignThreads = 32;
constexpr unsigned int kAssignMask = 0xffffffffu;
constexpr int kExperts = 384;
constexpr int kRoutes = 48;
constexpr int kCopyThreads = 256;
constexpr int kCopyBlocks = 240;
constexpr uint32_t kMissing = 0xffffffffu;
constexpr int kProtectedWords = (kExperts + 31) / 32;
constexpr int kGapLutEntries = 256;
constexpr uint32_t kGapHistoryMax = 4095;
constexpr uint32_t kGapHistoryInitQ4 = 480;
constexpr int kGapDonorSlots = 59;
constexpr int kGapFullSlots = 60;

// Q16 coefficients for age / sqrt(8 + gap) + 3 * log(1 + gap).
__constant__ uint2 kGapCost[kGapLutEntries] = {
    {0, 0}, {21845, 136278}, {20724, 215996}, {19760, 272557}, {18919, 316428},
    {18176, 352274}, {17515, 382582}, {16921, 408835}, {16384, 431992}, {15895, 452707},
    {15447, 471445}, {15035, 488553}, {14654, 504290}, {14301, 518860}, {13972, 532424},
    {13665, 545113}, {13377, 557032}, {13107, 568270}, {12853, 578900}, {12612, 588985},
    {12385, 598577}, {12170, 607724}, {11965, 616463}, {11771, 624831}, {11585, 632857},
    {11408, 640568}, {11239, 647988}, {11078, 655138}, {10923, 662037}, {10774, 668703},
    {10631, 675149}, {10494, 681391}, {10362, 687441}, {10235, 693311}, {10112, 699010},
    {9994, 704548}, {9880, 709935}, {9770, 715179}, {9663, 720286}, {9559, 725263},
    {9459, 730118}, {9362, 734856}, {9268, 739482}, {9177, 744002}, {9088, 748420},
    {9002, 752742}, {8918, 756970}, {8837, 761109}, {8758, 765163}, {8680, 769135},
    {8605, 773028}, {8532, 776846}, {8461, 780591}, {8391, 784266}, {8323, 787874},
    {8257, 791416}, {8192, 794896}, {8129, 798316}, {8067, 801676}, {8006, 804981},
    {7947, 808231}, {7890, 811428}, {7833, 814573}, {7778, 817670}, {7723, 820718},
    {7670, 823720}, {7618, 826676}, {7567, 829589}, {7517, 832459}, {7469, 835288},
    {7420, 838077}, {7373, 840827}, {7327, 843539}, {7282, 846214}, {7237, 848853},
    {7194, 851457}, {7151, 854027}, {7108, 856564}, {7067, 859068}, {7026, 861541},
    {6986, 863984}, {6947, 866396}, {6908, 868779}, {6870, 871134}, {6833, 873461},
    {6796, 875760}, {6760, 878033}, {6724, 880280}, {6689, 882502}, {6654, 884699},
    {6620, 886871}, {6587, 889020}, {6554, 891145}, {6521, 893248}, {6489, 895329},
    {6457, 897387}, {6426, 899425}, {6396, 901441}, {6365, 903437}, {6336, 905413},
    {6306, 907370}, {6277, 909307}, {6249, 911225}, {6220, 913124}, {6193, 915006},
    {6165, 916869}, {6138, 918716}, {6111, 920544}, {6085, 922357}, {6059, 924152},
    {6033, 925931}, {6008, 927695}, {5983, 929442}, {5958, 931175}, {5933, 932892},
    {5909, 934594}, {5885, 936281}, {5862, 937955}, {5838, 939614}, {5815, 941259},
    {5793, 942891}, {5770, 944509}, {5748, 946114}, {5726, 947706}, {5704, 949285},
    {5683, 950852}, {5661, 952406}, {5640, 953948}, {5620, 955478}, {5599, 956996},
    {5579, 958503}, {5559, 959998}, {5539, 961482}, {5519, 962954}, {5500, 964416},
    {5480, 965867}, {5461, 967308}, {5442, 968737}, {5424, 970157}, {5405, 971566},
    {5387, 972966}, {5369, 974355}, {5351, 975735}, {5333, 977105}, {5316, 978466},
    {5298, 979817}, {5281, 981159}, {5264, 982492}, {5247, 983816}, {5230, 985131},
    {5214, 986437}, {5197, 987735}, {5181, 989024}, {5165, 990305}, {5149, 991578},
    {5133, 992842}, {5118, 994098}, {5102, 995347}, {5087, 996587}, {5071, 997820},
    {5056, 999045}, {5041, 1000262}, {5026, 1001472}, {5012, 1002675}, {4997, 1003870},
    {4983, 1005058}, {4968, 1006239}, {4954, 1007412}, {4940, 1008579}, {4926, 1009739},
    {4912, 1010892}, {4898, 1012039}, {4885, 1013178}, {4871, 1014312}, {4858, 1015438},
    {4845, 1016559}, {4831, 1017672}, {4818, 1018780}, {4805, 1019882}, {4792, 1020977},
    {4780, 1022066}, {4767, 1023149}, {4754, 1024227}, {4742, 1025298}, {4730, 1026364},
    {4717, 1027424}, {4705, 1028478}, {4693, 1029526}, {4681, 1030569}, {4669, 1031607},
    {4657, 1032639}, {4646, 1033666}, {4634, 1034687}, {4623, 1035703}, {4611, 1036714},
    {4600, 1037720}, {4588, 1038720}, {4577, 1039716}, {4566, 1040706}, {4555, 1041692},
    {4544, 1042672}, {4533, 1043648}, {4522, 1044619}, {4512, 1045585}, {4501, 1046546},
    {4490, 1047503}, {4480, 1048455}, {4470, 1049403}, {4459, 1050346}, {4449, 1051284},
    {4439, 1052218}, {4429, 1053148}, {4418, 1054073}, {4408, 1054994}, {4398, 1055910},
    {4389, 1056823}, {4379, 1057731}, {4369, 1058635}, {4359, 1059535}, {4350, 1060430},
    {4340, 1061322}, {4331, 1062210}, {4321, 1063093}, {4312, 1063973}, {4303, 1064849},
    {4293, 1065721}, {4284, 1066589}, {4275, 1067453}, {4266, 1068313}, {4257, 1069170},
    {4248, 1070023}, {4239, 1070872}, {4230, 1071718}, {4222, 1072560}, {4213, 1073398},
    {4204, 1074233}, {4196, 1075064}, {4187, 1075892}, {4178, 1076717}, {4170, 1077537},
    {4162, 1078355}, {4153, 1079169}, {4145, 1079980}, {4137, 1080787}, {4128, 1081591},
    {4120, 1082392}, {4112, 1083190}, {4104, 1083984}, {4096, 1084775}, {4088, 1085563},
    {4080, 1086348}, {4072, 1087130}, {4064, 1087909}, {4057, 1088684}, {4049, 1089457},
    {4041, 1090226},
};

struct GapHistory {
    uint64_t last;
    uint64_t gap_q4;
};
static_assert(sizeof(GapHistory) == 2 * sizeof(uint64_t));

__device__ __forceinline__ uint64_t gap_priority(const GapHistory* history, uint32_t expert, uint64_t step) {
    if (expert == kMissing || history[expert].last == 0) return 0;
    const GapHistory& entry = history[expert];
    const uint32_t gap = max(1u, min(uint32_t(kGapLutEntries - 1), uint32_t((entry.gap_q4 + 8) >> 4)));
    const uint2 coefficients = kGapCost[gap];
    const uint64_t age = step - entry.last;
    const uint64_t bounded = age > UINT32_MAX ? UINT32_MAX : age;
    return ~(bounded * coefficients.x + coefficients.y);
}

__device__ __forceinline__ void update_gap(GapHistory& entry, uint64_t step) {
    if (entry.last == step) return;
    if (entry.last == 0) {
        entry.gap_q4 = kGapHistoryInitQ4;
    } else {
        const uint64_t age = step - entry.last;
        const uint32_t bounded = age > kGapHistoryMax ? kGapHistoryMax : uint32_t(age);
        entry.gap_q4 = min(kGapHistoryMax, (3 * uint32_t(entry.gap_q4) + (bounded << 4) + 2) >> 2);
    }
    entry.last = step;
}

struct Args {
    const uint32_t* ids;
    uint32_t* mapped;
    uint32_t* expert_slot;
    uint32_t* slot_expert;
    uint64_t* age;
    uint64_t* counters;
    uint32_t* work;
    const uint8_t* host[3];
    uint8_t* bank[3];
    uint64_t gate_bytes;
    uint64_t down_bytes;
    int routes;
    int experts;
    int slots;
};

template<bool kGap>
__device__ __forceinline__ void assign_body(Args a, GapHistory* history) {
    const int lane = threadIdx.x;
    bool missing = false;
    for (int i = lane; i < a.routes; i += kAssignThreads) missing |= a.expert_slot[a.ids[i]] == kMissing;
    if (__ballot_sync(kAssignMask, missing) == 0) {
        if (lane == 0) {
            const uint64_t now = a.counters[0] + 1;
            for (int i = 0; i < a.routes; ++i) {
                const uint32_t slot = a.expert_slot[a.ids[i]];
                a.age[slot] = now;
                a.mapped[i] = slot;
                if constexpr (kGap) update_gap(history[a.ids[i]], now);
            }
            a.work[0] = 0;
            a.counters[0] = now;
            a.counters[1] += a.routes;
        }
        return;
    }

    __shared__ uint64_t age[kExperts];
    __shared__ uint32_t protect[kProtectedWords];
    if constexpr (!kGap)
        for (int i = lane; i < a.slots; i += kAssignThreads) age[i] = a.age[i];
    if (lane < kProtectedWords) protect[lane] = 0;
    __syncthreads();
    for (int i = lane; i < a.routes; i += kAssignThreads) {
        const uint32_t slot = a.expert_slot[a.ids[i]];
        if (slot != kMissing) atomicOr(protect + slot / 32, 1u << (slot % 32));
    }
    __syncthreads();
    const uint64_t now = a.counters[0] + 1;
    if constexpr (kGap) {
        for (int i = lane; i < a.slots; i += kAssignThreads)
            if (!(protect[i / 32] & (1u << (i % 32)))) age[i] = gap_priority(history, a.slot_expert[i], now);
        __syncwarp(kAssignMask);
    }
    uint32_t fills = 0;
    for (int i = 0; i < a.routes; ++i) {
        uint32_t expert = 0, slot = kMissing;
        if (lane == 0) { expert = a.ids[i]; slot = a.expert_slot[expert]; }
        slot = __shfl_sync(kAssignMask, slot, 0);
        if (slot == kMissing) {
            uint64_t oldest = ~uint64_t(0);
            uint32_t candidate_slot = kMissing;
            for (int candidate = lane; candidate < a.slots; candidate += kAssignThreads) {
                if (!(protect[candidate / 32] & (1u << (candidate % 32))) && age[candidate] < oldest) {
                    oldest = age[candidate];
                    candidate_slot = uint32_t(candidate);
                }
            }
#pragma unroll
            for (int offset = kAssignThreads / 2; offset > 0; offset >>= 1) {
                const uint64_t other_age = __shfl_down_sync(kAssignMask, static_cast<unsigned long long>(oldest), offset);
                const uint32_t other_slot = __shfl_down_sync(kAssignMask, candidate_slot, offset);
                if (lane + offset < kAssignThreads &&
                    (other_age < oldest || (other_age == oldest && other_slot < candidate_slot))) {
                    oldest = other_age;
                    candidate_slot = other_slot;
                }
            }
            slot = __shfl_sync(kAssignMask, candidate_slot, 0);
            if (lane == 0) {
                const uint32_t previous = a.slot_expert[slot];
                if (previous != kMissing) a.expert_slot[previous] = kMissing;
                a.slot_expert[slot] = expert;
                a.expert_slot[expert] = slot;
                protect[slot / 32] |= 1u << (slot % 32);
                a.work[1 + 2 * fills] = expert;
                a.work[2 + 2 * fills] = slot;
                ++fills;
            }
        }
        if (lane == 0) {
            age[slot] = now;
            a.age[slot] = now;
            a.mapped[i] = slot;
            if constexpr (kGap) update_gap(history[expert], now);
        }
        __syncwarp(kAssignMask);
    }
    if (lane == 0) {
        a.work[0] = fills;
        a.counters[0] = now;
        a.counters[1] += a.routes;
        a.counters[2] += fills;
        a.counters[3] += uint64_t(fills) * (2 * a.gate_bytes + a.down_bytes);
    }
}

__global__ __launch_bounds__(kAssignThreads) void assign(Args a) {
    assign_body<false>(a, nullptr);
}

__global__ __launch_bounds__(kAssignThreads) void assign_gap(Args a, GapHistory* history) {
    assign_body<true>(a, history);
}

bool valid_gap(const Args& a, const uint64_t* history) {
    return history && a.experts == kExperts && a.slots >= kRoutes && a.slots <= kExperts &&
           a.routes >= 1 && a.routes <= kRoutes;
}

__global__ void fill(Args a) {
    const uint32_t fills = a.work[0];
    for (uint32_t job = 0; job < fills; ++job) {
        const uint32_t expert = a.work[1 + 2 * job], slot = a.work[2 + 2 * job];
#pragma unroll
        for (int plane = 0; plane < 3; ++plane) {
            const uint64_t plane_bytes = plane == 2 ? a.down_bytes : a.gate_bytes;
            const uint4* src = reinterpret_cast<const uint4*>(a.host[plane] + uint64_t(expert) * plane_bytes);
            uint4* dst = reinterpret_cast<uint4*>(a.bank[plane] + uint64_t(slot) * plane_bytes);
            const uint64_t vectors = plane_bytes / sizeof(uint4);
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors;
                 i += uint64_t(gridDim.x) * blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}
}

extern "C" int mistralrs_v100_dsv41_expert_cache(const dsv41_cache::Args* args, cudaStream_t stream) {
    const auto& a = *args;
    if (a.experts < 1 || a.experts > dsv41_cache::kExperts || a.slots < 1 || a.slots > a.experts ||
        a.routes < 1 || a.routes > dsv41_cache::kRoutes || a.slots < min(a.experts, dsv41_cache::kRoutes))
        return int(cudaErrorInvalidValue);
    dsv41_cache::assign<<<1, dsv41_cache::kAssignThreads, 0, stream>>>(a);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    dsv41_cache::fill<<<dsv41_cache::kCopyBlocks, dsv41_cache::kCopyThreads, 0, stream>>>(a);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_dsv41_expert_cache_assign(const dsv41_cache::Args* args, cudaStream_t stream) {
    const auto& a = *args;
    if (a.experts < 1 || a.experts > dsv41_cache::kExperts || a.slots < 1 || a.slots > a.experts ||
        a.routes < 1 || a.routes > dsv41_cache::kRoutes || a.slots < min(a.experts, dsv41_cache::kRoutes))
        return int(cudaErrorInvalidValue);
    dsv41_cache::assign<<<1, dsv41_cache::kAssignThreads, 0, stream>>>(a);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_dsv41_expert_cache_assign_gap(
    const dsv41_cache::Args* args, uint64_t* history, cudaStream_t stream) {
    if (!dsv41_cache::valid_gap(*args, history)) return int(cudaErrorInvalidValue);
    dsv41_cache::assign_gap<<<1, dsv41_cache::kAssignThreads, 0, stream>>>(
        *args, reinterpret_cast<dsv41_cache::GapHistory*>(history));
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_dsv41_expert_cache_gap(
    const dsv41_cache::Args* args, uint64_t* history, cudaStream_t stream) {
    const int status = mistralrs_v100_dsv41_expert_cache_assign_gap(args, history, stream);
    if (status != 0) return status;
    dsv41_cache::fill<<<dsv41_cache::kCopyBlocks, dsv41_cache::kCopyThreads, 0, stream>>>(*args);
    return int(cudaGetLastError());
}

namespace dsv41_scatter {
constexpr int kThreads = 256;

struct Args {
    const uint16_t* input;
    const uint32_t* routes;
    uint16_t* output;
    uint64_t rows;
    uint64_t hidden;
};

__global__ void scatter(Args a) {
    const uint64_t row = blockIdx.x;
    const uint64_t target = uint64_t(a.routes[row]) * a.hidden;
    const uint64_t source = row * a.hidden;
    for (uint64_t column = threadIdx.x; column < a.hidden; column += blockDim.x) {
        a.output[target + column] = a.input[source + column];
    }
}
}

extern "C" int mistralrs_v100_dsv41_route_scatter(const dsv41_scatter::Args* args, cudaStream_t stream) {
    const auto& a = *args;
    if (!a.input || !a.routes || !a.output || a.rows == 0 || a.rows > uint64_t(INT32_MAX) || a.hidden == 0)
        return int(cudaErrorInvalidValue);
    dsv41_scatter::scatter<<<unsigned(a.rows), dsv41_scatter::kThreads, 0, stream>>>(a);
    return int(cudaGetLastError());
}
