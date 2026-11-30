// SPDX-License-Identifier: MIT AND Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <type_traits>
#include "v100_gguf_iq_tables.cuh"

namespace glm5 {

constexpr int kWarp = 32;
constexpr int kSuperBlock = 256;
constexpr int kAccumulators = 4;
constexpr int kXVector = 8;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeIq2Xxs = 16;
constexpr int kTypeIq2Xs = 17;
constexpr int kTypeIq3Xxs = 18;
constexpr int kTypeIq1S = 19;
constexpr int kTypeIq3S = 21;
constexpr int kTypeIq2S = 22;
constexpr int kTypeIq4Xs = 23;
constexpr int kTypeIq1M = 29;

constexpr int kQ8_0Bytes = 272;
constexpr int kIq2XxsBytes = 66;
constexpr int kIq2XsBytes = 74;
constexpr int kIq3XxsBytes = 98;
constexpr int kIq1SBytes = 50;
constexpr int kIq3SBytes = 110;
constexpr int kIq2SBytes = 82;
constexpr int kIq4XsBytes = 136;
constexpr int kIq1MBytes = 56;

constexpr int kIq2XxsGrid = 0;
constexpr int kIq2XsGrid = 2048;
constexpr int kIq2SGrid = 6144;
constexpr int kIq3XxsGrid = 14336;
constexpr int kIq3SGrid = 15360;
constexpr int kIq1Grid = 17408;

constexpr int kIq2XxsWords = 512;
constexpr int kIq2XsWords = 1024;
constexpr int kIq2SWords = 2048;
constexpr int kIq3XxsWords = 256;
constexpr int kIq3SWords = 512;
constexpr int kIq1Words = 4096;

static __device__ const int8_t kIq4[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__host__ __device__ constexpr bool known_type(int type) {
    return type == kTypeQ8_0 || type == kTypeIq2Xxs || type == kTypeIq2Xs || type == kTypeIq3Xxs ||
           type == kTypeIq1S || type == kTypeIq3S || type == kTypeIq2S || type == kTypeIq4Xs ||
           type == kTypeIq1M;
}

__host__ __device__ constexpr int block_bytes(int type) {
    switch (type) {
    case kTypeQ8_0: return kQ8_0Bytes;
    case kTypeIq2Xxs: return kIq2XxsBytes;
    case kTypeIq2Xs: return kIq2XsBytes;
    case kTypeIq3Xxs: return kIq3XxsBytes;
    case kTypeIq1S: return kIq1SBytes;
    case kTypeIq3S: return kIq3SBytes;
    case kTypeIq2S: return kIq2SBytes;
    case kTypeIq4Xs: return kIq4XsBytes;
    default: return kIq1MBytes;
    }
}

__host__ __device__ constexpr int book_words(int type) {
    switch (type) {
    case kTypeIq2Xxs: return kIq2XxsWords;
    case kTypeIq2Xs: return kIq2XsWords;
    case kTypeIq2S: return kIq2SWords;
    case kTypeIq3Xxs: return kIq3XxsWords;
    case kTypeIq3S: return kIq3SWords;
    case kTypeIq1S:
    case kTypeIq1M: return kIq1Words;
    default: return 0;
    }
}

struct EncodedBlock {
    const uint8_t* data;
    __device__ __forceinline__ uint8_t operator[](int index) const { return data[index * kWarp]; }
};

__device__ __forceinline__ uint16_t word16(EncodedBlock b, int p) {
    return uint16_t(b[p]) | (uint16_t(b[p + 1]) << 8);
}

__device__ __forceinline__ uint32_t word32(EncodedBlock b, int p) {
    return uint32_t(word16(b, p)) | (uint32_t(word16(b, p + 2)) << 16);
}

__device__ __forceinline__ uint32_t signs(uint32_t x) {
    return x | ((__popc(x) & 1) << 7);
}

template<int Type> struct Book { static constexpr int kOffset = 0, kWords = 0; };
template<> struct Book<kTypeIq2Xxs> { static constexpr int kOffset = kIq2XxsGrid, kWords = kIq2XxsWords; };
template<> struct Book<kTypeIq2Xs> { static constexpr int kOffset = kIq2XsGrid, kWords = kIq2XsWords; };
template<> struct Book<kTypeIq2S> { static constexpr int kOffset = kIq2SGrid, kWords = kIq2SWords; };
template<> struct Book<kTypeIq3Xxs> { static constexpr int kOffset = kIq3XxsGrid, kWords = kIq3XxsWords; };
template<> struct Book<kTypeIq3S> { static constexpr int kOffset = kIq3SGrid, kWords = kIq3SWords; };
template<> struct Book<kTypeIq1S> { static constexpr int kOffset = kIq1Grid, kWords = kIq1Words; };
template<> struct Book<kTypeIq1M> { static constexpr int kOffset = kIq1Grid, kWords = kIq1Words; };

__host__ __device__ constexpr uint32_t iq1_selector(uint32_t u) { return 0x10 + 0x22 * u; }

template<int Type, bool kTable>
__device__ __forceinline__ void stage_book(uint32_t* book) {
    if constexpr (Book<Type>::kWords == 0) return;
    for (int i = threadIdx.x; i < Book<Type>::kWords; i += blockDim.x) {
        const uint32_t word = *reinterpret_cast<const uint32_t*>(iq_codebooks + Book<Type>::kOffset + 4 * i);
        if constexpr (Type != kTypeIq1M && Type != kTypeIq1S) {
            book[i] = word;
        } else if constexpr (!kTable) {
            book[i] = __vadd4(word, 0x01010101u);
        } else {
            uint32_t selectors = 0;
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) {
                selectors |= iq1_selector(((word >> (8 * byte)) + 1) & 0xff) << (8 * byte);
            }
            book[i] = selectors;
        }
    }
}

constexpr uint32_t kHalfExponentBytes = 0x64646464u;
constexpr uint32_t kHalf1024Pair = 0x64006400u;
constexpr uint32_t kHalfSignPair = 0x80008000u;
constexpr uint32_t kSignPairCopy = 0x8001u;
constexpr uint32_t kHalfQuarterPair = 0x34003400u;
constexpr uint32_t kHalfEighthPair = 0x30003000u;
constexpr uint32_t kHalfNegative1024Pair = 0xe400e400u;
constexpr uint32_t kHalfNegativeSevenEighthsPair = 0xbb00bb00u;
constexpr uint32_t kHalfNegativeNineEighthsPair = 0xbc80bc80u;
constexpr uint32_t kSelectLowPair = 0x5140;
constexpr uint32_t kSelectHighPair = 0x5342;

__device__ __forceinline__ half2 as_half2(uint32_t bits) { return *reinterpret_cast<const half2*>(&bits); }
__device__ __forceinline__ uint32_t as_bits(half2 pair) { return *reinterpret_cast<const uint32_t*>(&pair); }

__device__ __forceinline__ half2 splat_count(int m) {
    return __hsub2(as_half2(kHalf1024Pair | (uint32_t(m) * 0x00010001u)), as_half2(kHalf1024Pair));
}

struct LatticeScale {
    half2 factor;
    half2 bias;
};

template<int kShift>
__device__ __forceinline__ LatticeScale lattice_scale(int m) {
    half2 factor = splat_count(m);
    if constexpr (kShift > 0) {
        factor = __hmul2(factor, as_half2(kShift == 2 ? kHalfQuarterPair : kHalfEighthPair));
    }
    return {factor, __hmul2(factor, as_half2(kHalfNegative1024Pair))};
}

__device__ __forceinline__ uint32_t lattice_pair(uint32_t word, int pair, const LatticeScale& scale, half2 d) {
    const uint32_t biased = __byte_perm(word, kHalfExponentBytes, pair ? kSelectHighPair : kSelectLowPair);
    return as_bits(__hmul2(__hfma2(as_half2(biased), scale.factor, scale.bias), d));
}

__device__ __forceinline__ void fma_pair(uint32_t coefficients, float x0, float x1, float& acc0, float& acc1) {
    const float2 c = __half22float2(as_half2(coefficients));
    acc0 = fmaf(x0, c.x, acc0);
    acc1 = fmaf(x1, c.y, acc1);
}

__device__ __forceinline__ float moe_term(float x, float coefficient, float sum) {
    return fmaf(x, __half2float(__float2half_rn(coefficient)), sum);
}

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

__device__ __forceinline__ void stage_x(const half* source, float* target, int count) {
    for (int i = threadIdx.x; i < count / kXVector; i += blockDim.x) {
        float v[kXVector];
        XHalf{source}.load8(i * kXVector, v);
        *reinterpret_cast<float4*>(target + i * kXVector) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(target + i * kXVector + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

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
            const LatticeScale scale = lattice_scale<3>(1 + 2 * int(meta >> 28));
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
                const LatticeScale scale = lattice_scale<3>(1 + 2 * ((scales >> (4 * (octet / 2))) & 15));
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

template<> struct ExpertRows<kTypeIq2S> {
    static constexpr int kBytes = kIq2SBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg&,
                                                      float (&acc)[kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const int high = b[66 + group];
            const int scales = b[74 + group];
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const int index = b[2 + group * 4 + octet] | (((high >> (2 * octet)) & 3) << 8);
                const LatticeScale scale = lattice_scale<3>(1 + 2 * ((scales >> (4 * (octet / 2))) & 15));
                const uint32_t copies = uint32_t(b[34 + group * 4 + octet]) * kSignPairCopy;
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
                const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * index);
                const uint32_t words[2] = {entry.x, entry.y};
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    fma_pair(SignArith::flip(copies, 2 * part, lattice_pair(words[part], 0, scale, d)), xv[4 * part], xv[4 * part + 1], acc[0],
                             acc[1]);
                    fma_pair(SignArith::flip(copies, 2 * part + 1, lattice_pair(words[part], 1, scale, d)), xv[4 * part + 2], xv[4 * part + 3],
                             acc[2], acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq3Xxs> {
    static constexpr int kBytes = kIq3XxsBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg& sg,
                                                      float (&acc)[kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const uint32_t meta = word32(b, 66 + group * 4);
            const LatticeScale scale = lattice_scale<2>(1 + 2 * int(meta >> 28));
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const auto s = sg.prepare((meta >> (7 * octet)) & 127);
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const uint32_t word = book[b[2 + group * 8 + octet * 2 + part]];
                    fma_pair(Sg::flip(s, 2 * part, lattice_pair(word, 0, scale, d)), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                    fma_pair(Sg::flip(s, 2 * part + 1, lattice_pair(word, 1, scale, d)), xv[4 * part + 2], xv[4 * part + 3], acc[2], acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq3S> {
    static constexpr int kBytes = kIq3SBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg&,
                                                      float (&acc)[kAccumulators]) {
        const half2 d = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const int local = (b[106 + group / 2] >> (4 * (group % 2))) & 15;
            const LatticeScale scale = lattice_scale<0>(1 + 2 * local);
            const int high = b[66 + group];
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const uint32_t copies = uint32_t(b[74 + group * 4 + octet]) * kSignPairCopy;
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const uint32_t word = book[b[2 + group * 8 + octet * 2 + part] | (((high >> (octet * 2 + part)) & 1) << 8)];
                    fma_pair(SignArith::flip(copies, 2 * part, lattice_pair(word, 0, scale, d)), xv[4 * part], xv[4 * part + 1], acc[0],
                             acc[1]);
                    fma_pair(SignArith::flip(copies, 2 * part + 1, lattice_pair(word, 1, scale, d)), xv[4 * part + 2], xv[4 * part + 3],
                             acc[2], acc[3]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq4Xs> {
    static constexpr int kBytes = kIq4XsBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t*, const X& x, const Sg&,
                                                      float (&acc)[kAccumulators]) {
        const float d = __half2float(__ushort_as_half(word16(b, 0)));
        const int high = word16(b, 2);
#pragma unroll 1
        for (int pair = 0; pair < 4; ++pair) {
#pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                const int group = pair * 2 + odd;
                const int local = ((b[4 + pair] >> (4 * odd)) & 15) | (((high >> (2 * group)) & 3) << 4);
                const float scale = d * (local - 32);
                float xv[4][kXVector];
#pragma unroll
                for (int v = 0; v < 4; ++v) x.load8(group * 32 + v * kXVector, xv[v]);
#pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    const int byte = b[8 + group * 16 + lane];
                    acc[odd] = moe_term(xv[lane / 8][lane % 8], scale * kIq4[byte & 15], acc[odd]);
                    acc[2 + odd] = moe_term(xv[2 + lane / 8][lane % 8], scale * kIq4[byte >> 4], acc[2 + odd]);
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq1S> {
    static constexpr int kBytes = kIq1SBytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t* book, const X& x, const Sg& sg,
                                                      float (&acc)[kAccumulators]) {
        const half2 base = __half2half2(__ushort_as_half(word16(b, 0)));
#pragma unroll 2
        for (int group = 0; group < 8; ++group) {
            const uint16_t high = word16(b, 34 + group * 2);
            const int local = (high >> 12) & 7;
            const int neg = (high >> 15) & 1;
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                const int index = b[2 + group * 4 + octet] | (((high >> (3 * octet)) & 7) << 8);
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
                const uint2 entry = *reinterpret_cast<const uint2*>(book + 2 * index);
                const uint32_t words[2] = {entry.x, entry.y};
                if constexpr (std::is_same<Sg, SignLut>::value) {
                    const uint2 lut = reinterpret_cast<const uint2*>(sg.table)[(local << 1) | neg];
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        fma_pair(iq1_table_pair(words[part], 0, lut, base), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                        fma_pair(iq1_table_pair(words[part], 1, lut, base), xv[4 * part + 2], xv[4 * part + 3], acc[2], acc[3]);
                    }
                } else {
                    const Iq1Scale scale = iq1_scale(2 * local + 1);
                    const half2 delta_term = iq1_delta_term(scale, neg != 0);
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        fma_pair(iq1_pair(words[part], 0, scale, delta_term, base), xv[4 * part], xv[4 * part + 1], acc[0], acc[1]);
                        fma_pair(iq1_pair(words[part], 1, scale, delta_term, base), xv[4 * part + 2], xv[4 * part + 3], acc[2], acc[3]);
                    }
                }
            }
        }
    }
};

template<> struct ExpertRows<kTypeIq1M> {
    static constexpr int kBytes = kIq1MBytes;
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
                        const half2 delta_term = iq1_delta_term(scale, (nibble & 8) != 0);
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

template<> struct ExpertRows<kTypeQ8_0> {
    static constexpr int kBytes = kQ8_0Bytes;
    template<typename X, typename Sg>
    __device__ __forceinline__ static void accumulate(EncodedBlock b, const uint32_t*, const X& x, const Sg&,
                                                      float (&acc)[kAccumulators]) {
#pragma unroll 1
        for (int group = 0; group < 8; ++group) {
            const float d = __half2float(__ushort_as_half(word16(b, group * 34)));
#pragma unroll
            for (int octet = 0; octet < 4; ++octet) {
                float xv[kXVector];
                x.load8(group * 32 + octet * 8, xv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int8_t q = int8_t(b[group * 34 + 2 + octet * 8 + j]);
                    acc[j % 4] = moe_term(xv[j], d * float(q), acc[j % 4]);
                }
            }
        }
    }
};

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ half swiglu_act(half gate, half up, float weight, float swiglu_limit) {
    float g = __half2float(gate);
    float u = __half2float(up);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    return __float2half_rn((silu(g) * u) * weight);
}

}  // namespace glm5

struct Glm5MoeArgs {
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
    uint64_t up_row_bytes;
    uint64_t down_row_bytes;
    int gate_type;
    int up_type;
    int down_type;
    int tokens;
    int topk;
    int hidden;
    int inter;
    float swiglu_limit;
};

namespace glm5 {

constexpr int kMaxTokens = 8;
constexpr int kMaxTopk = 16;
constexpr int kHidden = 4096;
constexpr int kHiddenBlocks = kHidden / kSuperBlock;
constexpr int kSplit = 16;
constexpr int kGateUpWarps = 16;
constexpr int kGateUpWarpsQ8 = 8;
constexpr int kDownMaxWarps = 16;
constexpr int kDownMaxWarpsQ8 = 8;
constexpr int kMaxDownBlocks = 16;
constexpr size_t kDefaultSharedBytes = 48 * 1024;
constexpr size_t kOptInSharedBytes = 96 * 1024;
constexpr size_t kPartialBytes = 2 * kSplit * kWarp * sizeof(float);
constexpr int kElementwiseThreads = 256;
constexpr unsigned kElementwiseMaxBlocks = 4096;
constexpr int kMaxDevices = 64;

using OptInState = std::atomic<int>[kMaxDevices];

// cudaFuncSetAttribute only reaches the current device, so in-process TP ranks each need their own opt-in.
template<typename Kernel>
cudaError_t opt_in_shared(Kernel* kernel, int bytes, OptInState& state) {
    int device = 0;
    const cudaError_t found = cudaGetDevice(&device);
    if (found != cudaSuccess) return found;
    if (device >= kMaxDevices) return cudaErrorInvalidDevice;
    int cached = state[device].load(std::memory_order_acquire);
    if (cached == 0) {
        cached = int(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) + 1;
        state[device].store(cached, std::memory_order_release);
    }
    return cudaError_t(cached - 1);
}

static_assert(kHiddenBlocks == kSplit, "GLM-5.3-Flash hidden 4096 maps 1:1 to 16 superblocks");

__device__ __forceinline__ const uint8_t* stage_region(const uint8_t* region, int bytes, uint4* staged, int lane) {
    const uint4* source = reinterpret_cast<const uint4*>(region);
    __syncwarp();
    for (int i = lane; i < bytes / int(sizeof(uint4)); i += kWarp) staged[i] = __ldcs(source + i);
    __syncwarp();
    return reinterpret_cast<const uint8_t*>(staged) + lane;
}

template<int Type>
__host__ __device__ constexpr int gate_up_warps() {
    return Type == kTypeQ8_0 ? kGateUpWarpsQ8 : kGateUpWarps;
}

__host__ __device__ constexpr int down_max_warps(int type) {
    return type == kTypeQ8_0 ? kDownMaxWarpsQ8 : kDownMaxWarps;
}

template<int Type>
constexpr bool ship_gate_up_x_smem() { return true; }

template<int Type>
constexpr bool ship_down_x_smem() { return false; }

__host__ __device__ constexpr bool ship_table_for(int type) {
    return type == kTypeIq1M || type == kTypeIq1S;
}

template<int Type>
constexpr bool ship_table() { return ship_table_for(Type); }

template<int Type, bool kSignLut>
__host__ __device__ constexpr int lut_words() {
    return !kSignLut ? 0 : (Type == kTypeIq1M || Type == kTypeIq1S) ? kIq1LutEntries * 2 : kSignEntries * 4;
}

template<int Type, bool kSignLut>
__device__ __forceinline__ void stage_table(uint4* lut) {
    if constexpr (!kSignLut) return;
    if constexpr (Type == kTypeIq1M || Type == kTypeIq1S) {
        stage_iq1_lut(reinterpret_cast<uint2*>(lut));
    } else {
        stage_signs(lut);
    }
}

template<bool kSignLut>
__device__ __forceinline__ auto sign_source(uint4* lut) {
    if constexpr (kSignLut) return SignLut{lut};
    else return SignArith{};
}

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

// kMode 0: fused gate + up + swiglu; kMode 1: gate only; kMode 2: up + swiglu with gate in a.act.
template<int Type, bool kXSmem, bool kSignLut, int kMode>
__device__ __forceinline__ void gate_up_body(const Glm5MoeArgs& a, uint32_t* shared) {
    constexpr int kRegion = ExpertRows<Type>::kBytes * kWarp;
    constexpr int kWarps = gate_up_warps<Type>();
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
    constexpr int kFirstProj = kMode == 2 ? 1 : 0;
    constexpr int kLastProj = kMode == 1 ? 1 : 2;
#pragma unroll 1
    for (int projection = kFirstProj; projection < kLastProj; ++projection) {
        const uint64_t row_bytes = projection ? a.up_row_bytes : a.gate_row_bytes;
        const uint64_t tile = (row0 / kWarp) * row_bytes * kWarp;
        const uint8_t* plane = (projection ? a.up : a.gate) + tile;
        for (int block = warp; block < kHiddenBlocks; block += kWarps) {
            float acc[kAccumulators] = {};
            const uint8_t* row = stage_region(plane + uint64_t(block) * kRegion, kRegion, staged, lane);
            ExpertRows<Type>::accumulate(EncodedBlock{row}, book, Activations<kXSmem>::at(x, x32, block * kSuperBlock), sg, acc);
            partial[(projection * kSplit + block) * kWarp + lane] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
        }
    }
    __syncthreads();
    if (warp != 0) return;
    const uint64_t idx = uint64_t(route) * a.inter + blockIdx.x * kWarp + lane;
    if constexpr (kMode == 0) {
        float g = partial[lane];
        float u = partial[kSplit * kWarp + lane];
        for (int w = 1; w < kSplit; ++w) {
            g += partial[w * kWarp + lane];
            u += partial[(kSplit + w) * kWarp + lane];
        }
        a.act[idx] = swiglu_act(__float2half_rn(g), __float2half_rn(u), a.route_weights[route], a.swiglu_limit);
    } else if constexpr (kMode == 1) {
        float g = partial[lane];
        for (int w = 1; w < kSplit; ++w) g += partial[w * kWarp + lane];
        a.act[idx] = __float2half_rn(g);
    } else {
        float u = partial[kSplit * kWarp + lane];
        for (int w = 1; w < kSplit; ++w) u += partial[(kSplit + w) * kWarp + lane];
        a.act[idx] = swiglu_act(a.act[idx], __float2half_rn(u), a.route_weights[route], a.swiglu_limit);
    }
}

template<int Type, bool kXSmem, bool kSignLut, int kMode>
__global__ void __launch_bounds__(gate_up_warps<Type>() * kWarp, 1) glm5_moe_gate_up(Glm5MoeArgs a) {
    extern __shared__ __align__(16) uint32_t gate_up_shared[];
    gate_up_body<Type, kXSmem, kSignLut, kMode>(a, gate_up_shared);
}

template<int Type, bool kXSmem, bool kSignLut>
__device__ __forceinline__ void down_body(const Glm5MoeArgs& a, uint32_t* shared) {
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
    if (kXSmem) {
        for (int slot = 0; slot < a.topk; ++slot) {
            stage_x(a.act + uint64_t(token * a.topk + slot) * a.inter, act32 + slot * a.inter, a.inter);
        }
    }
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

template<int Type, bool kXSmem, bool kSignLut>
__global__ void __launch_bounds__(down_max_warps(Type) * kWarp, 1) glm5_moe_down(Glm5MoeArgs a) {
    extern __shared__ __align__(16) uint32_t down_shared[];
    down_body<Type, kXSmem, kSignLut>(a, down_shared);
}

__global__ void __launch_bounds__(kElementwiseThreads) glm5_swiglu_tail(const half2* gate, const half2* up, const float* weights,
                                                                        half2* act, uint64_t pairs, int pairs_per_row,
                                                                        float swiglu_limit) {
    for (uint64_t i = uint64_t(blockIdx.x) * kElementwiseThreads + threadIdx.x; i < pairs;
         i += uint64_t(gridDim.x) * kElementwiseThreads) {
        const float w = weights[i / pairs_per_row];
        const half2 g = gate[i];
        const half2 u = up[i];
        act[i] = __halves2half2(swiglu_act(__low2half(g), __low2half(u), w, swiglu_limit),
                                swiglu_act(__high2half(g), __high2half(u), w, swiglu_limit));
    }
}

__global__ void __launch_bounds__(kElementwiseThreads) glm5_route_sum(const half* down, const half* shared_out, float* out,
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

template<int Type, bool kXSmem, bool kSignLut>
__host__ constexpr size_t gate_up_shared_bytes() {
    return (size_t(Book<Type>::kWords) + lut_words<Type, kSignLut>() + (kXSmem ? kHidden : 0)) * sizeof(uint32_t) + kPartialBytes +
           size_t(gate_up_warps<Type>()) * ExpertRows<Type>::kBytes * kWarp;
}

template<int Type, int kMode = 0, bool kXSmem = ship_gate_up_x_smem<Type>(), bool kSignLut = ship_table<Type>()>
int launch_gate_up(const Glm5MoeArgs& a, cudaStream_t stream) {
    constexpr size_t kSmem = gate_up_shared_bytes<Type, kXSmem, kSignLut>();
    static_assert(kSmem <= kOptInSharedBytes, "GLM-5.3-Flash gate/up block fits SM70 shared memory");
    if (kSmem > kDefaultSharedBytes) {
        static OptInState state;
        const cudaError_t allowed = opt_in_shared(glm5_moe_gate_up<Type, kXSmem, kSignLut, kMode>, int(kSmem), state);
        if (allowed != cudaSuccess) return int(allowed);
    }
    glm5_moe_gate_up<Type, kXSmem, kSignLut, kMode>
        <<<dim3(a.inter / kWarp, a.tokens * a.topk), gate_up_warps<Type>() * kWarp, kSmem, stream>>>(a);
    return int(cudaGetLastError());
}

template<int kMode>
int dispatch_gate_up_mode(int type, const Glm5MoeArgs& a, cudaStream_t stream) {
    switch (type) {
    case kTypeQ8_0: return launch_gate_up<kTypeQ8_0, kMode>(a, stream);
    case kTypeIq2Xxs: return launch_gate_up<kTypeIq2Xxs, kMode>(a, stream);
    case kTypeIq2Xs: return launch_gate_up<kTypeIq2Xs, kMode>(a, stream);
    case kTypeIq2S: return launch_gate_up<kTypeIq2S, kMode>(a, stream);
    case kTypeIq3Xxs: return launch_gate_up<kTypeIq3Xxs, kMode>(a, stream);
    case kTypeIq3S: return launch_gate_up<kTypeIq3S, kMode>(a, stream);
    case kTypeIq4Xs: return launch_gate_up<kTypeIq4Xs, kMode>(a, stream);
    case kTypeIq1S: return launch_gate_up<kTypeIq1S, kMode>(a, stream);
    default: return launch_gate_up<kTypeIq1M, kMode>(a, stream);
    }
}

constexpr int kLutWordsSign = kSignEntries * 4;

size_t down_shared_bytes(int type, int topk, int inter, bool x_smem, bool sign_lut) {
    const int items = topk * (inter / kSuperBlock);
    const int max_w = down_max_warps(type);
    const int warps = items < max_w ? items : max_w;
    const size_t lut = !sign_lut ? 0 : (type == kTypeIq1M || type == kTypeIq1S) ? kIq1LutEntries * 2 : kLutWordsSign;
    const size_t x32 = x_smem ? size_t(topk) * inter : 0;
    return (size_t(book_words(type)) + lut + x32) * sizeof(uint32_t) + size_t(items) * kWarp * sizeof(float) +
           size_t(warps) * block_bytes(type) * kWarp;
}

template<int Type, bool kXSmem = ship_down_x_smem<Type>(), bool kSignLut = ship_table<Type>()>
int launch_down(const Glm5MoeArgs& a, cudaStream_t stream) {
    const int items = a.topk * (a.inter / kSuperBlock);
    const int max_w = down_max_warps(Type);
    const int warps = items < max_w ? items : max_w;
    const size_t smem = down_shared_bytes(Type, a.topk, a.inter, kXSmem, kSignLut);
    if (smem > kOptInSharedBytes) return int(cudaErrorInvalidValue);
    if (smem > kDefaultSharedBytes) {
        static OptInState state;
        const cudaError_t allowed = opt_in_shared(glm5_moe_down<Type, kXSmem, kSignLut>, int(kOptInSharedBytes), state);
        if (allowed != cudaSuccess) return int(allowed);
    }
    glm5_moe_down<Type, kXSmem, kSignLut><<<dim3(a.hidden / kWarp, a.tokens), warps * kWarp, smem, stream>>>(a);
    return int(cudaGetLastError());
}

unsigned elementwise_blocks(uint64_t values) {
    const uint64_t blocks = (values + kElementwiseThreads - 1) / kElementwiseThreads;
    return unsigned(blocks < kElementwiseMaxBlocks ? blocks : kElementwiseMaxBlocks);
}

}  // namespace glm5

extern "C" bool mistralrs_v100_glm5_moe_decode_supported(
    int gate_type, int up_type, int down_type, int tokens, int topk, int hidden, int inter) {
    return glm5::known_type(gate_type) && glm5::known_type(up_type) && glm5::known_type(down_type) &&
           tokens >= 1 && tokens <= glm5::kMaxTokens && topk >= 1 && topk <= glm5::kMaxTopk &&
           hidden == glm5::kHidden && inter > 0 && inter % glm5::kSuperBlock == 0 &&
           inter / glm5::kSuperBlock <= glm5::kMaxDownBlocks &&
           glm5::down_shared_bytes(down_type, topk, inter, false, glm5::ship_table_for(down_type)) <= glm5::kOptInSharedBytes;
}

extern "C" int mistralrs_v100_glm5_moe_gate_up(const Glm5MoeArgs* args, cudaStream_t stream) {
    const Glm5MoeArgs& a = *args;
    if (!mistralrs_v100_glm5_moe_decode_supported(a.gate_type, a.up_type, a.down_type, a.tokens, a.topk, a.hidden, a.inter)) {
        return int(cudaErrorInvalidValue);
    }
    if (a.gate_type == a.up_type) {
        return glm5::dispatch_gate_up_mode<0>(a.gate_type, a, stream);
    }
    const int status = glm5::dispatch_gate_up_mode<1>(a.gate_type, a, stream);
    return status ? status : glm5::dispatch_gate_up_mode<2>(a.up_type, a, stream);
}

extern "C" int mistralrs_v100_glm5_moe_down(const Glm5MoeArgs* args, cudaStream_t stream) {
    const Glm5MoeArgs& a = *args;
    if (!mistralrs_v100_glm5_moe_decode_supported(a.gate_type, a.up_type, a.down_type, a.tokens, a.topk, a.hidden, a.inter)) {
        return int(cudaErrorInvalidValue);
    }
    switch (a.down_type) {
    case glm5::kTypeQ8_0: return glm5::launch_down<glm5::kTypeQ8_0>(a, stream);
    case glm5::kTypeIq2Xxs: return glm5::launch_down<glm5::kTypeIq2Xxs>(a, stream);
    case glm5::kTypeIq2Xs: return glm5::launch_down<glm5::kTypeIq2Xs>(a, stream);
    case glm5::kTypeIq2S: return glm5::launch_down<glm5::kTypeIq2S>(a, stream);
    case glm5::kTypeIq3Xxs: return glm5::launch_down<glm5::kTypeIq3Xxs>(a, stream);
    case glm5::kTypeIq3S: return glm5::launch_down<glm5::kTypeIq3S>(a, stream);
    case glm5::kTypeIq4Xs: return glm5::launch_down<glm5::kTypeIq4Xs>(a, stream);
    case glm5::kTypeIq1S: return glm5::launch_down<glm5::kTypeIq1S>(a, stream);
    default: return glm5::launch_down<glm5::kTypeIq1M>(a, stream);
    }
}

extern "C" int mistralrs_v100_glm5_moe_decode(const Glm5MoeArgs* args, cudaStream_t stream) {
    const int status = mistralrs_v100_glm5_moe_gate_up(args, stream);
    return status ? status : mistralrs_v100_glm5_moe_down(args, stream);
}

extern "C" int mistralrs_v100_glm5_moe_swiglu_tail(
    const void* gate, const void* up, const float* weights, void* act, uint64_t rows, int inter, float swiglu_limit,
    cudaStream_t stream) {
    if (inter <= 0 || inter % 2 != 0 || rows == 0) return int(cudaErrorInvalidValue);
    const uint64_t pairs = rows * uint64_t(inter / 2);
    glm5::glm5_swiglu_tail<<<glm5::elementwise_blocks(pairs), glm5::kElementwiseThreads, 0, stream>>>(
        static_cast<const half2*>(gate), static_cast<const half2*>(up), weights, static_cast<half2*>(act), pairs,
        inter / 2, swiglu_limit);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_moe_route_sum(
    const void* down, const void* shared_out, float* out, uint64_t tokens, int topk, int hidden, cudaStream_t stream) {
    if (topk < 1 || hidden < 1 || tokens == 0) return int(cudaErrorInvalidValue);
    const uint64_t values = tokens * uint64_t(hidden);
    glm5::glm5_route_sum<<<glm5::elementwise_blocks(values), glm5::kElementwiseThreads, 0, stream>>>(
        static_cast<const half*>(down), static_cast<const half*>(shared_out), out, topk, hidden, values);
    return int(cudaGetLastError());
}

namespace glm5_cache {

constexpr int kAssignThreads = 32;
constexpr unsigned int kAssignMask = 0xffffffffu;
constexpr int kExperts = 288;
constexpr int kMaxExperts = 384;
constexpr int kRoutes = 64;
constexpr int kCopyThreads = 256;
constexpr int kCopyBlocks = 240;
constexpr uint32_t kMissing = 0xffffffffu;
constexpr int kProtectedWords = (kMaxExperts + 31) / 32;
constexpr int kGapLutEntries = 256;
constexpr uint32_t kGapHistoryMax = 4095;
constexpr uint32_t kGapHistoryInitQ4 = 480;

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
    uint64_t up_bytes;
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

    __shared__ uint64_t age[kMaxExperts];
    __shared__ uint32_t protect[kProtectedWords];
    if constexpr (!kGap) {
        for (int i = lane; i < a.slots; i += kAssignThreads) age[i] = a.age[i];
    }
    if (lane < kProtectedWords) protect[lane] = 0;
    __syncthreads();
    for (int i = lane; i < a.routes; i += kAssignThreads) {
        const uint32_t slot = a.expert_slot[a.ids[i]];
        if (slot != kMissing) atomicOr(protect + slot / 32, 1u << (slot % 32));
    }
    __syncthreads();
    const uint64_t now = a.counters[0] + 1;
    if constexpr (kGap) {
        for (int i = lane; i < a.slots; i += kAssignThreads) {
            if (!(protect[i / 32] & (1u << (i % 32)))) age[i] = gap_priority(history, a.slot_expert[i], now);
        }
        __syncwarp(kAssignMask);
    }
    uint32_t fills = 0;
    for (int i = 0; i < a.routes; ++i) {
        uint32_t expert = 0, slot = kMissing;
        if (lane == 0) {
            expert = a.ids[i];
            slot = a.expert_slot[expert];
        }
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
        a.counters[3] += uint64_t(fills) * (a.gate_bytes + a.up_bytes + a.down_bytes);
    }
}

__global__ __launch_bounds__(kAssignThreads) void assign(Args a) {
    assign_body<false>(a, nullptr);
}

__global__ __launch_bounds__(kAssignThreads) void assign_gap(Args a, GapHistory* history) {
    assign_body<true>(a, history);
}

bool valid_args(const Args& a) {
    return a.experts >= 1 && a.experts <= kMaxExperts && a.slots >= 1 && a.slots <= a.experts &&
           a.routes >= 1 && a.routes <= kRoutes && a.slots >= min(a.experts, kRoutes);
}

bool valid_gap(const Args& a, const uint64_t* history) {
    return history && valid_args(a);
}

__global__ void fill(Args a) {
    const uint32_t fills = a.work[0];
    for (uint32_t job = 0; job < fills; ++job) {
        const uint32_t expert = a.work[1 + 2 * job], slot = a.work[2 + 2 * job];
#pragma unroll
        for (int plane = 0; plane < 3; ++plane) {
            const uint64_t plane_bytes = plane == 0 ? a.gate_bytes : plane == 1 ? a.up_bytes : a.down_bytes;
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

}  // namespace glm5_cache

extern "C" int mistralrs_v100_glm5_moe_expert_cache_assign(const glm5_cache::Args* args, cudaStream_t stream) {
    const auto& a = *args;
    if (!glm5_cache::valid_args(a)) return int(cudaErrorInvalidValue);
    glm5_cache::assign<<<1, glm5_cache::kAssignThreads, 0, stream>>>(a);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_moe_expert_cache(const glm5_cache::Args* args, cudaStream_t stream) {
    const int status = mistralrs_v100_glm5_moe_expert_cache_assign(args, stream);
    if (status != 0) return status;
    glm5_cache::fill<<<glm5_cache::kCopyBlocks, glm5_cache::kCopyThreads, 0, stream>>>(*args);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_moe_expert_cache_assign_gap(
    const glm5_cache::Args* args, uint64_t* history, cudaStream_t stream) {
    if (!glm5_cache::valid_gap(*args, history)) return int(cudaErrorInvalidValue);
    glm5_cache::assign_gap<<<1, glm5_cache::kAssignThreads, 0, stream>>>(
        *args, reinterpret_cast<glm5_cache::GapHistory*>(history));
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_moe_expert_cache_gap(
    const glm5_cache::Args* args, uint64_t* history, cudaStream_t stream) {
    const int status = mistralrs_v100_glm5_moe_expert_cache_assign_gap(args, history, stream);
    if (status != 0) return status;
    glm5_cache::fill<<<glm5_cache::kCopyBlocks, glm5_cache::kCopyThreads, 0, stream>>>(*args);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_moe_cache_prepare(
    const glm5_cache::Args* args, uint64_t* history, cudaStream_t stream) {
    return history != nullptr ? mistralrs_v100_glm5_moe_expert_cache_gap(args, history, stream)
                              : mistralrs_v100_glm5_moe_expert_cache(args, stream);
}

extern "C" int mistralrs_v100_glm5_moe_decode_cached(
    const glm5_cache::Args* cache_args, const Glm5MoeArgs* moe_args, uint64_t* history, cudaStream_t stream) {
    const int status = mistralrs_v100_glm5_moe_cache_prepare(cache_args, history, stream);
    return status ? status : mistralrs_v100_glm5_moe_decode(moe_args, stream);
}

namespace glm5_scatter {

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

}  // namespace glm5_scatter

extern "C" int mistralrs_v100_glm5_moe_route_scatter(const glm5_scatter::Args* args, cudaStream_t stream) {
    const auto& a = *args;
    if (!a.input || !a.routes || !a.output || a.rows == 0 || a.rows > uint64_t(INT32_MAX) || a.hidden == 0) {
        return int(cudaErrorInvalidValue);
    }
    glm5_scatter::scatter<<<unsigned(a.rows), glm5_scatter::kThreads, 0, stream>>>(a);
    return int(cudaGetLastError());
}
