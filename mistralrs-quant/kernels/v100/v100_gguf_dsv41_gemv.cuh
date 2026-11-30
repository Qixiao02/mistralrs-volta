// Fixed-shape row GEMV of up to 8 tokens over F16 or BF16 weights [n, k] (the DeepSeek-V4.1 router, compressors and indexer
// projections): one CTA per output row, `warps` warps stride the row in 16-byte vectors, every product is f16 x f16 (a BF16 weight
// is exact in f32) accumulated with fmaf in f32, per thread in order, then across the 32 lanes by a fixed xor tree and across
// the warps in warp order. The order depends on the plan (k and n) alone, so M = 1..8 agree bit for bit.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace dsv41_gemv {
constexpr int kWarp = 32;
constexpr int kMaxTokens = 8;
constexpr int kMaxWarps = 16;
constexpr int kVector = 8;  // elements per 16-byte vector

struct Args {
    const uint16_t* weight;
    const half* input;
    void* output;
    int n, k, tokens, bf16, f32_output;
};

// An f16 or BF16 element as f32.
template <bool Bf16>
__device__ __forceinline__ float widen(uint32_t bits) {
    if (Bf16) return __uint_as_float(bits << 16);
    return __half2float(__ushort_as_half(uint16_t(bits)));
}

__device__ __forceinline__ float widen_half(const half2& v, int i) { return i ? __high2float(v) : __low2float(v); }

template <bool Bf16, int Tokens>
__global__ void __launch_bounds__(kMaxWarps * kWarp) gemv_kernel(Args a) {
    __shared__ float partial[kMaxWarps][kMaxTokens];
    const int row = blockIdx.x;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int warps = blockDim.x / kWarp;
    const uint16_t* w = a.weight + uint64_t(row) * a.k;
    float acc[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t] = 0.0f;
    const int stride = warps * kWarp * kVector;
    for (int k0 = (warp * kWarp + lane) * kVector; k0 < a.k; k0 += stride) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + k0));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[kVector];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i] = widen<Bf16>(words[i] & 0xffffu);
            wf[2 * i + 1] = widen<Bf16>(words[i] >> 16);
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(a.input + uint64_t(t) * a.k + k0));
            const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const half2 h = *reinterpret_cast<const half2*>(&xs[i]);
                acc[t] = fmaf(wf[2 * i], widen_half(h, 0), acc[t]);
                acc[t] = fmaf(wf[2 * i + 1], widen_half(h, 1), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], offset);
        if (lane == 0) partial[warp][t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x >= Tokens) return;
    float sum = partial[0][threadIdx.x];
    for (int i = 1; i < warps; ++i) sum += partial[i][threadIdx.x];
    const uint64_t index = uint64_t(threadIdx.x) * a.n + row;
    if (a.f32_output) static_cast<float*>(a.output)[index] = sum;
    else static_cast<half*>(a.output)[index] = __float2half_rn(sum);
}

template <bool Bf16>
inline cudaError_t launch_weights(const Args& a, int warps, cudaStream_t stream) {
    switch (a.tokens) {
#define DSV41_GEMV_CASE(T) \
    case T: gemv_kernel<Bf16, T><<<a.n, warps * kWarp, 0, stream>>>(a); break;
    DSV41_GEMV_CASE(1)
    DSV41_GEMV_CASE(2)
    DSV41_GEMV_CASE(3)
    DSV41_GEMV_CASE(4)
    DSV41_GEMV_CASE(5)
    DSV41_GEMV_CASE(6)
    DSV41_GEMV_CASE(7)
    DSV41_GEMV_CASE(8)
#undef DSV41_GEMV_CASE
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

inline cudaError_t launch(const Args& a, int warps, cudaStream_t stream) {
    return a.bf16 ? launch_weights<true>(a, warps, stream) : launch_weights<false>(a, warps, stream);
}
}  // namespace dsv41_gemv
