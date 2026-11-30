#undef __CUDA_FP8_TYPES_EXIST__
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

constexpr int MOE_OFFSET_SCAN_THREADS = 256;
constexpr int MOE_OFFSET_WARP_SIZE = 32;
constexpr int MOE_OFFSET_SCAN_WARPS =
    MOE_OFFSET_SCAN_THREADS / MOE_OFFSET_WARP_SIZE;
constexpr int MOE_MAX_SMEM_EXPERTS = 2048;
constexpr int MOE_MAX_COUNT_BLOCKS = 256;
constexpr unsigned MOE_FULL_WARP_MASK = 0xffffffffu;

namespace vllm {

inline __device__ uint16_t float_to_half(float f) {
  union {
    uint32_t u32;
    uint16_t u16[2];
  } tmp;
#ifndef USE_ROCM
  asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(tmp.u16[0]) : "f"(f));
#else
  asm volatile("v_cvt_f16_f32 %0, %1;\n" : "=v"(tmp.u32) : "v"(f));
#endif
  return tmp.u16[0];
}

inline __device__ float half_to_float(uint16_t h) {
  float f;
#ifndef USE_ROCM
  asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(f) : "h"(h));
#else
  asm volatile("v_cvt_f32_f16 %0, %1;" : "=v"(f) : "v"(h));
#endif
  return f;
}

inline __device__ void from_float(half &dst, float src) {
  dst = __float2half(src);
}

inline __device__ void from_float(__nv_bfloat16 &dst, float src) {
  dst = __float2bfloat16(src);
}

inline __device__ float to_float(half u) { return __half2float(u); }

inline __device__ float to_float(__nv_bfloat16 u) {
  return __bfloat162float(u);
}

} // namespace vllm

#define ASSERT_THROW(cond, msg)                                                \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "MoE error: %s\n", (msg));                          \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

static __device__ __forceinline__ int32_t
cta_inclusive_scan_step(int32_t val, int32_t &carry, int32_t *s_warp_sums) {
  const int tid = threadIdx.x;
  const int lane = tid & (MOE_OFFSET_WARP_SIZE - 1);
  const int warp_id = tid / MOE_OFFSET_WARP_SIZE;
#pragma unroll
  for (int offset = 1; offset < MOE_OFFSET_WARP_SIZE; offset <<= 1) {
    int32_t n = __shfl_up_sync(MOE_FULL_WARP_MASK, val, offset);
    if (lane >= offset) {
      val += n;
    }
  }
  if (lane == MOE_OFFSET_WARP_SIZE - 1) {
    s_warp_sums[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    int32_t w_val = (lane < MOE_OFFSET_SCAN_WARPS) ? s_warp_sums[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < MOE_OFFSET_SCAN_WARPS; offset <<= 1) {
      int32_t n = __shfl_up_sync(MOE_FULL_WARP_MASK, w_val, offset);
      if (lane >= offset) {
        w_val += n;
      }
    }
    if (lane < MOE_OFFSET_SCAN_WARPS) {
      s_warp_sums[lane] = w_val;
    }
  }
  __syncthreads();
  int32_t warp_prefix = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0;
  int32_t inclusive = carry + warp_prefix + val;
  int32_t chunk_total = s_warp_sums[MOE_OFFSET_SCAN_WARPS - 1];
  __syncthreads();
  carry += chunk_total;
  return inclusive;
}

static __global__ void calculate_expert_offsets_smem_kernel(
    const int32_t *__restrict__ expert_ids, int size_m,
    int32_t *__restrict__ expert_offsets, int num_experts) {
  extern __shared__ int32_t smem[];
  int32_t *s_warp_sums = smem;
  int32_t *s_counts = smem + MOE_OFFSET_SCAN_WARPS;
  const int tid = threadIdx.x;
  for (int e = tid; e < num_experts; e += MOE_OFFSET_SCAN_THREADS) {
    s_counts[e] = 0;
  }
  if (tid == 0) {
    expert_offsets[0] = 0;
  }
  __syncthreads();

  for (int i = tid; i < size_m; i += MOE_OFFSET_SCAN_THREADS) {
    int32_t expert_id = expert_ids[i];
    if (expert_id >= 0 && expert_id < num_experts) {
      atomicAdd(&s_counts[expert_id], 1);
    }
  }
  __syncthreads();

  int32_t carry = 0;
  for (int base = 0; base < num_experts; base += MOE_OFFSET_SCAN_THREADS) {
    int idx = base + tid;
    int32_t val = (idx < num_experts) ? s_counts[idx] : 0;
    int32_t inclusive = cta_inclusive_scan_step(val, carry, s_warp_sums);
    if (idx < num_experts) {
      expert_offsets[idx + 1] = inclusive;
    }
  }
}

static __global__ void
zero_expert_offsets_kernel(int32_t *__restrict__ expert_offsets, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    expert_offsets[i] = 0;
  }
}

static __global__ void count_tokens_per_expert_kernel(
    const int32_t *__restrict__ expert_ids, int32_t *__restrict__ expert_counts,
    int size_m, int num_experts) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size_m;
       i += blockDim.x * gridDim.x) {
    int32_t expert_id = expert_ids[i];
    if (expert_id >= 0 && expert_id < num_experts) {
      atomicAdd(&expert_counts[expert_id], 1);
    }
  }
}

static __global__ void
scan_expert_offsets_inplace_kernel(int32_t *__restrict__ expert_offsets,
                                   int num_experts) {
  __shared__ int32_t s_warp_sums[MOE_OFFSET_SCAN_WARPS];
  const int tid = threadIdx.x;
  if (tid == 0) {
    expert_offsets[0] = 0;
  }
  int32_t carry = 0;
  for (int base = 0; base < num_experts; base += MOE_OFFSET_SCAN_THREADS) {
    int idx = base + tid;
    int32_t val = (idx < num_experts) ? expert_offsets[idx + 1] : 0;
    int32_t inclusive = cta_inclusive_scan_step(val, carry, s_warp_sums);
    if (idx < num_experts) {
      expert_offsets[idx + 1] = inclusive;
    }
  }
}

static inline void calculate_expert_offsets(const int32_t *d_expert_ids,
                                            int size_m,
                                            int32_t *d_expert_offsets,
                                            int num_experts,
                                            cudaStream_t stream) {
  if (num_experts <= 0) {
    return;
  }
  if (num_experts <= MOE_MAX_SMEM_EXPERTS) {
    size_t smem_bytes =
        static_cast<size_t>(MOE_OFFSET_SCAN_WARPS + num_experts) *
        sizeof(int32_t);
    calculate_expert_offsets_smem_kernel<<<1, MOE_OFFSET_SCAN_THREADS,
                                           smem_bytes, stream>>>(
        d_expert_ids, size_m, d_expert_offsets, num_experts);
    return;
  }
  int total_offsets = num_experts + 1;
  int zero_blocks =
      (total_offsets + MOE_OFFSET_SCAN_THREADS - 1) / MOE_OFFSET_SCAN_THREADS;
  if (zero_blocks > MOE_MAX_COUNT_BLOCKS) {
    zero_blocks = MOE_MAX_COUNT_BLOCKS;
  }
  zero_expert_offsets_kernel<<<zero_blocks, MOE_OFFSET_SCAN_THREADS, 0,
                               stream>>>(d_expert_offsets, total_offsets);
  if (size_m > 0) {
    int count_blocks =
        (size_m + MOE_OFFSET_SCAN_THREADS - 1) / MOE_OFFSET_SCAN_THREADS;
    if (count_blocks > MOE_MAX_COUNT_BLOCKS) {
      count_blocks = MOE_MAX_COUNT_BLOCKS;
    }
    count_tokens_per_expert_kernel<<<count_blocks, MOE_OFFSET_SCAN_THREADS, 0,
                                     stream>>>(
        d_expert_ids, d_expert_offsets + 1, size_m, num_experts);
  }
  scan_expert_offsets_inplace_kernel<<<1, MOE_OFFSET_SCAN_THREADS, 0, stream>>>(
      d_expert_offsets, num_experts);
}
