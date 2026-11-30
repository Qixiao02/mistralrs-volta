#include "int8_kv.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include <cstring>

namespace mistralrs_int8_kv {
constexpr int WARP_SIZE = 32;
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * WARP_SIZE;
constexpr int DIMS_PER_LANE = HEAD_DIM / WARP_SIZE;
constexpr uint32_t HALF2_BIAS_BYTES = 0x64646464u;
constexpr uint32_t HALF2_1152 = 0x64806480u;
constexpr uint32_t HALF2_BYTE_SIGN = 0x80808080u;
constexpr uint32_t HALF2_BYTE_PERMUTATION = 0x4140u;
constexpr uint32_t HALF2_ROW_UNSAFE_BITS = 0x40004000u;
constexpr uint32_t HALF2_SCALE_WORD = 0xffffu;
constexpr int HALF2_SCALE_BITS = 16;
constexpr int HALF2_QUERY_HEADS = 6;
constexpr int HALF2_KV_HEADS = 1;
constexpr int HALF2_MIN_BATCH = 3;
constexpr int HALF2_MIN_PARTITIONS = 64;
constexpr int HALF2_DOUBLE_BATCH_MIN_PARTITIONS = 128;
constexpr int HALF2_SINGLE_BATCH_MIN_PARTITIONS = 192;
constexpr int SHARED_QUERY_HEADS = 2;
constexpr int GQA2_MIN_BATCH = 1;
constexpr int GQA2_MAX_BATCH = 4;
constexpr int GQA2_MIN_PARTITIONS = 128;
constexpr int GQA2_MAX_PARTITIONS = 512;
static_assert(HEAD_DIM == 256 && HALF2_QUERY_HEADS == 6 && HALF2_KV_HEADS == 1);
static_assert(GROUP_SIZE == WARP_SIZE * 2 && DIMS_PER_LANE % 2 == 0);
static_assert(GROUPS == 4 && ROW_BYTES % alignof(uint2) == 0 && SCALE_OFFSET % alignof(uint2) == 0);
// Two waves of the 80 SMs; below this a GQA-merged CTA loses more parallelism than it saves traffic.
constexpr int GQA_MIN_CTAS = 160;
constexpr const char *GQA_ENV = "MISTRALRS_W7_I8_GQA";
constexpr const char *PIPE_ENV = "MISTRALRS_W7_DECODE_PIPE";
constexpr const char *GQA2_ENV = "MISTRALRS_V100_I8_GQA2";

struct WriteParams {
  const __half *key;
  const __half *value;
  uint8_t *key_cache;
  uint8_t *value_cache;
  const int64_t *slots;
  int64_t key_stride;
  int64_t value_stride;
  int heads;
  int tokens;
};

struct DecodeParams {
  const __half *query;
  const uint8_t *key_cache;
  const uint8_t *value_cache;
  const int32_t *block_tables;
  const uint32_t *context_lens;
  float *partial_out;
  float *partial_max;
  float *partial_sum;
  __half *out;
  int batch;
  int query_heads;
  int kv_heads;
  int table_stride;
  int partitions;
  float scale;
};

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  }
  return value;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffff, value, offset);
  }
  return value;
}

__global__ void write_kernel(WriteParams p) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int64_t slot = p.slots[token];
  if (slot < 0) return;
  const int lane = threadIdx.x % WARP_SIZE;
  const int group = threadIdx.x / WARP_SIZE;
  const int dim0 = group * GROUP_SIZE + lane;
  const int dim1 = dim0 + WARP_SIZE;
  const __half *key = p.key + token * p.key_stride + head * HEAD_DIM;
  const __half *value = p.value + token * p.value_stride + head * HEAD_DIM;
  const float k0 = __half2float(key[dim0]);
  const float k1 = __half2float(key[dim1]);
  const float v0 = __half2float(value[dim0]);
  const float v1 = __half2float(value[dim1]);
  const __half ks = __float2half_rn(fmaxf(
      warp_max(fmaxf(fabsf(k0), fabsf(k1))) / QUANT_MAX, MIN_SCALE));
  const __half vs = __float2half_rn(fmaxf(
      warp_max(fmaxf(fabsf(v0), fabsf(v1))) / QUANT_MAX, MIN_SCALE));
  uint8_t *kc = const_cast<uint8_t *>(row(p.key_cache, slot / BLOCK_SIZE,
                                        head, slot % BLOCK_SIZE, p.heads));
  uint8_t *vc = const_cast<uint8_t *>(row(p.value_cache, slot / BLOCK_SIZE,
                                        head, slot % BLOCK_SIZE, p.heads));
  if (lane == 0) {
    reinterpret_cast<__half *>(kc + SCALE_OFFSET)[group] = ks;
    reinterpret_cast<__half *>(vc + SCALE_OFFSET)[group] = vs;
  }
  reinterpret_cast<int8_t *>(kc)[dim0] =
      (int8_t)max(-127, min(127, __float2int_rn(__fdiv_rn(k0, __half2float(ks)))));
  reinterpret_cast<int8_t *>(kc)[dim1] =
      (int8_t)max(-127, min(127, __float2int_rn(__fdiv_rn(k1, __half2float(ks)))));
  reinterpret_cast<int8_t *>(vc)[dim0] =
      (int8_t)max(-127, min(127, __float2int_rn(__fdiv_rn(v0, __half2float(vs)))));
  reinterpret_cast<int8_t *>(vc)[dim1] =
      (int8_t)max(-127, min(127, __float2int_rn(__fdiv_rn(v1, __half2float(vs)))));
}

__global__ void decode_partition_kernel(DecodeParams p) {
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int partition = blockIdx.z;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int kv_head = head / (p.query_heads / p.kv_heads);
  const int length = p.context_lens[batch];
  const int start = partition * PARTITION_SIZE;
  const int end = min(start + PARTITION_SIZE, length);
  const int64_t part_index =
      ((int64_t)batch * p.query_heads + head) * p.partitions + partition;
  const __half *query = p.query + ((int64_t)batch * p.query_heads + head) * HEAD_DIM;
  float q[DIMS_PER_LANE];
  float acc[DIMS_PER_LANE] = {};
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    q[i] = __half2float(query[lane + i * WARP_SIZE]);
  }
  float m = -CUDART_INF_F;
  float sum = 0.0f;
  for (int token = start + warp; token < end; token += WARPS) {
    const int page = p.block_tables[(int64_t)batch * p.table_stride + token / BLOCK_SIZE];
    const uint8_t *k = row(p.key_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      dot = fmaf(q[i], __half2float(load(k, lane + i * WARP_SIZE)), dot);
    }
    dot = warp_sum(dot) * p.scale;
    const float next_m = fmaxf(m, dot);
    const float prior = expf(m - next_m);
    const float weight = expf(dot - next_m);
    const uint8_t *v = row(p.value_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      acc[i] = fmaf(weight, __half2float(load(v, lane + i * WARP_SIZE)), acc[i] * prior);
    }
    sum = sum * prior + weight;
    m = next_m;
  }
  __shared__ float warp_maxes[WARPS];
  __shared__ float warp_sums[WARPS];
  __shared__ float warp_out[WARPS][HEAD_DIM];
  __shared__ float max_all;
  __shared__ float sum_all;
  if (lane == 0) {
    warp_maxes[warp] = m;
    warp_sums[warp] = sum;
  }
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    warp_out[warp][lane + i * WARP_SIZE] = acc[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float final_m = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) final_m = fmaxf(final_m, warp_maxes[w]);
    float final_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        final_sum += warp_sums[w] * expf(warp_maxes[w] - final_m);
      }
    }
    max_all = final_m;
    sum_all = final_sum;
    p.partial_max[part_index] = final_m;
    p.partial_sum[part_index] = final_sum;
  }
  __syncthreads();
  for (int dim = threadIdx.x; dim < HEAD_DIM; dim += THREADS) {
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        value += warp_out[w][dim] * expf(warp_maxes[w] - max_all);
      }
    }
    p.partial_out[part_index * HEAD_DIM + dim] =
        sum_all > 0.0f ? value / sum_all : 0.0f;
  }
}

// Staged V row for the software-pipelined decode path: the V loads are issued together with the K
// loads so both rows are in flight, instead of serialising K-load, dot, softmax, then V-load.
// Arithmetic order is unchanged (same per-token values, same fma sequence).
struct StagedRow {
  uint32_t raw[DIMS_PER_LANE];
  __half scale[GROUPS];
};

__device__ __forceinline__ void stage_row(const uint8_t *packed, int lane, StagedRow &out) {
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    out.raw[i] = (uint32_t)(uint8_t)__ldg(
        reinterpret_cast<const int8_t *>(packed) + lane + i * WARP_SIZE);
  }
  const __half *scales = reinterpret_cast<const __half *>(packed + SCALE_OFFSET);
#pragma unroll
  for (int group = 0; group < GROUPS; ++group) {
    out.scale[group] = __ldg(scales + group);
  }
}

__device__ __forceinline__ __half staged_half(const StagedRow &row, int i, int lane) {
  const int dim = lane + i * WARP_SIZE;
  const float decoded = (float)(int8_t)row.raw[i] *
                        __half2float(row.scale[dim / GROUP_SIZE]);
  return __float2half_rn(fminf(F16_MAX, fmaxf(-F16_MAX, decoded)));
}

__device__ __forceinline__ uint32_t dequant_pair_unclamped(uint32_t packed, uint32_t scale_bits) {
  const uint32_t unsigned_codes = packed ^ HALF2_BYTE_SIGN;
  const uint32_t scales = scale_bits | (scale_bits << 16);
  uint32_t biased, integer, product;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(biased) : "r"(unsigned_codes), "r"(HALF2_BIAS_BYTES), "n"(HALF2_BYTE_PERMUTATION));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(integer) : "r"(biased), "r"(HALF2_1152));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(product) : "r"(integer), "r"(scales));
  return product;
}

__device__ __forceinline__ bool half2_row_safe(uint2 bits) {
  // Paired multiplication needs no clamp when all four scale magnitudes are at most 0x5fff.
  return (((bits.x & (bits.x << 1)) | (bits.y & (bits.y << 1))) & HALF2_ROW_UNSAFE_BITS) == 0;
}

__device__ __forceinline__ uint2 staged_scale_bits(const StagedRow &row) {
  return make_uint2(uint32_t(__half_as_ushort(row.scale[0]))
                        | (uint32_t(__half_as_ushort(row.scale[1])) << HALF2_SCALE_BITS),
                    uint32_t(__half_as_ushort(row.scale[2]))
                        | (uint32_t(__half_as_ushort(row.scale[3])) << HALF2_SCALE_BITS));
}

__device__ __forceinline__ uint32_t load_half2_unclamped(const uint8_t *row, int i, int lane, uint2 scales) {
  const int dim = lane + i * WARP_SIZE;
  const uint32_t lo = uint32_t(uint8_t(__ldg(reinterpret_cast<const int8_t *>(row) + dim)));
  const uint32_t hi = uint32_t(uint8_t(__ldg(reinterpret_cast<const int8_t *>(row) + dim + WARP_SIZE)));
  const int group = dim / GROUP_SIZE;
  const uint32_t word = group < 2 ? scales.x : scales.y;
  const uint32_t scale_bits = (word >> ((group % 2) * HALF2_SCALE_BITS)) & HALF2_SCALE_WORD;
  return dequant_pair_unclamped(lo | (hi << 8), scale_bits);
}

__device__ __forceinline__ uint32_t staged_half2_unclamped(const StagedRow &row, int i, int lane) {
  const uint32_t packed = row.raw[i] | (row.raw[i + 1] << 8);
  return dequant_pair_unclamped(packed, __half_as_ushort(row.scale[(lane + i * WARP_SIZE) / GROUP_SIZE]));
}

__global__ void decode_partition_kernel_pipe(DecodeParams p) {
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int partition = blockIdx.z;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int kv_head = head / (p.query_heads / p.kv_heads);
  const int length = p.context_lens[batch];
  const int start = partition * PARTITION_SIZE;
  const int end = min(start + PARTITION_SIZE, length);
  const int64_t part_index =
      ((int64_t)batch * p.query_heads + head) * p.partitions + partition;
  const __half *query = p.query + ((int64_t)batch * p.query_heads + head) * HEAD_DIM;
  float q[DIMS_PER_LANE];
  float acc[DIMS_PER_LANE] = {};
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    q[i] = __half2float(query[lane + i * WARP_SIZE]);
  }
  float m = -CUDART_INF_F;
  float sum = 0.0f;
  for (int token = start + warp; token < end; token += WARPS) {
    const int page = p.block_tables[(int64_t)batch * p.table_stride + token / BLOCK_SIZE];
    const uint8_t *k = row(p.key_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    const uint8_t *v = row(p.value_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    StagedRow vrow;
    stage_row(v, lane, vrow);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      dot = fmaf(q[i], __half2float(load(k, lane + i * WARP_SIZE)), dot);
    }
    dot = warp_sum(dot) * p.scale;
    const float next_m = fmaxf(m, dot);
    const float prior = expf(m - next_m);
    const float weight = expf(dot - next_m);
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      acc[i] = fmaf(weight, __half2float(staged_half(vrow, i, lane)), acc[i] * prior);
    }
    sum = sum * prior + weight;
    m = next_m;
  }
  __shared__ float warp_maxes[WARPS];
  __shared__ float warp_sums[WARPS];
  __shared__ float warp_out[WARPS][HEAD_DIM];
  __shared__ float max_all;
  __shared__ float sum_all;
  if (lane == 0) {
    warp_maxes[warp] = m;
    warp_sums[warp] = sum;
  }
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    warp_out[warp][lane + i * WARP_SIZE] = acc[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float final_m = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) final_m = fmaxf(final_m, warp_maxes[w]);
    float final_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        final_sum += warp_sums[w] * expf(warp_maxes[w] - final_m);
      }
    }
    max_all = final_m;
    sum_all = final_sum;
    p.partial_max[part_index] = final_m;
    p.partial_sum[part_index] = final_sum;
  }
  __syncthreads();
  for (int dim = threadIdx.x; dim < HEAD_DIM; dim += THREADS) {
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        value += warp_out[w][dim] * expf(warp_maxes[w] - max_all);
      }
    }
    p.partial_out[part_index * HEAD_DIM + dim] =
        sum_all > 0.0f ? value / sum_all : 0.0f;
  }
}

__global__ void decode_partition_kernel_pipe_half2(DecodeParams p) {
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int partition = blockIdx.z;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int kv_head = head / (p.query_heads / p.kv_heads);
  const int length = p.context_lens[batch];
  const int start = partition * PARTITION_SIZE;
  const int end = min(start + PARTITION_SIZE, length);
  const int64_t part_index =
      ((int64_t)batch * p.query_heads + head) * p.partitions + partition;
  const __half *query = p.query + ((int64_t)batch * p.query_heads + head) * HEAD_DIM;
  float q[DIMS_PER_LANE];
  float acc[DIMS_PER_LANE] = {};
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    q[i] = __half2float(query[lane + i * WARP_SIZE]);
  }
  float m = -CUDART_INF_F;
  float sum = 0.0f;
  for (int token = start + warp; token < end; token += WARPS) {
    const int page = p.block_tables[(int64_t)batch * p.table_stride + token / BLOCK_SIZE];
    const uint8_t *k = row(p.key_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    const uint8_t *v = row(p.value_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    const uint2 kscales = __ldg(reinterpret_cast<const uint2 *>(k + SCALE_OFFSET));
    StagedRow vrow;
    stage_row(v, lane, vrow);
    float dot = 0.0f;
    if (half2_row_safe(kscales)) {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; i += 2) {
        const uint32_t pair = load_half2_unclamped(k, i, lane, kscales);
        dot = fmaf(q[i], __half2float(__ushort_as_half(uint16_t(pair))), dot);
        dot = fmaf(q[i + 1], __half2float(__ushort_as_half(uint16_t(pair >> 16))), dot);
      }
    } else {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; ++i) {
        dot = fmaf(q[i], __half2float(load(k, lane + i * WARP_SIZE)), dot);
      }
    }
    dot = warp_sum(dot) * p.scale;
    const float next_m = fmaxf(m, dot);
    const float prior = expf(m - next_m);
    const float weight = expf(dot - next_m);
    if (half2_row_safe(staged_scale_bits(vrow))) {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; i += 2) {
        const uint32_t pair = staged_half2_unclamped(vrow, i, lane);
        acc[i] = fmaf(weight, __half2float(__ushort_as_half(uint16_t(pair))), acc[i] * prior);
        acc[i + 1] = fmaf(weight, __half2float(__ushort_as_half(uint16_t(pair >> 16))), acc[i + 1] * prior);
      }
    } else {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; ++i) {
        acc[i] = fmaf(weight, __half2float(staged_half(vrow, i, lane)), acc[i] * prior);
      }
    }
    sum = sum * prior + weight;
    m = next_m;
  }
  __shared__ float warp_maxes[WARPS];
  __shared__ float warp_sums[WARPS];
  __shared__ float warp_out[WARPS][HEAD_DIM];
  __shared__ float max_all;
  __shared__ float sum_all;
  if (lane == 0) {
    warp_maxes[warp] = m;
    warp_sums[warp] = sum;
  }
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    warp_out[warp][lane + i * WARP_SIZE] = acc[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float final_m = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) final_m = fmaxf(final_m, warp_maxes[w]);
    float final_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        final_sum += warp_sums[w] * expf(warp_maxes[w] - final_m);
      }
    }
    max_all = final_m;
    sum_all = final_sum;
    p.partial_max[part_index] = final_m;
    p.partial_sum[part_index] = final_sum;
  }
  __syncthreads();
  for (int dim = threadIdx.x; dim < HEAD_DIM; dim += THREADS) {
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[w] > 0.0f) {
        value += warp_out[w][dim] * expf(warp_maxes[w] - max_all);
      }
    }
    p.partial_out[part_index * HEAD_DIM + dim] =
        sum_all > 0.0f ? value / sum_all : 0.0f;
  }
}

__global__ void decode_partition_kernel_pipe_gqa2(DecodeParams p) {
  const int head = blockIdx.x * SHARED_QUERY_HEADS;
  const int batch = blockIdx.y;
  const int partition = blockIdx.z;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int kv_head = head / (p.query_heads / p.kv_heads);
  const int length = p.context_lens[batch];
  const int start = partition * PARTITION_SIZE;
  const int end = min(start + PARTITION_SIZE, length);
  const __half *query = p.query + ((int64_t)batch * p.query_heads + head) * HEAD_DIM;
  float q[SHARED_QUERY_HEADS][DIMS_PER_LANE];
  float acc[SHARED_QUERY_HEADS][DIMS_PER_LANE] = {};
#pragma unroll
  for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      q[h][i] = __half2float(query[h * HEAD_DIM + lane + i * WARP_SIZE]);
    }
  }
  float m[SHARED_QUERY_HEADS] = {-CUDART_INF_F, -CUDART_INF_F};
  float sum[SHARED_QUERY_HEADS] = {};
  for (int token = start + warp; token < end; token += WARPS) {
    const int page = p.block_tables[(int64_t)batch * p.table_stride + token / BLOCK_SIZE];
    const uint8_t *k = row(p.key_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    const uint8_t *v = row(p.value_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    const uint2 kscales = __ldg(reinterpret_cast<const uint2 *>(k + SCALE_OFFSET));
    StagedRow vrow;
    stage_row(v, lane, vrow);
    float dot[SHARED_QUERY_HEADS] = {};
    if (half2_row_safe(kscales)) {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; i += 2) {
        const uint32_t pair = load_half2_unclamped(k, i, lane, kscales);
        const float lo = __half2float(__ushort_as_half(uint16_t(pair)));
        const float hi = __half2float(__ushort_as_half(uint16_t(pair >> 16)));
        dot[0] = fmaf(q[0][i], lo, dot[0]);
        dot[1] = fmaf(q[1][i], lo, dot[1]);
        dot[0] = fmaf(q[0][i + 1], hi, dot[0]);
        dot[1] = fmaf(q[1][i + 1], hi, dot[1]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; ++i) {
        const float value = __half2float(load(k, lane + i * WARP_SIZE));
        dot[0] = fmaf(q[0][i], value, dot[0]);
        dot[1] = fmaf(q[1][i], value, dot[1]);
      }
    }
    float next_m[SHARED_QUERY_HEADS];
    float prior[SHARED_QUERY_HEADS];
    float weight[SHARED_QUERY_HEADS];
#pragma unroll
    for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
      dot[h] = warp_sum(dot[h]) * p.scale;
      next_m[h] = fmaxf(m[h], dot[h]);
      prior[h] = expf(m[h] - next_m[h]);
      weight[h] = expf(dot[h] - next_m[h]);
    }
    if (half2_row_safe(staged_scale_bits(vrow))) {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; i += 2) {
        const uint32_t pair = staged_half2_unclamped(vrow, i, lane);
        const float lo = __half2float(__ushort_as_half(uint16_t(pair)));
        const float hi = __half2float(__ushort_as_half(uint16_t(pair >> 16)));
        acc[0][i] = fmaf(weight[0], lo, acc[0][i] * prior[0]);
        acc[1][i] = fmaf(weight[1], lo, acc[1][i] * prior[1]);
        acc[0][i + 1] = fmaf(weight[0], hi, acc[0][i + 1] * prior[0]);
        acc[1][i + 1] = fmaf(weight[1], hi, acc[1][i + 1] * prior[1]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < DIMS_PER_LANE; ++i) {
        const float value = __half2float(staged_half(vrow, i, lane));
        acc[0][i] = fmaf(weight[0], value, acc[0][i] * prior[0]);
        acc[1][i] = fmaf(weight[1], value, acc[1][i] * prior[1]);
      }
    }
#pragma unroll
    for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
      sum[h] = sum[h] * prior[h] + weight[h];
      m[h] = next_m[h];
    }
  }
  __shared__ float warp_maxes[SHARED_QUERY_HEADS][WARPS];
  __shared__ float warp_sums[SHARED_QUERY_HEADS][WARPS];
  __shared__ float warp_out[SHARED_QUERY_HEADS][WARPS][HEAD_DIM];
  __shared__ float max_all[SHARED_QUERY_HEADS];
  __shared__ float sum_all[SHARED_QUERY_HEADS];
#pragma unroll
  for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
    if (lane == 0) {
      warp_maxes[h][warp] = m[h];
      warp_sums[h][warp] = sum[h];
    }
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      warp_out[h][warp][lane + i * WARP_SIZE] = acc[h][i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
      float final_m = -CUDART_INF_F;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) final_m = fmaxf(final_m, warp_maxes[h][w]);
      float final_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (warp_sums[h][w] > 0.0f) {
          final_sum += warp_sums[h][w] * expf(warp_maxes[h][w] - final_m);
        }
      }
      max_all[h] = final_m;
      sum_all[h] = final_sum;
      const int64_t part_index =
          ((int64_t)batch * p.query_heads + head + h) * p.partitions + partition;
      p.partial_max[part_index] = final_m;
      p.partial_sum[part_index] = final_sum;
    }
  }
  __syncthreads();
  for (int dim = threadIdx.x; dim < HEAD_DIM; dim += THREADS) {
#pragma unroll
    for (int h = 0; h < SHARED_QUERY_HEADS; ++h) {
      float value = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (warp_sums[h][w] > 0.0f) {
          value += warp_out[h][w][dim] * expf(warp_maxes[h][w] - max_all[h]);
        }
      }
      const int64_t part_index =
          ((int64_t)batch * p.query_heads + head + h) * p.partitions + partition;
      p.partial_out[part_index * HEAD_DIM + dim] =
          sum_all[h] > 0.0f ? value / sum_all[h] : 0.0f;
    }
  }
}

// G q heads share one CTA, so the six GQA q heads of the single per-rank KV head read the same
// KV rows inside one SM instead of six. Every head keeps the current token interleave (token =
// start + warp_in_head, stride WARPS) and the same four-warp reduction order, so each head's
// partial output is bitwise unchanged and independent of batch size.
template <int G>
__global__ void decode_partition_kernel_gqa(DecodeParams p) {
  const int head_base = blockIdx.x * G;
  const int batch = blockIdx.y;
  const int partition = blockIdx.z;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int head_slot = warp / WARPS;
  const int warp_in_head = warp % WARPS;
  const int head = head_base + head_slot;
  const int kv_head = head / (p.query_heads / p.kv_heads);
  const int length = p.context_lens[batch];
  const int start = partition * PARTITION_SIZE;
  const int end = min(start + PARTITION_SIZE, length);
  const int64_t part_index =
      ((int64_t)batch * p.query_heads + head) * p.partitions + partition;
  const __half *query = p.query + ((int64_t)batch * p.query_heads + head) * HEAD_DIM;
  float q[DIMS_PER_LANE];
  float acc[DIMS_PER_LANE] = {};
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    q[i] = __half2float(query[lane + i * WARP_SIZE]);
  }
  float m = -CUDART_INF_F;
  float sum = 0.0f;
  for (int token = start + warp_in_head; token < end; token += WARPS) {
    const int page = p.block_tables[(int64_t)batch * p.table_stride + token / BLOCK_SIZE];
    const uint8_t *k = row(p.key_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      dot = fmaf(q[i], __half2float(load(k, lane + i * WARP_SIZE)), dot);
    }
    dot = warp_sum(dot) * p.scale;
    const float next_m = fmaxf(m, dot);
    const float prior = expf(m - next_m);
    const float weight = expf(dot - next_m);
    const uint8_t *v = row(p.value_cache, page, kv_head, token % BLOCK_SIZE, p.kv_heads);
#pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      acc[i] = fmaf(weight, __half2float(load(v, lane + i * WARP_SIZE)), acc[i] * prior);
    }
    sum = sum * prior + weight;
    m = next_m;
  }
  __shared__ float warp_maxes[G][WARPS];
  __shared__ float warp_sums[G][WARPS];
  __shared__ float warp_out[G][WARPS][HEAD_DIM];
  __shared__ float max_all[G];
  __shared__ float sum_all[G];
  if (lane == 0) {
    warp_maxes[head_slot][warp_in_head] = m;
    warp_sums[head_slot][warp_in_head] = sum;
  }
#pragma unroll
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    warp_out[head_slot][warp_in_head][lane + i * WARP_SIZE] = acc[i];
  }
  __syncthreads();
  const int leader = head_slot * WARPS * WARP_SIZE;
  if (threadIdx.x == leader) {
    float final_m = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) final_m = fmaxf(final_m, warp_maxes[head_slot][w]);
    float final_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[head_slot][w] > 0.0f) {
        final_sum += warp_sums[head_slot][w] * expf(warp_maxes[head_slot][w] - final_m);
      }
    }
    max_all[head_slot] = final_m;
    sum_all[head_slot] = final_sum;
    p.partial_max[part_index] = final_m;
    p.partial_sum[part_index] = final_sum;
  }
  __syncthreads();
  const int local = warp_in_head * WARP_SIZE + lane;
  for (int dim = local; dim < HEAD_DIM; dim += WARPS * WARP_SIZE) {
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (warp_sums[head_slot][w] > 0.0f) {
        value += warp_out[head_slot][w][dim] *
                 expf(warp_maxes[head_slot][w] - max_all[head_slot]);
      }
    }
    p.partial_out[part_index * HEAD_DIM + dim] =
        sum_all[head_slot] > 0.0f ? value / sum_all[head_slot] : 0.0f;
  }
}

__global__ void decode_reduce_kernel(DecodeParams p) {
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int dim = threadIdx.x;
  const int count = (p.context_lens[batch] + PARTITION_SIZE - 1) / PARTITION_SIZE;
  const int64_t base = ((int64_t)batch * p.query_heads + head) * p.partitions;
  float m = -CUDART_INF_F;
  for (int part = 0; part < count; ++part) m = fmaxf(m, p.partial_max[base + part]);
  float sum = 0.0f;
  float value = 0.0f;
  for (int part = 0; part < count; ++part) {
    const float weight = p.partial_sum[base + part] * expf(p.partial_max[base + part] - m);
    sum += weight;
    value += weight * p.partial_out[(base + part) * HEAD_DIM + dim];
  }
  p.out[((int64_t)batch * p.query_heads + head) * HEAD_DIM + dim] =
      __float2half_rn(sum > 0.0f ? value / sum : 0.0f);
}
}

extern "C" int32_t mistralrs_v100_int8_kv_write(
    const mistralrs_int8_kv::WriteParams *params, cudaStream_t stream) {
  const auto &p = *params;
  if (p.tokens == 0) return 0;
  mistralrs_int8_kv::write_kernel<<<dim3(p.tokens, p.heads),
                                  mistralrs_int8_kv::THREADS, 0, stream>>>(p);
  return (int32_t)cudaGetLastError();
}

static int w7_i8_gqa_mode() {
  const char *value = std::getenv(mistralrs_int8_kv::GQA_ENV);
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return 0;
  if (std::strcmp(value, "auto") == 0) return -1;
  return std::atoi(value);
}

static int w7_i8_gqa_groups(const mistralrs_int8_kv::DecodeParams &p) {
  const int mode = w7_i8_gqa_mode();
  if (mode == 0) return 1;
  if (mode > 1) {
    return (mode <= p.query_heads && p.query_heads % mode == 0) ? mode : 1;
  }
  const int candidates[] = {6, 3, 2};
  for (int index = 0; index < 3; ++index) {
    const int groups = candidates[index];
    if (p.query_heads % groups == 0 &&
        (int64_t)(p.query_heads / groups) * p.batch * p.partitions >=
            mistralrs_int8_kv::GQA_MIN_CTAS) {
      return groups;
    }
  }
  return 1;
}

static bool w7_i8_pipe_enabled() {
  const char *value = std::getenv(mistralrs_int8_kv::PIPE_ENV);
  return value != nullptr && (std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0);
}

static bool v100_i8_gqa2_enabled() {
  const char *value = std::getenv(mistralrs_int8_kv::GQA2_ENV);
  return value != nullptr && (std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0);
}

extern "C" int32_t mistralrs_v100_int8_kv_decode(
    const mistralrs_int8_kv::DecodeParams *params, cudaStream_t stream) {
  const auto &p = *params;
  if (w7_i8_pipe_enabled()) {
    const bool aligned = reinterpret_cast<uintptr_t>(p.key_cache) % alignof(uint2) == 0;
    if (v100_i8_gqa2_enabled() && aligned &&
        reinterpret_cast<uintptr_t>(p.value_cache) % alignof(uint2) == 0 &&
        p.query_heads == mistralrs_int8_kv::HALF2_QUERY_HEADS &&
        p.kv_heads == mistralrs_int8_kv::HALF2_KV_HEADS &&
        p.batch >= mistralrs_int8_kv::GQA2_MIN_BATCH && p.batch <= mistralrs_int8_kv::GQA2_MAX_BATCH &&
        p.partitions >= mistralrs_int8_kv::GQA2_MIN_PARTITIONS &&
        p.partitions <= mistralrs_int8_kv::GQA2_MAX_PARTITIONS) {
      mistralrs_int8_kv::decode_partition_kernel_pipe_gqa2<<<
          dim3(p.query_heads / mistralrs_int8_kv::SHARED_QUERY_HEADS, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS, 0, stream>>>(p);
    } else if (aligned && p.query_heads == mistralrs_int8_kv::HALF2_QUERY_HEADS &&
        p.kv_heads == mistralrs_int8_kv::HALF2_KV_HEADS &&
        p.partitions >= mistralrs_int8_kv::HALF2_MIN_PARTITIONS &&
        (p.batch >= mistralrs_int8_kv::HALF2_MIN_BATCH ||
         (p.batch == 2 && p.partitions >= mistralrs_int8_kv::HALF2_DOUBLE_BATCH_MIN_PARTITIONS) ||
         (p.batch == 1 && p.partitions >= mistralrs_int8_kv::HALF2_SINGLE_BATCH_MIN_PARTITIONS))) {
      mistralrs_int8_kv::decode_partition_kernel_pipe_half2<<<
          dim3(p.query_heads, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS, 0, stream>>>(p);
    } else {
      mistralrs_int8_kv::decode_partition_kernel_pipe<<<
          dim3(p.query_heads, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS, 0, stream>>>(p);
    }
  } else {
    switch (w7_i8_gqa_groups(p)) {
    case 6:
      mistralrs_int8_kv::decode_partition_kernel_gqa<6><<<
          dim3(p.query_heads / 6, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS * 6, 0, stream>>>(p);
      break;
    case 3:
      mistralrs_int8_kv::decode_partition_kernel_gqa<3><<<
          dim3(p.query_heads / 3, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS * 3, 0, stream>>>(p);
      break;
    case 2:
      mistralrs_int8_kv::decode_partition_kernel_gqa<2><<<
          dim3(p.query_heads / 2, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS * 2, 0, stream>>>(p);
      break;
    default:
      mistralrs_int8_kv::decode_partition_kernel<<<
          dim3(p.query_heads, p.batch, p.partitions),
          mistralrs_int8_kv::THREADS, 0, stream>>>(p);
      break;
    }
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return (int32_t)status;
  mistralrs_int8_kv::decode_reduce_kernel<<<
      dim3(p.query_heads, p.batch), mistralrs_int8_kv::HEAD_DIM, 0, stream>>>(p);
  return (int32_t)cudaGetLastError();
}
