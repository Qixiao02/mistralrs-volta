#include <cfloat>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct ColdQsaAttnParams {
  const void *q;
  const uint8_t *lru_kv;
  const int32_t *remapped_slots;
  const int32_t *n_selected;
  const uint8_t *tail_kv;
  const int32_t *tail_lens;
  void *out;
  float *part_acc;
  float *part_ml;
  int32_t n_tokens;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t topk;
  int32_t cache_slots;
  int32_t splits;
  int32_t group;
  int32_t slices;
  float scale;
};

namespace {

constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WARP = 32;
constexpr int HEAD_DIM = 256;
constexpr int GROUP_SIZE = 64;
constexpr int GROUPS = HEAD_DIM / GROUP_SIZE;
constexpr int SCALE_OFFSET = HEAD_DIM;
constexpr int ROW_BYTES = HEAD_DIM + GROUPS * static_cast<int>(sizeof(__half));
constexpr int POOL_TOKENS = 4;
constexpr int POOL_HALF_BYTES = POOL_TOKENS * ROW_BYTES;
constexpr int POOL_KV_BYTES = 2 * POOL_HALF_BYTES;
constexpr int POOL_KV_U4 = POOL_KV_BYTES / static_cast<int>(sizeof(uint4));
constexpr float QUANT_MAX = 127.0f;
constexpr float MIN_SCALE = 5.9604645e-8f;

constexpr int PACK_THREADS = GROUPS * WARP;
constexpr int SCATTER_THREADS = 128;
constexpr int ATTN_WARPS = 4;
constexpr int ATTN_THREADS = ATTN_WARPS * WARP;
constexpr int LANE_DIMS = HEAD_DIM / WARP;
constexpr int HPW_3 = 3;
constexpr int HPW_4 = 4;
constexpr int MAX_HPW = 6;
constexpr int TARGET_CTAS = 160;
constexpr int MAX_SPLITS = 64;
constexpr int REDUCE_THREADS = HEAD_DIM;

// Use exact 4-head slices for group=4/8/16 (eliminates wasted lanes on GQA=4 TP4 and GQA=8 TP1/TP2).
constexpr int32_t choose_hpw(int32_t group) {
  if (group <= HPW_3) {
    return HPW_3;
  }
  if (group == HPW_4 || (group % HPW_4 == 0 && group % MAX_HPW != 0)) {
    return HPW_4;
  }
  return MAX_HPW;
}

static_assert(ROW_BYTES == 264, "I8G64 row is 256 int8 plus 4 fp16 scales");
static_assert(POOL_HALF_BYTES == 1056 && POOL_KV_BYTES == 2112, "4-token K+V pool size");
static_assert(POOL_KV_BYTES % static_cast<int>(sizeof(uint4)) == 0, "16B-aligned K+V pool");
static_assert(ROW_BYTES % static_cast<int>(sizeof(uint2)) == 0, "8B-aligned I8G64 row");
static_assert(sizeof(ColdQsaAttnParams) <= 256, "keep SM70 kernel params well below 4 KiB");

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, offset);
  }
  return v;
}

__device__ __forceinline__ void load_i8g64_vec8(const uint8_t *__restrict__ row, int lane,
                                                float out8[LANE_DIMS]) {
  const int g = lane >> 3;
  const unsigned short s_bits =
      *reinterpret_cast<const unsigned short *>(row + SCALE_OFFSET + g * 2);
  const float sc = __half2float(__ushort_as_half(s_bits));
  const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(row + lane * LANE_DIMS));
  const uint32_t w0 = raw.x;
  const uint32_t w1 = raw.y;
  out8[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xffu)) * sc;
  out8[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xffu)) * sc;
  out8[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xffu)) * sc;
  out8[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xffu)) * sc;
  out8[4] = static_cast<float>(static_cast<int8_t>(w1 & 0xffu)) * sc;
  out8[5] = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xffu)) * sc;
  out8[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xffu)) * sc;
  out8[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xffu)) * sc;
}

// Quantizes f16 K and V [n_tokens, n_kv_heads, 256] into packed I8G64 [n_tokens, n_kv_heads, 2, 264].
__global__ void __launch_bounds__(PACK_THREADS)
    qsa_cold_quantize_pack_i8g64_kernel(const __half *__restrict__ k, const __half *__restrict__ v,
                                        uint8_t *__restrict__ out, int32_t n_tokens,
                                        int32_t n_kv_heads) {
  const int row_id = static_cast<int>(blockIdx.x);
  const int total_rows = n_tokens * n_kv_heads * 2;
  if (row_id >= total_rows) {
    return;
  }
  const int kv_sel = row_id & 1;
  const int tk = row_id >> 1;
  const int g = static_cast<int>(threadIdx.x) / WARP;
  const int lane = static_cast<int>(threadIdx.x) & (WARP - 1);

  const __half *src = (kv_sel == 0 ? k : v) + static_cast<size_t>(tk) * HEAD_DIM;
  const int d0 = g * GROUP_SIZE + lane;
  const int d1 = d0 + WARP;
  const float x0 = __half2float(src[d0]);
  const float x1 = __half2float(src[d1]);
  const float amax = warp_max(fmaxf(fabsf(x0), fabsf(x1)));
  const __half scale_h = __float2half_rn(fmaxf(amax / QUANT_MAX, MIN_SCALE));
  const float scale_f = __half2float(scale_h);

  uint8_t *dst = out + static_cast<size_t>(row_id) * ROW_BYTES;
  if (lane == 0) {
    *reinterpret_cast<unsigned short *>(dst + SCALE_OFFSET + g * 2) = __half_as_ushort(scale_h);
  }
  const int q0 = __float2int_rn(fminf(fmaxf(x0 / scale_f, -QUANT_MAX), QUANT_MAX));
  const int q1 = __float2int_rn(fminf(fmaxf(x1 / scale_f, -QUANT_MAX), QUANT_MAX));
  dst[d0] = static_cast<uint8_t>(static_cast<int8_t>(q0));
  dst[d1] = static_cast<uint8_t>(static_cast<int8_t>(q1));
}

// Scatters contiguous staged K+V pools [n_pools, n_kv_heads, 2112] into HBM LRU slots.
__global__ void __launch_bounds__(SCATTER_THREADS)
    qsa_cold_scatter_pools_kernel(const uint8_t *__restrict__ staged,
                                  const int32_t *__restrict__ dst_slots,
                                  uint8_t *__restrict__ lru_kv, int32_t n_pools,
                                  int32_t n_kv_heads, int32_t cache_slots) {
  const int blk = static_cast<int>(blockIdx.x);
  const int p = blk / n_kv_heads;
  const int h = blk % n_kv_heads;
  if (p >= n_pools) {
    return;
  }
  const int slot = dst_slots[p];
  if (slot < 0 || slot >= cache_slots) {
    return;
  }
  const uint4 *src4 = reinterpret_cast<const uint4 *>(
      staged + (static_cast<size_t>(p) * n_kv_heads + h) * POOL_KV_BYTES);
  uint4 *dst4 = reinterpret_cast<uint4 *>(
      lru_kv + (static_cast<size_t>(slot) * n_kv_heads + h) * POOL_KV_BYTES);
  for (int i = static_cast<int>(threadIdx.x); i < POOL_KV_U4; i += SCATTER_THREADS) {
    dst4[i] = src4[i];
  }
}

template <int HPW>
struct ColdAttnSmem {
  float acc[ATTN_WARPS][HPW][HEAD_DIM];
  float m[ATTN_WARPS][HPW];
  float s[ATTN_WARPS][HPW];
};

static_assert(sizeof(ColdAttnSmem<MAX_HPW>) <= 48 * 1024, "SM70 SMEM budget for 2+ CTAs/SM");

template <int HPW>
__device__ __forceinline__ void attend_pool_tokens(const uint8_t *k_pool, const uint8_t *v_pool,
                                                   int count, int active_h, int lane,
                                                   const float q_reg[HPW][LANE_DIMS],
                                                   float acc[HPW][LANE_DIMS], float m[HPW],
                                                   float s[HPW]) {
  for (int j = 0; j < count; ++j) {
    float k_vec[LANE_DIMS];
    load_i8g64_vec8(k_pool + static_cast<size_t>(j) * ROW_BYTES, lane, k_vec);
    float scores[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      float dot = 0.0f;
      if (h < active_h) {
#pragma unroll
        for (int d = 0; d < LANE_DIMS; ++d) {
          dot = fmaf(q_reg[h][d], k_vec[d], dot);
        }
      }
      scores[h] = warp_sum(dot);
    }
    float v_vec[LANE_DIMS];
    load_i8g64_vec8(v_pool + static_cast<size_t>(j) * ROW_BYTES, lane, v_vec);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      if (h < active_h) {
        const float sc = scores[h];
        const float m_old = m[h];
        const float m_new = fmaxf(m_old, sc);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
        const float p = __expf(sc - m_new);
        s[h] = s[h] * alpha + p;
#pragma unroll
        for (int d = 0; d < LANE_DIMS; ++d) {
          acc[h][d] = fmaf(p, v_vec[d], acc[h][d] * alpha);
        }
        m[h] = m_new;
      }
    }
  }
}

template <int HPW>
__global__ void __launch_bounds__(ATTN_THREADS) qsa_cold_attn_i8g64_kernel(ColdQsaAttnParams p) {
  const int tok = static_cast<int>(blockIdx.x);
  const int hs = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int kv_h = hs / p.slices;
  const int slice = hs % p.slices;
  const int q_head_base = kv_h * p.group + slice * HPW;
  const int active_h = min(HPW, p.group - slice * HPW);
  if (tok >= p.n_tokens || kv_h >= p.n_kv_heads || active_h <= 0) {
    return;
  }

  const int warp_id = static_cast<int>(threadIdx.x) / WARP;
  const int lane = static_cast<int>(threadIdx.x) & (WARP - 1);

  float q_reg[HPW][LANE_DIMS];
  float acc[HPW][LANE_DIMS];
  float m[HPW];
  float s[HPW];
  const __half *q_base = static_cast<const __half *>(p.q);
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    m[h] = -FLT_MAX;
    s[h] = 0.0f;
    if (h < active_h) {
      const __half *qh =
          q_base + (static_cast<size_t>(tok) * p.n_q_heads + q_head_base + h) * HEAD_DIM;
      const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(qh + lane * LANE_DIMS));
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __half2 h2 = *reinterpret_cast<const __half2 *>(&words[w]);
        const float2 f2 = __half22float2(h2);
        q_reg[h][w * 2] = f2.x * p.scale;
        q_reg[h][w * 2 + 1] = f2.y * p.scale;
        acc[h][w * 2] = 0.0f;
        acc[h][w * 2 + 1] = 0.0f;
      }
    } else {
#pragma unroll
      for (int d = 0; d < LANE_DIMS; ++d) {
        q_reg[h][d] = 0.0f;
        acc[h][d] = 0.0f;
      }
    }
  }

  const int n_sel = min(p.topk, max(0, p.n_selected[tok]));
  const int per_split = (n_sel + p.splits - 1) / p.splits;
  const int begin = split * per_split;
  const int end = min(n_sel, begin + per_split);
  const int32_t *sel_row = p.remapped_slots + static_cast<size_t>(tok) * p.topk;

  for (int idx = begin + warp_id; idx < end; idx += ATTN_WARPS) {
    const int slot = sel_row[idx];
    if (slot < 0 || slot >= p.cache_slots) {
      continue;
    }
    const uint8_t *pool_base =
        p.lru_kv + (static_cast<size_t>(slot) * p.n_kv_heads + kv_h) * POOL_KV_BYTES;
    attend_pool_tokens<HPW>(pool_base, pool_base + POOL_HALF_BYTES, POOL_TOKENS, active_h, lane,
                            q_reg, acc, m, s);
  }

  if (split == 0 && warp_id == 0 && p.tail_kv != nullptr && p.tail_lens != nullptr) {
    const int tlen = min(POOL_TOKENS, max(0, p.tail_lens[tok]));
    if (tlen > 0) {
      const uint8_t *tail_base =
          p.tail_kv + (static_cast<size_t>(tok) * p.n_kv_heads + kv_h) * POOL_KV_BYTES;
      attend_pool_tokens<HPW>(tail_base, tail_base + POOL_HALF_BYTES, tlen, active_h, lane, q_reg,
                              acc, m, s);
    }
  }

  __shared__ ColdAttnSmem<HPW> smem;
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    if (h < active_h) {
#pragma unroll
      for (int d = 0; d < LANE_DIMS; ++d) {
        smem.acc[warp_id][h][lane * LANE_DIMS + d] = acc[h][d];
      }
      if (lane == 0) {
        smem.m[warp_id][h] = m[h];
        smem.s[warp_id][h] = s[h];
      }
    }
  }
  __syncthreads();

  if (warp_id != 0) {
    return;
  }

  __half *out_base = static_cast<__half *>(p.out);
  for (int h = 0; h < active_h; ++h) {
    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < ATTN_WARPS; ++w) {
      m_all = fmaxf(m_all, smem.m[w][h]);
    }
    float s_all = 0.0f;
    float weights[ATTN_WARPS];
#pragma unroll
    for (int w = 0; w < ATTN_WARPS; ++w) {
      const float mw = smem.m[w][h];
      const float factor = (mw == -FLT_MAX) ? 0.0f : __expf(mw - m_all);
      weights[w] = factor;
      s_all += smem.s[w][h] * factor;
    }
    float merged[LANE_DIMS];
#pragma unroll
    for (int d = 0; d < LANE_DIMS; ++d) {
      float sum = 0.0f;
      const int col = lane * LANE_DIMS + d;
#pragma unroll
      for (int w = 0; w < ATTN_WARPS; ++w) {
        sum = fmaf(smem.acc[w][h][col], weights[w], sum);
      }
      merged[d] = sum;
    }
    const size_t q_row = static_cast<size_t>(tok) * p.n_q_heads + q_head_base + h;
    if (p.splits == 1) {
      const float inv_s = (s_all > 0.0f) ? (1.0f / s_all) : 0.0f;
      __half *oh = out_base + q_row * HEAD_DIM + lane * LANE_DIMS;
#pragma unroll
      for (int d = 0; d < LANE_DIMS; ++d) {
        oh[d] = __float2half_rn(merged[d] * inv_s);
      }
    } else {
      const size_t part_row = q_row * static_cast<size_t>(p.splits) + static_cast<size_t>(split);
      float *pa = p.part_acc + part_row * HEAD_DIM + lane * LANE_DIMS;
#pragma unroll
      for (int d = 0; d < LANE_DIMS; ++d) {
        pa[d] = merged[d];
      }
      if (lane == 0) {
        p.part_ml[part_row * 2] = m_all;
        p.part_ml[part_row * 2 + 1] = s_all;
      }
    }
  }
}

__global__ void __launch_bounds__(REDUCE_THREADS)
    qsa_cold_attn_reduce_kernel(const float *__restrict__ part_acc,
                                const float *__restrict__ part_ml, __half *__restrict__ out,
                                int32_t total_q_rows, int32_t splits) {
  const int q_row = static_cast<int>(blockIdx.x);
  const int dim = static_cast<int>(threadIdx.x);
  if (q_row >= total_q_rows || dim >= HEAD_DIM) {
    return;
  }
  const size_t base = static_cast<size_t>(q_row) * static_cast<size_t>(splits);
  float m_all = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) {
    m_all = fmaxf(m_all, part_ml[(base + sp) * 2]);
  }
  float s_all = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float ms = part_ml[(base + sp) * 2];
    const float ss = part_ml[(base + sp) * 2 + 1];
    if (ms != -FLT_MAX) {
      const float w = __expf(ms - m_all);
      s_all += ss * w;
      acc = fmaf(part_acc[(base + sp) * HEAD_DIM + dim], w, acc);
    }
  }
  const float inv_s = (s_all > 0.0f) ? (1.0f / s_all) : 0.0f;
  out[static_cast<size_t>(q_row) * HEAD_DIM + dim] = __float2half_rn(acc * inv_s);
}

int32_t choose_splits(int32_t n_tokens, int32_t n_q_heads, int32_t n_kv_heads, int32_t topk) {
  if (n_tokens <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || topk <= 0) {
    return 1;
  }
  const int32_t group = n_q_heads / n_kv_heads;
  const int32_t hpw = choose_hpw(group);
  const int32_t slices = (group + hpw - 1) / hpw;
  const int32_t base_ctas = n_tokens * n_kv_heads * slices;
  if (base_ctas >= TARGET_CTAS || topk <= 32) {
    return 1;
  }
  int32_t splits = (TARGET_CTAS + base_ctas - 1) / base_ctas;
  const int32_t max_useful = max(1, topk / 16);
  if (splits > max_useful) {
    splits = max_useful;
  }
  if (splits > MAX_SPLITS) {
    splits = MAX_SPLITS;
  }
  return max(1, splits);
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_cold_splits(int32_t n_tokens, int32_t n_q_heads,
                                                  int32_t n_kv_heads, int32_t topk) {
  return choose_splits(n_tokens, n_q_heads, n_kv_heads, topk);
}

extern "C" int32_t mistralrs_v100_qsa_cold_quantize_pack_i8g64(const void *k, const void *v,
                                                               uint8_t *out, int32_t n_tokens,
                                                               int32_t n_kv_heads, int64_t stream) {
  if (k == nullptr || v == nullptr || out == nullptr || n_tokens <= 0 || n_kv_heads <= 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int32_t blocks = n_tokens * n_kv_heads * 2;
  qsa_cold_quantize_pack_i8g64_kernel<<<blocks, PACK_THREADS, 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half *>(k), static_cast<const __half *>(v), out, n_tokens, n_kv_heads);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_qsa_cold_scatter_pools(const uint8_t *staged,
                                                         const int32_t *dst_slots, uint8_t *lru_kv,
                                                         int32_t n_pools, int32_t n_kv_heads,
                                                         int32_t cache_slots, int64_t stream) {
  if (n_pools == 0) {
    return 0;
  }
  if (staged == nullptr || dst_slots == nullptr || lru_kv == nullptr || n_pools < 0 ||
      n_kv_heads <= 0 || cache_slots <= 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int32_t blocks = n_pools * n_kv_heads;
  qsa_cold_scatter_pools_kernel<<<blocks, SCATTER_THREADS, 0,
                                  reinterpret_cast<cudaStream_t>(stream)>>>(
      staged, dst_slots, lru_kv, n_pools, n_kv_heads, cache_slots);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_qsa_cold_attn_i8g64(const ColdQsaAttnParams *params,
                                                      int64_t stream) {
  if (params == nullptr || params->q == nullptr || params->lru_kv == nullptr ||
      params->remapped_slots == nullptr || params->n_selected == nullptr ||
      params->out == nullptr || params->n_tokens <= 0 || params->n_q_heads <= 0 ||
      params->n_kv_heads <= 0 || params->n_q_heads % params->n_kv_heads != 0 ||
      params->topk <= 0 || params->cache_slots <= 0 || params->splits <= 0 ||
      params->splits > MAX_SPLITS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (params->splits > 1 && (params->part_acc == nullptr || params->part_ml == nullptr)) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  ColdQsaAttnParams p = *params;
  p.group = p.n_q_heads / p.n_kv_heads;
  const int32_t hpw = choose_hpw(p.group);
  p.slices = (p.group + hpw - 1) / hpw;
  const dim3 grid(static_cast<unsigned int>(p.n_tokens),
                  static_cast<unsigned int>(p.n_kv_heads * p.slices),
                  static_cast<unsigned int>(p.splits));
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (hpw == HPW_3) {
    qsa_cold_attn_i8g64_kernel<HPW_3><<<grid, ATTN_THREADS, 0, st>>>(p);
  } else if (hpw == HPW_4) {
    qsa_cold_attn_i8g64_kernel<HPW_4><<<grid, ATTN_THREADS, 0, st>>>(p);
  } else {
    qsa_cold_attn_i8g64_kernel<MAX_HPW><<<grid, ATTN_THREADS, 0, st>>>(p);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  if (p.splits > 1) {
    const int32_t total_q_rows = p.n_tokens * p.n_q_heads;
    qsa_cold_attn_reduce_kernel<<<total_q_rows, REDUCE_THREADS, 0, st>>>(
        p.part_acc, p.part_ml, static_cast<__half *>(p.out), total_q_rows, p.splits);
    return static_cast<int32_t>(cudaGetLastError());
  }
  return 0;
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_handle_bytes() {
  return static_cast<int32_t>(sizeof(cudaIpcMemHandle_t));
}

extern "C" int32_t mistralrs_v100_qsa_cold_can_access_peer(int32_t dev, int32_t peer,
                                                           int32_t *can_access) {
  if (can_access == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  int can = 0;
  const cudaError_t err = cudaDeviceCanAccessPeer(&can, dev, peer);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  if (can != 0) {
    const cudaError_t en = cudaDeviceEnablePeerAccess(peer, 0);
    if (en != cudaSuccess && en != cudaErrorPeerAccessAlreadyEnabled) {
      cudaGetLastError();
      can = 0;
    }
  }
  *can_access = can;
  return 0;
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_alloc(size_t bytes, void **ptr_out,
                                                     void *handle_out) {
  if (bytes == 0 || ptr_out == nullptr || handle_out == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytes);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  err = cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t *>(handle_out), ptr);
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  *ptr_out = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_open(const void *handle, void **ptr_out) {
  if (handle == nullptr || ptr_out == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaIpcOpenMemHandle(
      ptr_out, *reinterpret_cast<const cudaIpcMemHandle_t *>(handle),
      cudaIpcMemLazyEnablePeerAccess));
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_close(void *ptr, int32_t is_owner) {
  if (ptr == nullptr) {
    return 0;
  }
  return static_cast<int32_t>(is_owner != 0 ? cudaFree(ptr) : cudaIpcCloseMemHandle(ptr));
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_event_handle_bytes() {
  return static_cast<int32_t>(sizeof(cudaIpcEventHandle_t));
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_event_create(void **ev_out, void *handle_out) {
  if (ev_out == nullptr || handle_out == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  cudaEvent_t ev = nullptr;
  cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventInterprocess);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  err = cudaIpcGetEventHandle(reinterpret_cast<cudaIpcEventHandle_t *>(handle_out), ev);
  if (err != cudaSuccess) {
    cudaEventDestroy(ev);
    return static_cast<int32_t>(err);
  }
  *ev_out = reinterpret_cast<void *>(ev);
  return 0;
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_event_open(const void *handle, void **ev_out) {
  if (handle == nullptr || ev_out == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  cudaEvent_t ev = nullptr;
  cudaError_t err =
      cudaIpcOpenEventHandle(&ev, *reinterpret_cast<const cudaIpcEventHandle_t *>(handle));
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  *ev_out = reinterpret_cast<void *>(ev);
  return 0;
}

extern "C" int32_t mistralrs_v100_qsa_cold_ipc_event_destroy(void *ev) {
  if (ev == nullptr) {
    return 0;
  }
  return static_cast<int32_t>(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev)));
}

extern "C" int32_t mistralrs_v100_qsa_cold_event_record(void *ev, int64_t stream) {
  if (ev == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(
      cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int32_t mistralrs_v100_qsa_cold_stream_wait_event(int64_t stream, void *ev) {
  if (ev == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),
                                                  reinterpret_cast<cudaEvent_t>(ev), 0));
}
