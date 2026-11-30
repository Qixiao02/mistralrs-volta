// SM70 sharded top-16 candidate pack/merge, greedy key limb pack/unpack, and device selector walk for GLM-5.3 DFlash2.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int VEC_HALVES = 8;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;

constexpr int TOPK = 16;
constexpr int SPARSE_TOPK = 128;
constexpr int SPARSE_SEGMENTS = 4;
constexpr int TK_WARPS = 8;
constexpr int TK_THREADS = TK_WARPS * WARP;
constexpr int TK_PER_LANE = 8;
constexpr int TK_WARP_SPAN = 512;
constexpr int TK_CHUNK = TK_WARPS * TK_WARP_SPAN;
static_assert(TK_WARP_SPAN % (WARP * TK_PER_LANE) == 0, "a warp span is whole lane passes");
static_assert(SPARSE_TOPK == SPARSE_SEGMENTS * WARP, "sparse topk splits across four warp registers");

constexpr int LIMBS = 4;
constexpr int LIMB_BITS = 16;
constexpr uint32_t LIMB_MASK = 0xffffu;
constexpr int KEY_WORDS = 2;
constexpr int KEY_THREADS = 128;

constexpr int MAX_ROWS = 8;
constexpr int MAX_TOPK_ROWS = 64;
constexpr int MAX_SPARSE_TOPK_ROWS = 64;
constexpr int MAX_WORLD = 8;
constexpr int MAX_MULTI_SLOTS = 8;
constexpr int MAX_SEL_STEPS = MAX_ROWS - 1;
constexpr int SEL_RANK = 256;
constexpr int SEL_THREADS = TOPK * TOPK;
constexpr int SEL_LD = SEL_RANK + 1;
constexpr int SEL_ROW_VECS = SEL_RANK / VEC_HALVES;
constexpr int SAMPLE_SPEC_FIELDS = 4;
constexpr float MAX_UNIT_UNIFORM = 0.99999994f;
constexpr uint32_t REJECT_STATUS_OK = 0u;
constexpr uint32_t REJECT_STATUS_ERR = 1u;
constexpr int REJECT_OUT_WORDS = 3;

constexpr uint32_t F32_SIGN = 0x80000000u;
constexpr uint32_t F32_MAG = 0x7fffffffu;
constexpr uint32_t LOW_ALL = 0xffffffffu;
constexpr int32_t CANONICAL_QNAN_BITS = 0x7fc00000;
constexpr int KEY_SHIFT = 32;

enum DtypeCode : int32_t { DT_F16 = 0, DT_F32 = 1 };

__device__ __forceinline__ float load1(const void *base, size_t i, int32_t dt) {
  return dt == DT_F32 ? static_cast<const float *>(base)[i] : __half2float(static_cast<const __half *>(base)[i]);
}

// Identical key ordering to glm5_drafter.cu: descending value, ascending global id, NaN at rank 0, -0 mapped to +0.
__device__ __forceinline__ uint64_t topk_key(float v, uint32_t id) {
  uint32_t ord;
  if (isnan(v)) {
    ord = 0u;
  } else {
    const uint32_t b = v == 0.0f ? 0u : __float_as_uint(v);
    ord = (b & F32_SIGN) ? ~b : (b | F32_SIGN);
  }
  return (static_cast<uint64_t>(ord) << KEY_SHIFT) | static_cast<uint64_t>(LOW_ALL - id);
}

__device__ __forceinline__ void topk_unkey(uint64_t key, float &v, uint32_t &id) {
  const uint32_t ord = static_cast<uint32_t>(key >> KEY_SHIFT);
  id = LOW_ALL - static_cast<uint32_t>(key & LOW_ALL);
  if (ord == 0u) {
    v = __int_as_float(CANONICAL_QNAN_BITS);
  } else {
    v = __uint_as_float((ord & F32_SIGN) ? (ord & F32_MAG) : ~ord);
  }
}

__device__ __forceinline__ void warp_topk_offer(uint64_t &list, uint64_t cand, int lane) {
  uint64_t thr = __shfl_sync(FULL_MASK, list, TOPK - 1);
  unsigned pending = __ballot_sync(FULL_MASK, cand > thr);
  while (pending != 0u) {
    const int src = __ffs(pending) - 1;
    pending &= pending - 1u;
    const uint64_t c = __shfl_sync(FULL_MASK, cand, src);
    if (c <= thr) {
      continue;
    }
    const int pos = __popc(__ballot_sync(FULL_MASK, lane < TOPK && list > c));
    const uint64_t up = __shfl_up_sync(FULL_MASK, list, 1);
    if (lane < TOPK && lane >= pos) {
      list = lane == pos ? c : up;
    }
    thr = __shfl_sync(FULL_MASK, list, TOPK - 1);
  }
}

// 16-bit unsigned limbs are exact in f32 (0..65535) and stay far from PushAllReduce's 0x7f7f7f7f sentinel.
__device__ __forceinline__ float4 pack_u64_limbs(uint64_t key) {
  const uint32_t lo = static_cast<uint32_t>(key & LOW_ALL);
  const uint32_t hi = static_cast<uint32_t>(key >> KEY_SHIFT);
  return make_float4(static_cast<float>(lo & LIMB_MASK), static_cast<float>(lo >> LIMB_BITS),
                     static_cast<float>(hi & LIMB_MASK), static_cast<float>(hi >> LIMB_BITS));
}

__device__ __forceinline__ void store_limbs(float *dst, float4 v) {
  if ((reinterpret_cast<uintptr_t>(dst) & VEC_ALIGN_MASK) == 0u) {
    *reinterpret_cast<float4 *>(dst) = v;
  } else {
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
}

__device__ __forceinline__ float4 load_limbs(const float *src) {
  if ((reinterpret_cast<uintptr_t>(src) & VEC_ALIGN_MASK) == 0u) {
    return *reinterpret_cast<const float4 *>(src);
  }
  return make_float4(src[0], src[1], src[2], src[3]);
}

__device__ __forceinline__ uint64_t unpack_u64_limbs(float4 f) {
  const uint64_t w0 = static_cast<uint64_t>(__float2uint_rn(f.x)) & LIMB_MASK;
  const uint64_t w1 = static_cast<uint64_t>(__float2uint_rn(f.y)) & LIMB_MASK;
  const uint64_t w2 = static_cast<uint64_t>(__float2uint_rn(f.z)) & LIMB_MASK;
  const uint64_t w3 = static_cast<uint64_t>(__float2uint_rn(f.w)) & LIMB_MASK;
  return w0 | (w1 << LIMB_BITS) | (w2 << (2 * LIMB_BITS)) | (w3 << (3 * LIMB_BITS));
}

struct ShardTopkPackArgs {
  const void *logits;
  uint64_t *keys;
  float *packed;
  int32_t rows;
  int32_t local_vocab;
  int32_t chunks;
  int32_t dt;
  uint32_t vocab_base;
  int32_t rank;
  int32_t world;
};

__global__ void __launch_bounds__(TK_THREADS) topk_shard_partial_kernel(const ShardTopkPackArgs a) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.y;
  const int begin = blockIdx.x * TK_CHUNK + warp * TK_WARP_SPAN;
  const int end = min(static_cast<int>(a.local_vocab), begin + TK_WARP_SPAN);
  const size_t roff = static_cast<size_t>(row) * a.local_vocab;
  const size_t elem_bytes = a.dt == DT_F32 ? sizeof(float) : sizeof(__half);
  const uintptr_t row_addr = reinterpret_cast<uintptr_t>(a.logits) + roff * elem_bytes;
  const bool row_aligned = (row_addr & VEC_ALIGN_MASK) == 0u;
  uint64_t list = 0ull;
  for (int e0 = begin; e0 < end; e0 += WARP * TK_PER_LANE) {
    const int e = e0 + lane * TK_PER_LANE;
    float v[TK_PER_LANE];
    if (row_aligned && e + TK_PER_LANE <= end) {
      if (a.dt == DT_F32) {
        const float4 lo = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e);
        const float4 hi = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e + 4);
        v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w, v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
      } else {
        const uint4 raw = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.logits) + roff + e);
        const __half2 *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int j = 0; j < TK_PER_LANE / 2; ++j) {
          const float2 f = __half22float2(h[j]);
          v[2 * j] = f.x;
          v[2 * j + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < TK_PER_LANE; ++j) {
        v[j] = e + j < end ? load1(a.logits, roff + e + j, a.dt) : 0.0f;
      }
    }
#pragma unroll
    for (int j = 0; j < TK_PER_LANE; ++j) {
      const uint64_t cand = e + j < end ? topk_key(v[j], a.vocab_base + static_cast<uint32_t>(e + j)) : 0ull;
      warp_topk_offer(list, cand, lane);
    }
  }
  if (lane < TOPK) {
    a.keys[(static_cast<size_t>(row) * a.chunks * TK_WARPS + blockIdx.x * TK_WARPS + warp) * TOPK + lane] = list;
  }
}

__global__ void __launch_bounds__(TK_THREADS) topk_shard_merge_pack_kernel(const ShardTopkPackArgs a) {
  __shared__ uint64_t best[TK_WARPS * TOPK];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.x;
  const int n = a.chunks * TK_WARPS * TOPK;
  const uint64_t *keys = a.keys + static_cast<size_t>(row) * n;
  uint64_t list = 0ull;
  for (int i0 = warp * WARP; i0 < n; i0 += TK_THREADS) {
    const int i = i0 + lane;
    warp_topk_offer(list, i < n ? keys[i] : 0ull, lane);
  }
  if (lane < TOPK) {
    best[warp * TOPK + lane] = list;
  }
  for (int idx = threadIdx.x; idx < a.world * TOPK; idx += TK_THREADS) {
    const int r = idx / TOPK;
    const int k = idx % TOPK;
    if (r != a.rank) {
      float *dst = a.packed + ((static_cast<size_t>(r) * a.rows + row) * TOPK + k) * LIMBS;
      store_limbs(dst, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  list = 0ull;
  for (int i0 = 0; i0 < TK_WARPS * TOPK; i0 += WARP) {
    warp_topk_offer(list, best[i0 + lane], lane);
  }
  if (lane < TOPK) {
    float *dst = a.packed + ((static_cast<size_t>(a.rank) * a.rows + row) * TOPK + lane) * LIMBS;
    store_limbs(dst, pack_u64_limbs(list));
  }
}

struct ShardTopkMergeArgs {
  const float *packed;
  float *vals;
  uint32_t *ids;
  int32_t world;
  int32_t rows;
};

__global__ void __launch_bounds__(WARP) topk_shard_merge_kernel(const ShardTopkMergeArgs a) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int total = a.world * TOPK;
  uint64_t list = 0ull;
  for (int i0 = 0; i0 < total; i0 += WARP) {
    const int idx = i0 + lane;
    uint64_t cand = 0ull;
    if (idx < total) {
      const int r = idx / TOPK;
      const int k = idx % TOPK;
      const float *src = a.packed + ((static_cast<size_t>(r) * a.rows + row) * TOPK + k) * LIMBS;
      cand = unpack_u64_limbs(load_limbs(src));
    }
    warp_topk_offer(list, cand, lane);
  }
  if (lane < TOPK) {
    float v;
    uint32_t id;
    topk_unkey(list, v, id);
    a.vals[row * TOPK + lane] = v;
    a.ids[row * TOPK + lane] = id;
  }
}

struct SelectorStepsArgs {
  const float *vals;
  const uint32_t *ids;
  const float *g;
  const __half *pred;
  const __half *succ;
  const uint32_t *anchor;
  float *lattice;
  uint32_t *drafts;
  int32_t steps;
  uint32_t vocab;
};

__global__ void __launch_bounds__(SEL_THREADS) selector_lattice_steps_kernel(const SelectorStepsArgs a) {
  __shared__ float gp[TOPK * SEL_LD];
  __shared__ float sc[TOPK * SEL_LD];
  const int s = blockIdx.x;
  const uint32_t anchor = *a.anchor;
  for (int i = threadIdx.x; i < TOPK * SEL_ROW_VECS; i += SEL_THREADS) {
    const int p = i / SEL_ROW_VECS;
    const int r0 = (i % SEL_ROW_VECS) * VEC_HALVES;
    uint32_t pid = s == 0 ? anchor : a.ids[(s - 1) * TOPK + p];
    uint32_t cid = a.ids[s * TOPK + p];
    if (pid >= a.vocab) {
      pid = 0u;
    }
    if (cid >= a.vocab) {
      cid = 0u;
    }
    const uint4 pr = *reinterpret_cast<const uint4 *>(a.pred + static_cast<size_t>(pid) * SEL_RANK + r0);
    const uint4 sr = *reinterpret_cast<const uint4 *>(a.succ + static_cast<size_t>(cid) * SEL_RANK + r0);
    const __half *ph = reinterpret_cast<const __half *>(&pr);
    const __half *sh = reinterpret_cast<const __half *>(&sr);
#pragma unroll
    for (int j = 0; j < VEC_HALVES; ++j) {
      gp[p * SEL_LD + r0 + j] = __half2float(ph[j]) * a.g[s * SEL_RANK + r0 + j];
      sc[p * SEL_LD + r0 + j] = __half2float(sh[j]);
    }
  }
  __syncthreads();
  const int p = threadIdx.x / TOPK;
  const int c = threadIdx.x % TOPK;
  float acc = 0.0f;
#pragma unroll 8
  for (int r = 0; r < SEL_RANK; ++r) {
    acc = fmaf(gp[p * SEL_LD + r], sc[c * SEL_LD + r], acc);
  }
  a.lattice[(s * TOPK + p) * TOPK + c] = a.vals[s * TOPK + c] + acc;
}

__global__ void __launch_bounds__(WARP) selector_walk_steps_kernel(const SelectorStepsArgs a) {
  const int lane = threadIdx.x;
  int prev = 0;
  for (int s = 0; s < a.steps; ++s) {
    float v = -INFINITY;
    if (lane < TOPK) {
      v = a.lattice[(s * TOPK + prev) * TOPK + lane];
      if (isnan(v)) {
        v = -INFINITY;
      }
    }
    int idx = lane;
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(FULL_MASK, v, off);
      const int oi = __shfl_xor_sync(FULL_MASK, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      a.drafts[s] = a.ids[s * TOPK + idx];
    }
    prev = idx;
  }
}

struct KeyPackArgs {
  const uint32_t *keys;
  float *packed;
  int32_t rows;
  int32_t rank;
  int32_t world;
};

__global__ void __launch_bounds__(KEY_THREADS) pack_u64_keys_f32_kernel(const KeyPackArgs a) {
  const int idx = blockIdx.x * KEY_THREADS + threadIdx.x;
  if (idx >= a.world * a.rows) {
    return;
  }
  const int r = idx / a.rows;
  const int row = idx % a.rows;
  float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (r == a.rank) {
    const uint32_t lo = a.keys[static_cast<size_t>(row) * KEY_WORDS];
    const uint32_t hi = a.keys[static_cast<size_t>(row) * KEY_WORDS + 1];
    v = make_float4(static_cast<float>(lo & LIMB_MASK), static_cast<float>(lo >> LIMB_BITS),
                    static_cast<float>(hi & LIMB_MASK), static_cast<float>(hi >> LIMB_BITS));
  }
  store_limbs(a.packed + static_cast<size_t>(idx) * LIMBS, v);
}

struct KeyUnpackArgs {
  const float *packed;
  uint32_t *keys;
  int32_t total;
};

__global__ void __launch_bounds__(KEY_THREADS) unpack_u64_keys_u32_kernel(const KeyUnpackArgs a) {
  const int idx = blockIdx.x * KEY_THREADS + threadIdx.x;
  if (idx >= a.total) {
    return;
  }
  const float4 f = load_limbs(a.packed + static_cast<size_t>(idx) * LIMBS);
  const uint64_t key = unpack_u64_limbs(f);
  a.keys[static_cast<size_t>(idx) * KEY_WORDS] = static_cast<uint32_t>(key & LOW_ALL);
  a.keys[static_cast<size_t>(idx) * KEY_WORDS + 1] = static_cast<uint32_t>(key >> KEY_SHIFT);
}

__device__ __forceinline__ void warp_topk128_offer(
    uint64_t &l0, uint64_t &l1, uint64_t &l2, uint64_t &l3, uint64_t cand, int lane) {
  uint64_t thr = __shfl_sync(FULL_MASK, l3, WARP - 1);
  unsigned pending = __ballot_sync(FULL_MASK, cand > thr);
  while (pending != 0u) {
    const int src = __ffs(pending) - 1;
    pending &= pending - 1u;
    const uint64_t c = __shfl_sync(FULL_MASK, cand, src);
    if (c <= thr) {
      continue;
    }
    const uint64_t b0 = __shfl_sync(FULL_MASK, l0, WARP - 1);
    const uint64_t b1 = __shfl_sync(FULL_MASK, l1, WARP - 1);
    const uint64_t b2 = __shfl_sync(FULL_MASK, l2, WARP - 1);
    const uint64_t up0 = __shfl_up_sync(FULL_MASK, l0, 1);
    const uint64_t up1 = __shfl_up_sync(FULL_MASK, l1, 1);
    const uint64_t up2 = __shfl_up_sync(FULL_MASK, l2, 1);
    const uint64_t up3 = __shfl_up_sync(FULL_MASK, l3, 1);
    if (c > b0) {
      const int pos = __popc(__ballot_sync(FULL_MASK, l0 > c));
      l3 = lane == 0 ? b2 : up3;
      l2 = lane == 0 ? b1 : up2;
      l1 = lane == 0 ? b0 : up1;
      if (lane >= pos) {
        l0 = lane == pos ? c : up0;
      }
    } else if (c > b1) {
      const int pos = __popc(__ballot_sync(FULL_MASK, l1 > c));
      l3 = lane == 0 ? b2 : up3;
      l2 = lane == 0 ? b1 : up2;
      if (lane >= pos) {
        l1 = lane == pos ? c : up1;
      }
    } else if (c > b2) {
      const int pos = __popc(__ballot_sync(FULL_MASK, l2 > c));
      l3 = lane == 0 ? b2 : up3;
      if (lane >= pos) {
        l2 = lane == pos ? c : up2;
      }
    } else {
      const int pos = __popc(__ballot_sync(FULL_MASK, l3 > c));
      if (lane >= pos) {
        l3 = lane == pos ? c : up3;
      }
    }
    thr = __shfl_sync(FULL_MASK, l3, WARP - 1);
  }
}

__global__ void __launch_bounds__(TK_THREADS) topk128_shard_partial_kernel(const ShardTopkPackArgs a) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.y;
  const int begin = blockIdx.x * TK_CHUNK + warp * TK_WARP_SPAN;
  const int end = min(static_cast<int>(a.local_vocab), begin + TK_WARP_SPAN);
  const size_t roff = static_cast<size_t>(row) * a.local_vocab;
  const size_t elem_bytes = a.dt == DT_F32 ? sizeof(float) : sizeof(__half);
  const uintptr_t row_addr = reinterpret_cast<uintptr_t>(a.logits) + roff * elem_bytes;
  const bool row_aligned = (row_addr & VEC_ALIGN_MASK) == 0u;
  uint64_t l0 = 0ull;
  uint64_t l1 = 0ull;
  uint64_t l2 = 0ull;
  uint64_t l3 = 0ull;
  for (int e0 = begin; e0 < end; e0 += WARP * TK_PER_LANE) {
    const int e = e0 + lane * TK_PER_LANE;
    float v[TK_PER_LANE];
    if (row_aligned && e + TK_PER_LANE <= end) {
      if (a.dt == DT_F32) {
        const float4 lo = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e);
        const float4 hi = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e + 4);
        v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w, v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
      } else {
        const uint4 raw = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.logits) + roff + e);
        const __half2 *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int j = 0; j < TK_PER_LANE / 2; ++j) {
          const float2 f = __half22float2(h[j]);
          v[2 * j] = f.x;
          v[2 * j + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < TK_PER_LANE; ++j) {
        v[j] = e + j < end ? load1(a.logits, roff + e + j, a.dt) : 0.0f;
      }
    }
#pragma unroll
    for (int j = 0; j < TK_PER_LANE; ++j) {
      const uint64_t cand = e + j < end ? topk_key(v[j], a.vocab_base + static_cast<uint32_t>(e + j)) : 0ull;
      warp_topk128_offer(l0, l1, l2, l3, cand, lane);
    }
  }
  const size_t base = (static_cast<size_t>(row) * a.chunks * TK_WARPS + blockIdx.x * TK_WARPS + warp) * SPARSE_TOPK;
  a.keys[base + lane] = l0;
  a.keys[base + WARP + lane] = l1;
  a.keys[base + 2 * WARP + lane] = l2;
  a.keys[base + 3 * WARP + lane] = l3;
}

__global__ void __launch_bounds__(TK_THREADS) topk128_shard_merge_pack_kernel(const ShardTopkPackArgs a) {
  __shared__ uint64_t best[TK_WARPS * SPARSE_TOPK];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.x;
  const int n = a.chunks * TK_WARPS * SPARSE_TOPK;
  const uint64_t *keys = a.keys + static_cast<size_t>(row) * n;
  uint64_t l0 = 0ull;
  uint64_t l1 = 0ull;
  uint64_t l2 = 0ull;
  uint64_t l3 = 0ull;
  for (int i0 = warp * WARP; i0 < n; i0 += TK_THREADS) {
    const int i = i0 + lane;
    warp_topk128_offer(l0, l1, l2, l3, i < n ? keys[i] : 0ull, lane);
  }
  best[warp * SPARSE_TOPK + lane] = l0;
  best[warp * SPARSE_TOPK + WARP + lane] = l1;
  best[warp * SPARSE_TOPK + 2 * WARP + lane] = l2;
  best[warp * SPARSE_TOPK + 3 * WARP + lane] = l3;
  for (int idx = threadIdx.x; idx < a.world * SPARSE_TOPK; idx += TK_THREADS) {
    const int r = idx / SPARSE_TOPK;
    const int k = idx % SPARSE_TOPK;
    if (r != a.rank) {
      float *dst = a.packed + ((static_cast<size_t>(r) * a.rows + row) * SPARSE_TOPK + k) * LIMBS;
      store_limbs(dst, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  l0 = 0ull;
  l1 = 0ull;
  l2 = 0ull;
  l3 = 0ull;
  for (int i0 = 0; i0 < TK_WARPS * SPARSE_TOPK; i0 += WARP) {
    warp_topk128_offer(l0, l1, l2, l3, best[i0 + lane], lane);
  }
  const size_t row_off = ((static_cast<size_t>(a.rank) * a.rows + row) * SPARSE_TOPK) * LIMBS;
  store_limbs(a.packed + row_off + lane * LIMBS, pack_u64_limbs(l0));
  store_limbs(a.packed + row_off + (WARP + lane) * LIMBS, pack_u64_limbs(l1));
  store_limbs(a.packed + row_off + (2 * WARP + lane) * LIMBS, pack_u64_limbs(l2));
  store_limbs(a.packed + row_off + (3 * WARP + lane) * LIMBS, pack_u64_limbs(l3));
}

__global__ void __launch_bounds__(WARP) topk128_shard_merge_kernel(const ShardTopkMergeArgs a) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int total = a.world * SPARSE_TOPK;
  uint64_t l0 = 0ull;
  uint64_t l1 = 0ull;
  uint64_t l2 = 0ull;
  uint64_t l3 = 0ull;
  for (int i0 = 0; i0 < total; i0 += WARP) {
    const int idx = i0 + lane;
    uint64_t cand = 0ull;
    if (idx < total) {
      const int r = idx / SPARSE_TOPK;
      const int k = idx % SPARSE_TOPK;
      const float *src = a.packed + ((static_cast<size_t>(r) * a.rows + row) * SPARSE_TOPK + k) * LIMBS;
      cand = unpack_u64_limbs(load_limbs(src));
    }
    warp_topk128_offer(l0, l1, l2, l3, cand, lane);
  }
  float v0, v1, v2, v3;
  uint32_t id0, id1, id2, id3;
  topk_unkey(l0, v0, id0);
  topk_unkey(l1, v1, id1);
  topk_unkey(l2, v2, id2);
  topk_unkey(l3, v3, id3);
  const size_t base = static_cast<size_t>(row) * SPARSE_TOPK;
  a.vals[base + lane] = v0;
  a.ids[base + lane] = id0;
  a.vals[base + WARP + lane] = v1;
  a.ids[base + WARP + lane] = id1;
  a.vals[base + 2 * WARP + lane] = v2;
  a.ids[base + 2 * WARP + lane] = id2;
  a.vals[base + 3 * WARP + lane] = v3;
  a.ids[base + 3 * WARP + lane] = id3;
}

struct SelectorMultiArgs {
  const float *vals;
  const uint32_t *ids;
  const float *g;
  const __half *pred;
  const __half *succ;
  const uint32_t *anchors;
  const float *specs;
  const float *uniforms;
  float *lattice;
  uint32_t *drafts;
  float *probs;
  int32_t slots;
  int32_t steps;
  int32_t uniform_stride;
  uint32_t vocab;
};

__global__ void __launch_bounds__(SEL_THREADS) selector_lattice_multi_kernel(const SelectorMultiArgs a) {
  __shared__ float gp[TOPK * SEL_LD];
  __shared__ float sc[TOPK * SEL_LD];
  const int s = blockIdx.x;
  const int slot = blockIdx.y;
  const int row = slot * a.steps + s;
  const uint32_t anchor = a.anchors[slot];
  for (int i = threadIdx.x; i < TOPK * SEL_ROW_VECS; i += SEL_THREADS) {
    const int p = i / SEL_ROW_VECS;
    const int r0 = (i % SEL_ROW_VECS) * VEC_HALVES;
    uint32_t pid = s == 0 ? anchor : a.ids[(row - 1) * TOPK + p];
    uint32_t cid = a.ids[row * TOPK + p];
    if (pid >= a.vocab) {
      pid = 0u;
    }
    if (cid >= a.vocab) {
      cid = 0u;
    }
    const uint4 pr = *reinterpret_cast<const uint4 *>(a.pred + static_cast<size_t>(pid) * SEL_RANK + r0);
    const uint4 sr = *reinterpret_cast<const uint4 *>(a.succ + static_cast<size_t>(cid) * SEL_RANK + r0);
    const __half *ph = reinterpret_cast<const __half *>(&pr);
    const __half *sh = reinterpret_cast<const __half *>(&sr);
#pragma unroll
    for (int j = 0; j < VEC_HALVES; ++j) {
      gp[p * SEL_LD + r0 + j] = __half2float(ph[j]) * a.g[row * SEL_RANK + r0 + j];
      sc[p * SEL_LD + r0 + j] = __half2float(sh[j]);
    }
  }
  __syncthreads();
  const int p = threadIdx.x / TOPK;
  const int c = threadIdx.x % TOPK;
  float acc = 0.0f;
#pragma unroll 8
  for (int r = 0; r < SEL_RANK; ++r) {
    acc = fmaf(gp[p * SEL_LD + r], sc[c * SEL_LD + r], acc);
  }
  a.lattice[(row * TOPK + p) * TOPK + c] = a.vals[row * TOPK + c] + acc;
}

__global__ void __launch_bounds__(WARP) selector_walk_greedy_multi_kernel(const SelectorMultiArgs a) {
  const int slot = blockIdx.x;
  const int lane = threadIdx.x;
  int prev = 0;
  for (int s = 0; s < a.steps; ++s) {
    const int row = slot * a.steps + s;
    float v = -INFINITY;
    if (lane < TOPK) {
      v = a.lattice[(row * TOPK + prev) * TOPK + lane];
      if (isnan(v)) {
        v = -INFINITY;
      }
    }
    int idx = lane;
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(FULL_MASK, v, off);
      const int oi = __shfl_xor_sync(FULL_MASK, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      a.drafts[slot * a.steps + s] = a.ids[row * TOPK + idx];
    }
    prev = idx;
  }
}

__device__ __forceinline__ int32_t f32_total_order_key(float x) {
  const float norm = isnan(x) ? -INFINITY : x;
  const int32_t bits = __float_as_int(norm);
  return bits < 0 ? (bits ^ 0x7fffffff) : bits;
}

__global__ void __launch_bounds__(WARP) selector_walk_sampled_multi_kernel(const SelectorMultiArgs a) {
  __shared__ float s_scores[TOPK];
  __shared__ uint32_t s_ids[TOPK];
  __shared__ int s_order[TOPK];
  __shared__ double s_weights[TOPK];
  __shared__ float s_probs[TOPK];

  const int slot = blockIdx.x;
  const int lane = threadIdx.x;
  const float inv_t_f32 = a.specs[slot * SAMPLE_SPEC_FIELDS + 0];
  const int top_k_raw = static_cast<int>(a.specs[slot * SAMPLE_SPEC_FIELDS + 1] + 0.5f);
  const float top_p_f32 = a.specs[slot * SAMPLE_SPEC_FIELDS + 2];
  const float min_p_f32 = a.specs[slot * SAMPLE_SPEC_FIELDS + 3];
  const int keep_k = max(1, top_k_raw > 0 ? min(top_k_raw, TOPK) : TOPK);
  const bool use_top_p = top_p_f32 > 0.0f && top_p_f32 < 1.0f;
  const bool use_min_p = min_p_f32 > 0.0f && min_p_f32 < 1.0f;
  const double inv_t = static_cast<double>(inv_t_f32);

  int prev_choice = 0;
  for (int step = 0; step < a.steps; ++step) {
    const int row = slot * a.steps + step;
    if (lane < TOPK) {
      s_scores[lane] = a.lattice[(row * TOPK + prev_choice) * TOPK + lane];
      s_ids[lane] = a.ids[row * TOPK + lane];
      s_order[lane] = lane;
      s_weights[lane] = 0.0;
      s_probs[lane] = 0.0f;
    }
    __syncwarp();
    int chosen_slot = 0;
    if (lane == 0) {
      for (int i = 1; i < TOPK; ++i) {
        const int cur = s_order[i];
        const int32_t cur_ord = f32_total_order_key(s_scores[cur]);
        const uint32_t cur_id = s_ids[cur];
        int j = i - 1;
        while (j >= 0) {
          const int prev_idx = s_order[j];
          const int32_t prev_ord = f32_total_order_key(s_scores[prev_idx]);
          const uint32_t prev_id = s_ids[prev_idx];
          const bool swap_needed = (cur_ord > prev_ord) || (cur_ord == prev_ord && cur_id < prev_id);
          if (!swap_needed) {
            break;
          }
          s_order[j + 1] = prev_idx;
          --j;
        }
        s_order[j + 1] = cur;
      }

      const int best_slot = s_order[0];
      const float max_val = s_scores[best_slot];
      if (!isfinite(max_val) || !(inv_t > 0.0) || !isfinite(inv_t)) {
        s_probs[best_slot] = 1.0f;
        chosen_slot = best_slot;
      } else {
        const double max_scaled = static_cast<double>(max_val) * inv_t;
        double topk_sum = 0.0;
        for (int rank = 0; rank < keep_k; ++rank) {
          const int c = s_order[rank];
          const float sv = s_scores[c];
          if (isfinite(sv)) {
            const double w = exp(static_cast<double>(sv) * inv_t - max_scaled);
            if (isfinite(w) && w > 0.0) {
              s_weights[c] = w;
              topk_sum += w;
            }
          }
        }
        if (!(topk_sum > 0.0) || !isfinite(topk_sum)) {
          s_probs[best_slot] = 1.0f;
          chosen_slot = best_slot;
        } else {
          if (use_top_p) {
            const double cutoff = static_cast<double>(top_p_f32) * topk_sum;
            double cum = 0.0;
            for (int rank = 0; rank < keep_k; ++rank) {
              const int c = s_order[rank];
              if (rank > 0 && cum >= cutoff) {
                s_weights[c] = 0.0;
              } else {
                cum += s_weights[c];
              }
            }
          }
          if (use_min_p) {
            const double floor = s_weights[best_slot] * static_cast<double>(min_p_f32);
            for (int rank = 1; rank < keep_k; ++rank) {
              const int c = s_order[rank];
              if (s_weights[c] <= floor) {
                s_weights[c] = 0.0;
              }
            }
          }
          double filtered_sum = 0.0;
          for (int rank = 0; rank < keep_k; ++rank) {
            filtered_sum += s_weights[s_order[rank]];
          }
          if (!(filtered_sum > 0.0) || !isfinite(filtered_sum)) {
            s_probs[best_slot] = 1.0f;
            chosen_slot = best_slot;
          } else {
            float f32_sum = 0.0f;
            for (int rank = 0; rank < keep_k; ++rank) {
              const int c = s_order[rank];
              const float p = static_cast<float>(s_weights[c] / filtered_sum);
              if (p > 0.0f && isfinite(p)) {
                s_probs[c] = p;
                f32_sum += p;
              }
            }
            if (!(f32_sum > 0.0f) || !isfinite(f32_sum)) {
              for (int c = 0; c < TOPK; ++c) {
                s_probs[c] = 0.0f;
              }
              s_probs[best_slot] = 1.0f;
              chosen_slot = best_slot;
            } else {
              float norm_sum = 0.0f;
              for (int c = 0; c < TOPK; ++c) {
                if (s_probs[c] > 0.0f) {
                  s_probs[c] /= f32_sum;
                }
                norm_sum += s_probs[c];
              }
              const float raw_u = a.uniforms[slot * a.uniform_stride + step];
              const float u = fminf(fmaxf(raw_u, 0.0f), MAX_UNIT_UNIFORM);
              const float target = u * norm_sum;
              float cum = 0.0f;
              int picked = best_slot;
              for (int rank = 0; rank < keep_k; ++rank) {
                const int c = s_order[rank];
                const float p = s_probs[c];
                if (p <= 0.0f) {
                  continue;
                }
                picked = c;
                cum += p;
                if (cum > target) {
                  break;
                }
              }
              chosen_slot = picked;
            }
          }
        }
      }
      a.drafts[slot * a.steps + step] = s_ids[chosen_slot];
    }
    prev_choice = __shfl_sync(FULL_MASK, chosen_slot, 0);
    __syncwarp();
    if (a.probs != nullptr && lane < TOPK) {
      a.probs[row * TOPK + lane] = s_probs[lane];
    }
    __syncwarp();
  }
}

struct SparseRejectSlotGpu {
  int32_t row_offset;
  int32_t k_eff;
  int32_t q_width;
  int32_t top_k;
  float inv_temp;
  float top_p;
  float min_p;
  float bonus_uniform;
  uint32_t drafts[MAX_SEL_STEPS];
  float accept_uniforms[MAX_SEL_STEPS];
  uint32_t q_ids[MAX_SEL_STEPS * TOPK];
  float q_probs[MAX_SEL_STEPS * TOPK];
};

struct SparseRejectMultiArgs {
  const float *top_vals;
  const uint32_t *top_ids;
  const SparseRejectSlotGpu *slots;
  uint32_t *out_words;
  int32_t n_slots;
  int32_t total_rows;
};

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32_reject(float v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, off);
  }
  return v;
}

__global__ void __launch_bounds__(WARP) sparse_topk_reject_multi_kernel(const SparseRejectMultiArgs a) {
  __shared__ double p_w[SPARSE_TOPK];
  __shared__ uint32_t res_tok[SPARSE_TOPK];
  __shared__ double res_w[SPARSE_TOPK];
  __shared__ float bonus_p[SPARSE_TOPK];

  const int lane = threadIdx.x;
  const int slot_idx = blockIdx.x;
  const SparseRejectSlotGpu &s = a.slots[slot_idx];
  uint32_t *out = a.out_words + slot_idx * REJECT_OUT_WORDS;
  const int k_eff = s.k_eff;
  if (k_eff < 0 || k_eff > MAX_SEL_STEPS || s.row_offset < 0 || s.row_offset + k_eff >= a.total_rows) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
    }
    return;
  }
  const int row_k = max(1, s.top_k > 0 ? min(static_cast<int>(s.top_k), SPARSE_TOPK) : SPARSE_TOPK);
  const double inv_t = static_cast<double>(s.inv_temp);
  if (!(inv_t > 0.0) || !isfinite(inv_t)) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
    }
    return;
  }
  const bool use_top_p = s.top_p > 0.0f && s.top_p < 1.0f;
  const bool use_min_p = s.min_p > 0.0f && s.min_p < 1.0f;

  for (int t = 0; t < k_eff; ++t) {
    const float *vals = a.top_vals + static_cast<size_t>(s.row_offset + t) * SPARSE_TOPK;
    const uint32_t *ids = a.top_ids + static_cast<size_t>(s.row_offset + t) * SPARSE_TOPK;
    const float v0 = vals[0];
    if (!isfinite(v0)) {
      if (lane == 0) {
        out[0] = REJECT_STATUS_ERR;
        out[1] = 0u;
        out[2] = 0u;
      }
      return;
    }
    const double max_s = static_cast<double>(v0) * inv_t;
    double my_sum = 0.0;
    for (int i = lane; i < row_k; i += WARP) {
      const float v = vals[i];
      double w = 0.0;
      if (isfinite(v)) {
        const double e = exp(static_cast<double>(v) * inv_t - max_s);
        if (isfinite(e) && e > 0.0) {
          w = e;
        }
      }
      p_w[i] = w;
      my_sum += w;
    }
    const double topk_sum = warp_sum_f64(my_sum);
    if (!(topk_sum > 0.0) || !isfinite(topk_sum)) {
      if (lane == 0) {
        out[0] = REJECT_STATUS_ERR;
        out[1] = 0u;
        out[2] = 0u;
      }
      return;
    }
    __syncwarp();
    if (use_top_p && lane == 0) {
      const double cutoff = static_cast<double>(s.top_p) * topk_sum;
      double cum = 0.0;
      for (int i = 0; i < row_k; ++i) {
        if (i > 0 && cum >= cutoff) {
          p_w[i] = 0.0;
        } else {
          cum += p_w[i];
        }
      }
    }
    __syncwarp();
    if (use_min_p) {
      const double floor = p_w[0] * static_cast<double>(s.min_p);
      for (int i = lane; i < row_k; i += WARP) {
        if (i > 0 && p_w[i] <= floor) {
          p_w[i] = 0.0;
        }
      }
    }
    __syncwarp();
    double my_tot = 0.0;
    for (int i = lane; i < row_k; i += WARP) {
      double w = p_w[i];
      if (!(w > 0.0 && isfinite(w))) {
        w = 0.0;
        p_w[i] = 0.0;
      }
      my_tot += w;
    }
    const double total = warp_sum_f64(my_tot);
    if (!(total > 0.0) || !isfinite(total)) {
      if (lane == 0) {
        out[0] = REJECT_STATUS_ERR;
        out[1] = 0u;
        out[2] = 0u;
      }
      return;
    }
    const uint32_t draft = s.drafts[t];
    double my_p_draft = 0.0;
    for (int i = lane; i < row_k; i += WARP) {
      const double p = p_w[i] / total;
      p_w[i] = p;
      if (ids[i] == draft && p > 0.0) {
        my_p_draft = p;
      }
    }
    const double p_draft = warp_sum_f64(my_p_draft);

    double q_sum = 1.0;
    double q_draft = 1.0;
    if (s.q_width > 0) {
      const int q_base = t * TOPK;
      double my_q = 0.0;
      double my_d = 0.0;
      if (lane < s.q_width) {
        const double pv = static_cast<double>(fmaxf(s.q_probs[q_base + lane], 0.0f));
        my_q = pv;
        if (s.q_ids[q_base + lane] == draft) {
          my_d = pv;
        }
      }
      q_sum = warp_sum_f64(my_q);
      const double d_sum = warp_sum_f64(my_d);
      q_draft = q_sum > 0.0 ? (d_sum / q_sum) : 0.0;
    }

    const double accept_prob = q_draft > 0.0 ? fmin(1.0, p_draft / q_draft) : 0.0;
    const double u_acc = static_cast<double>(fminf(fmaxf(s.accept_uniforms[t], 0.0f), MAX_UNIT_UNIFORM));
    if (u_acc < accept_prob) {
      continue;
    }

    // Compute residual weights in parallel across 32 lanes, then compact/sort active entries on lane 0.
    for (int i = lane; i < row_k; i += WARP) {
      const double p_tok = p_w[i];
      double w = 0.0;
      if (p_tok > 0.0) {
        const uint32_t tok = ids[i];
        double q_tok = 0.0;
        if (s.q_width > 0) {
          if (q_sum > 0.0) {
            const int q_base = t * TOPK;
            double raw = 0.0;
            for (int j = 0; j < s.q_width; ++j) {
              if (s.q_ids[q_base + j] == tok) {
                raw += static_cast<double>(fmaxf(s.q_probs[q_base + j], 0.0f));
              }
            }
            q_tok = raw / q_sum;
          }
        } else if (tok == draft) {
          q_tok = 1.0;
        }
        const double diff = fmax(0.0, p_tok - q_tok);
        if (diff > 0.0 && isfinite(diff)) {
          w = diff;
        }
      }
      res_w[i] = w;
    }
    __syncwarp();
    if (lane == 0) {
      int n_res = 0;
      for (int i = 0; i < row_k; ++i) {
        const double w = res_w[i];
        if (w > 0.0) {
          res_tok[n_res] = ids[i];
          res_w[n_res] = w;
          ++n_res;
        }
      }
      if (n_res == 0) {
        for (int i = 0; i < row_k; ++i) {
          if (p_w[i] > 0.0) {
            res_tok[n_res] = ids[i];
            res_w[n_res] = p_w[i];
            ++n_res;
          }
        }
      }
      for (int i = 1; i < n_res; ++i) {
        const uint32_t kt = res_tok[i];
        const double kw = res_w[i];
        int j = i - 1;
        while (j >= 0 && res_tok[j] > kt) {
          res_tok[j + 1] = res_tok[j];
          res_w[j + 1] = res_w[j];
          --j;
        }
        res_tok[j + 1] = kt;
        res_w[j + 1] = kw;
      }
      double res_sum = 0.0;
      for (int i = 0; i < n_res; ++i) {
        res_sum += res_w[i];
      }
      const double target =
          static_cast<double>(fminf(fmaxf(s.bonus_uniform, 0.0f), MAX_UNIT_UNIFORM)) * res_sum;
      double cum = 0.0;
      uint32_t picked = res_tok[0];
      for (int i = 0; i < n_res; ++i) {
        picked = res_tok[i];
        cum += res_w[i];
        if (cum > target) {
          break;
        }
      }
      out[0] = REJECT_STATUS_OK;
      out[1] = static_cast<uint32_t>(t);
      out[2] = picked;
    }
    return;
  }

  const float *b_vals = a.top_vals + static_cast<size_t>(s.row_offset + k_eff) * SPARSE_TOPK;
  const uint32_t *b_ids = a.top_ids + static_cast<size_t>(s.row_offset + k_eff) * SPARSE_TOPK;
  const float b0 = b_vals[0];
  if (!isfinite(b0)) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
    }
    return;
  }
  if (row_k == 1) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_OK;
      out[1] = static_cast<uint32_t>(k_eff);
      out[2] = b_ids[0];
    }
    return;
  }
  const float scaled_max = b0 * s.inv_temp;
  if (!isfinite(scaled_max)) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
    }
    return;
  }
  float my_denom = 0.0f;
  for (int i = lane; i < row_k; i += WARP) {
    const float v = b_vals[i];
    const float p = isfinite(v) ? expf(v * s.inv_temp - scaled_max) : 0.0f;
    bonus_p[i] = p;
    my_denom += p;
  }
  const float denom = warp_sum_f32_reject(my_denom);
  if (!(denom > 0.0f) || !isfinite(denom)) {
    if (lane == 0) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
    }
    return;
  }
  float my_prob_sum = 0.0f;
  for (int i = lane; i < row_k; i += WARP) {
    const float p = bonus_p[i] / denom;
    bonus_p[i] = p;
    my_prob_sum += p;
  }
  const float prob_sum = warp_sum_f32_reject(my_prob_sum);
  __syncwarp();
  if (lane == 0) {
    int retained = row_k;
    if (use_top_p) {
      const float cutoff = s.top_p * prob_sum;
      float nucleus = 0.0f;
      for (int i = 0; i < row_k; ++i) {
        if (nucleus >= cutoff && i > 0) {
          retained = i;
          break;
        }
        nucleus += bonus_p[i];
      }
    }
    const float min_prob = use_min_p ? (bonus_p[0] * s.min_p) : -1.0f;
    float total = 0.0f;
    for (int i = 0; i < retained; ++i) {
      if (!use_min_p || bonus_p[i] > min_prob) {
        total += bonus_p[i];
      }
    }
    if (!(total > 0.0f) || !isfinite(total)) {
      out[0] = REJECT_STATUS_ERR;
      out[1] = 0u;
      out[2] = 0u;
      return;
    }
    const float target = fminf(fmaxf(s.bonus_uniform, 0.0f), MAX_UNIT_UNIFORM) * total;
    float cum = 0.0f;
    uint32_t picked = b_ids[0];
    for (int i = 0; i < retained; ++i) {
      const float p = bonus_p[i];
      if (p <= 0.0f || (use_min_p && p <= min_prob)) {
        continue;
      }
      picked = b_ids[i];
      cum += p;
      if (cum > target) {
        break;
      }
    }
    out[0] = REJECT_STATUS_OK;
    out[1] = static_cast<uint32_t>(k_eff);
    out[2] = picked;
  }
}

struct PackSampledOutArgs {
  const uint32_t *drafts;
  const uint32_t *ids;
  const float *probs;
  uint32_t *packed;
  int32_t drafts_elems;
  int32_t cand_elems;
};

__global__ void __launch_bounds__(KEY_THREADS) pack_sampled_drafter_out_kernel(const PackSampledOutArgs a) {
  const int idx = blockIdx.x * KEY_THREADS + threadIdx.x;
  const int total = a.drafts_elems + 2 * a.cand_elems;
  if (idx >= total) {
    return;
  }
  uint32_t val;
  if (idx < a.drafts_elems) {
    val = a.drafts[idx];
  } else if (idx < a.drafts_elems + a.cand_elems) {
    val = a.ids[idx - a.drafts_elems];
  } else {
    val = __float_as_uint(a.probs[idx - a.drafts_elems - a.cand_elems]);
  }
  a.packed[idx] = val;
}

} // namespace

extern "C" int32_t mistralrs_glm5_drafter_select_shard_topk16_pack(const ShardTopkPackArgs *a, int64_t stream) {
  if (a->rows < 1 || a->rows > MAX_TOPK_ROWS || a->local_vocab < TOPK || a->world < 1 || a->world > MAX_WORLD ||
      a->rank < 0 || a->rank >= a->world || a->chunks != (a->local_vocab + TK_CHUNK - 1) / TK_CHUNK) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  topk_shard_partial_kernel<<<dim3(a->chunks, a->rows), TK_THREADS, 0, st>>>(*a);
  topk_shard_merge_pack_kernel<<<a->rows, TK_THREADS, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_shard_topk16_merge(const ShardTopkMergeArgs *a, int64_t stream) {
  if (a->rows < 1 || a->rows > MAX_TOPK_ROWS || a->world < 1 || a->world > MAX_WORLD) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  topk_shard_merge_kernel<<<a->rows, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_walk_steps(const SelectorStepsArgs *a, int64_t stream) {
  if (a->steps < 1 || a->steps > MAX_SEL_STEPS || a->vocab == 0u) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  selector_lattice_steps_kernel<<<a->steps, SEL_THREADS, 0, st>>>(*a);
  selector_walk_steps_kernel<<<1, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_pack_u64_keys_f32(const KeyPackArgs *a, int64_t stream) {
  if (a->rows < 1 || a->world < 1 || a->world > MAX_WORLD || a->rank < 0 || a->rank >= a->world) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total = a->world * a->rows;
  const int blocks = (total + KEY_THREADS - 1) / KEY_THREADS;
  pack_u64_keys_f32_kernel<<<blocks, KEY_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_unpack_u64_keys_u32(const KeyUnpackArgs *a, int64_t stream) {
  if (a->total < 1) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int blocks = (a->total + KEY_THREADS - 1) / KEY_THREADS;
  unpack_u64_keys_u32_kernel<<<blocks, KEY_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_shard_topk128_pack(const ShardTopkPackArgs *a, int64_t stream) {
  if (a->rows < 1 || a->rows > MAX_SPARSE_TOPK_ROWS || a->local_vocab < 1 || a->world < 1 || a->world > MAX_WORLD ||
      a->rank < 0 || a->rank >= a->world || a->chunks != (a->local_vocab + TK_CHUNK - 1) / TK_CHUNK) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  topk128_shard_partial_kernel<<<dim3(a->chunks, a->rows), TK_THREADS, 0, st>>>(*a);
  topk128_shard_merge_pack_kernel<<<a->rows, TK_THREADS, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_shard_topk128_merge(const ShardTopkMergeArgs *a, int64_t stream) {
  if (a->rows < 1 || a->rows > MAX_SPARSE_TOPK_ROWS || a->world < 1 || a->world > MAX_WORLD) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  topk128_shard_merge_kernel<<<a->rows, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_walk_multi_greedy(const SelectorMultiArgs *a, int64_t stream) {
  if (a->slots < 1 || a->slots > MAX_MULTI_SLOTS || a->steps < 1 || a->steps > MAX_SEL_STEPS || a->vocab == 0u) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  selector_lattice_multi_kernel<<<dim3(a->steps, a->slots), SEL_THREADS, 0, st>>>(*a);
  selector_walk_greedy_multi_kernel<<<a->slots, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_walk_multi_sampled(const SelectorMultiArgs *a, int64_t stream) {
  if (a->slots < 1 || a->slots > MAX_MULTI_SLOTS || a->steps < 1 || a->steps > MAX_SEL_STEPS || a->vocab == 0u ||
      a->uniform_stride < a->steps) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  selector_lattice_multi_kernel<<<dim3(a->steps, a->slots), SEL_THREADS, 0, st>>>(*a);
  selector_walk_sampled_multi_kernel<<<a->slots, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_pack_sampled_out(const PackSampledOutArgs *a, int64_t stream) {
  if (a->drafts_elems < 1 || a->cand_elems < 1) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total = a->drafts_elems + 2 * a->cand_elems;
  const int blocks = (total + KEY_THREADS - 1) / KEY_THREADS;
  pack_sampled_drafter_out_kernel<<<blocks, KEY_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_glm5_drafter_select_sparse_topk_reject_multi(const SparseRejectMultiArgs *a,
                                                                          int64_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->total_rows < 1 || a->total_rows > MAX_SPARSE_TOPK_ROWS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  sparse_topk_reject_multi_kernel<<<a->n_slots, WARP, 0, st>>>(*a);
  return static_cast<int32_t>(cudaGetLastError());
}
