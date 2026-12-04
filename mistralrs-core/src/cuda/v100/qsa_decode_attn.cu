// QSA sparse attention on SM70 for decode and per-query prompt rows: a warp takes one selected 4-key block at a time
// and all q heads of its CTA share those K/V reads; split ranges merge in a fixed order, so results are reproducible.

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <mutex>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "int8_kv_reader.cuh"

// Same layouts as Q4Tokens and Q4Paged in qwen4_exp.cu; both arrive by value from Rust.
struct V100QsaTokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct V100QsaPaged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int HEAD_DIM = 256;
constexpr int LANE_DIMS = HEAD_DIM / WARP;
// Keys per selected block (the indexer's compress ratio); the block size keeps a block's keys on one page.
constexpr int KEYS = 4;
// Paged keys are [blocks, kv_heads, 256 / 8, block_size, 8]: 16-byte runs of dims per key.
constexpr int K_SPLIT = 8;
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * WARP;
// Heads per CTA; a bigger KV group splits into slices that each reread the K/V.
constexpr int MAX_HPW = 6;
// Selected blocks resolved to pages per pass through shared memory.
constexpr int SLOT_CAP = 1024;
// Two resident CTAs on each of a V100's 80 SMs.
constexpr int TARGET_CTAS = 160;
constexpr int MAX_SPLITS = 256;
// Caps default split-K to keep partial acc L2-resident and reduce within one warp.
constexpr int DEFAULT_MAX_SPLITS = 64;
constexpr int FUSED_MAX_SPLITS = 16;
constexpr int FUSED_MAX_CTAS = 80;
constexpr int FUSED_MAX_GROUPS = FUSED_MAX_CTAS / 2;
// 32 u32s = 128B cacheline per group avoids false sharing across co-resident split groups.
constexpr int FUSED_BARRIER_STRIDE = 32;
constexpr int FUSED_SINGLE_SPLIT_GROUPS = 32;
constexpr int FUSED_MAX_DEVICES = 16;
constexpr int FUSED_MAX_STREAM_SLOTS = 16;
constexpr int REDUCE_DIMS = 32;
constexpr int REDUCE_LANES = 4;
constexpr int REDUCE_THREADS = REDUCE_DIMS * REDUCE_LANES;

static_assert(HEAD_DIM / K_SPLIT == WARP && LANE_DIMS == K_SPLIT,
              "each lane owns one 16-byte key run");
static_assert(HEAD_DIM % REDUCE_DIMS == 0, "reduce tiles cover the head");
static_assert(REDUCE_DIMS == WARP, "one warp covers one reduce dim tile");
static_assert(DEFAULT_MAX_SPLITS == 2 * WARP, "warp 0 covers default splits in two float2 loads");

struct AttnParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  V100QsaTokens tokens;
  V100QsaPaged paged;
  const int *selected;
  const int *n_selected;
  void *out;
  float *part_acc;
  float *part_ml;
  const void *gate;
  int64_t gate_row_stride;
  int64_t gate_head_stride;
  int topk;
  int n_q_heads;
  int n_kv_heads;
  int group;
  int slices;
  float scale;
};

struct DecodeReduceParams {
  const float *part_acc;
  const float *part_ml;
  void *out;
  const void *gate;
  int64_t gate_row_stride;
  int64_t gate_head_stride;
  V100QsaTokens tokens;
  V100QsaPaged paged;
  const int *n_selected;
  const int32_t *n_pools;
  const int32_t *tail_live;
  int slot_stride;
  int n_q_heads;
  int splits;
};

template <typename T> struct Pages {
  const T *k;
  const T *v;
  size_t block_size;
};

template <int HPW> union AttnSmem {
  struct {
    int head[SLOT_CAP];
    int off_live[SLOT_CAP];
  } slots;
  struct {
    float acc[WARPS][HPW][HEAD_DIM];
    float m[WARPS][HPW];
    float s[WARPS][HPW];
  } merge;
  struct {
    float weight[FUSED_MAX_SPLITS];
    float inv_total;
  } red;
};

// w[j]: dims 8 * lane .. 8 * lane + 7 of key j, in both cache layouts.
struct KRegs {
  uint4 w[KEYS];
};

template <bool FI> struct VRegs;

// [blocks, kv_heads, 256, block_size]: w[x] holds keys 0..3 of dim 32 * x + lane, the earlier key in the low half.
template <> struct VRegs<false> {
  uint2 w[LANE_DIMS];
};

// [blocks, kv_heads, block_size, 256]: w[j] holds dims 8 * lane .. 8 * lane + 7 of key j.
template <> struct VRegs<true> {
  uint4 w[KEYS];
};

template <bool FI> __device__ __forceinline__ int acc_dim(int x, int lane) {
  return FI ? lane * LANE_DIMS + x : x * WARP + lane;
}

template <typename T> __device__ __forceinline__ float2 to_float2(uint32_t w);

template <> __device__ __forceinline__ float2 to_float2<__half>(uint32_t w) {
  return make_float2(
      __half2float(__ushort_as_half((unsigned short)(w & 0xffffu))),
      __half2float(__ushort_as_half((unsigned short)(w >> 16))));
}

template <>
__device__ __forceinline__ float2 to_float2<__nv_bfloat16>(uint32_t w) {
  return make_float2(__uint_as_float(w << 16),
                     __uint_as_float(w & 0xffff0000u));
}

template <typename T>
__device__ __forceinline__ void to_float8(const uint4 &w, float *f) {
  const float2 a = to_float2<T>(w.x);
  const float2 b = to_float2<T>(w.y);
  const float2 c = to_float2<T>(w.z);
  const float2 d = to_float2<T>(w.w);
  f[0] = a.x;
  f[1] = a.y;
  f[2] = b.x;
  f[3] = b.y;
  f[4] = c.x;
  f[5] = c.y;
  f[6] = d.x;
  f[7] = d.y;
}

template <typename T> __device__ __forceinline__ T from_float(float v);

template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// Bit-exact match to qsa_gate_mul_kernel for f16.
template <typename T>
__device__ __forceinline__ T apply_optional_gate(float y_f32, const void *gate,
                                                 int64_t gate_row_stride,
                                                 int64_t gate_head_stride,
                                                 int token, int head, int d);

template <>
__device__ __forceinline__ __half apply_optional_gate<__half>(
    float y_f32, const void *gate, int64_t gate_row_stride,
    int64_t gate_head_stride, int token, int head, int d) {
  const __half yh = __float2half_rn(y_f32);
  if (gate == nullptr) {
    return yh;
  }
  const __half *gp = static_cast<const __half *>(gate);
  const float gf = __half2float(
      __ldg(gp + static_cast<int64_t>(token) * gate_row_stride +
            static_cast<int64_t>(head) * gate_head_stride + d));
  const __half gh = __float2half_rn(1.0f / (1.0f + expf(-gf)));
  return __hmul(yh, gh);
}

template <>
__device__ __forceinline__ __nv_bfloat16 apply_optional_gate<__nv_bfloat16>(
    float y_f32, const void *gate, int64_t gate_row_stride,
    int64_t gate_head_stride, int token, int head, int d) {
  const __nv_bfloat16 yb = __float2bfloat16_rn(y_f32);
  if (gate == nullptr) {
    return yb;
  }
  const __nv_bfloat16 *gp = static_cast<const __nv_bfloat16 *>(gate);
  const float gf = __bfloat162float(
      gp[static_cast<int64_t>(token) * gate_row_stride +
         static_cast<int64_t>(head) * gate_head_stride + d]);
  return __float2bfloat16_rn(__bfloat162float(yb) *
                             (1.0f / (1.0f + expf(-gf))));
}

// Absolute kv position of flattened token t, or -1 for padding.
__device__ __forceinline__ int token_pos(const V100QsaTokens &l,
                                         const V100QsaPaged &pg, int t,
                                         int &seq) {
  seq = l.tok_seq ? l.tok_seq[t] : t / l.q_len;
  if (seq < 0) {
    return -1;
  }
  const int len = l.seq_len ? l.seq_len[seq] : l.q_len;
  const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
  return (int)pg.kv_lens[seq] - len + local;
}

struct FusedBarrierEntry {
  cudaStream_t stream;
  uint32_t *buf;
  bool used;
};

struct FusedBarrierPool {
  std::mutex mu;
  FusedBarrierEntry entries[FUSED_MAX_DEVICES][FUSED_MAX_STREAM_SLOTS];
};

FusedBarrierPool &fused_decode_barrier_pool() {
  static FusedBarrierPool pool{};
  return pool;
}

uint32_t *get_fused_decode_barrier(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= FUSED_MAX_DEVICES) {
    return nullptr;
  }
  FusedBarrierPool &pool = fused_decode_barrier_pool();
  std::lock_guard<std::mutex> lock(pool.mu);
  int free_slot = -1;
  for (int i = 0; i < FUSED_MAX_STREAM_SLOTS; ++i) {
    if (pool.entries[dev][i].used && pool.entries[dev][i].stream == s) {
      return pool.entries[dev][i].buf;
    }
    if (!pool.entries[dev][i].used && free_slot < 0) {
      free_slot = i;
    }
  }
  if (free_slot < 0) {
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  uint32_t *buf = nullptr;
  const size_t bytes =
      static_cast<size_t>(FUSED_MAX_GROUPS) * FUSED_BARRIER_STRIDE * sizeof(uint32_t);
  if (cudaMalloc(reinterpret_cast<void **>(&buf), bytes) != cudaSuccess) {
    return nullptr;
  }
  if (cudaMemset(buf, 0, bytes) != cudaSuccess) {
    cudaFree(buf);
    return nullptr;
  }
  pool.entries[dev][free_slot] = FusedBarrierEntry{s, buf, true};
  return buf;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t *addr) {
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t *addr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t *addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ float ld_cg_f32(const float *addr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ float2 ld_cg_f32x2(const float2 *addr) {
  float2 val;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(val.x), "=f"(val.y) : "l"(addr));
  return val;
}

__device__ __forceinline__ void st_cg_f32(float *addr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(addr), "f"(val));
}

__device__ __forceinline__ int decode_fused_active_splits(int splits, int n_groups) {
  if (splits <= 1 || n_groups <= FUSED_SINGLE_SPLIT_GROUPS) {
    return 1;
  }
  const int want = (n_groups + WARPS - 1) / WARPS;
  const int active = want < splits ? want : splits;
  return active < 1 ? 1 : active;
}

__device__ __forceinline__ int decode_active_splits(int splits, int n_groups) {
  const int want = (n_groups + WARPS - 1) / WARPS;
  const int active = want < splits ? want : splits;
  return active < 1 ? 1 : active;
}

__device__ __forceinline__ int decode_token_groups(
    const V100QsaTokens &l, const V100QsaPaged &pg, const int *n_selected, int t,
    int &seq, int &pos, int &n_sel, int &tail_start) {
  pos = token_pos(l, pg, t, seq);
  if (pos < 0) {
    n_sel = 0;
    tail_start = 0;
    return 0;
  }
  tail_start = (pos + 1) / KEYS * KEYS;
  n_sel = (n_selected != nullptr) ? n_selected[t] : ((pos + 1) / KEYS);
  return n_sel + (pos + 1 > tail_start ? 1 : 0);
}

template <bool FI, bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_k(const Pages<T> &pg, size_t head, int off,
                                       int lane, KRegs &k) {
  if constexpr (PACKED_INT8) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      k.w[j] = mistralrs_qsa_i8g64::load_vec(
          mistralrs_qsa_i8g64::row(pg.k, head, off + j), lane * LANE_DIMS);
    }
    return;
  }
  const T *base =
      FI ? pg.k + (head * pg.block_size + off) * HEAD_DIM + lane * LANE_DIMS
         : pg.k + ((head * (HEAD_DIM / K_SPLIT) + lane) * pg.block_size + off) *
                      K_SPLIT;
  const size_t step = FI ? HEAD_DIM : K_SPLIT;
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    k.w[j] = __ldg(reinterpret_cast<const uint4 *>(base + j * step));
  }
}

template <bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_v(const Pages<T> &pg, size_t head, int off,
                                       int lane, VRegs<false> &v) {
  const T *base = pg.v + (head * HEAD_DIM + lane) * pg.block_size + off;
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    v.w[x] = __ldg(
        reinterpret_cast<const uint2 *>(base + x * WARP * pg.block_size));
  }
}

template <bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_v(const Pages<T> &pg, size_t head, int off,
                                       int lane, VRegs<true> &v) {
  if constexpr (PACKED_INT8) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      v.w[j] = mistralrs_qsa_i8g64::load_vec(
          mistralrs_qsa_i8g64::row(pg.v, head, off + j), lane * LANE_DIMS);
    }
    return;
  }
  const T *base =
      pg.v + (head * pg.block_size + off) * HEAD_DIM + lane * LANE_DIMS;
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    v.w[j] = __ldg(reinterpret_cast<const uint4 *>(base + j * HEAD_DIM));
  }
}

// Slots past a tail block's live keys may hold anything, NaN included; 0 * NaN would poison the sums.
__device__ __forceinline__ void mask_dead_keys(VRegs<false> &v, int live) {
  const uint32_t lo = live > 1 ? 0xffffffffu : 0x0000ffffu;
  const uint32_t hi = live > 3 ? 0xffffffffu : live > 2 ? 0x0000ffffu : 0u;
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    v.w[x].x &= lo;
    v.w[x].y &= hi;
  }
}

__device__ __forceinline__ void mask_dead_keys(VRegs<true> &v, int live) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j >= live) {
      v.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <typename T, int HPW>
__device__ __forceinline__ void accumulate_v(const VRegs<false> &v,
                                             float (&pw)[KEYS][HPW],
                                             float (&acc)[HPW][LANE_DIMS]) {
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    const float2 a = to_float2<T>(v.w[x].x);
    const float2 b = to_float2<T>(v.w[x].y);
    const float vk[KEYS] = {a.x, a.y, b.x, b.y};
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      float r = acc[h][x];
#pragma unroll
      for (int j = 0; j < KEYS; ++j) {
        r = fmaf(pw[j][h], vk[j], r);
      }
      acc[h][x] = r;
    }
  }
}

template <typename T, int HPW>
__device__ __forceinline__ void accumulate_v(const VRegs<true> &v,
                                             float (&pw)[KEYS][HPW],
                                             float (&acc)[HPW][LANE_DIMS]) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    float vf[LANE_DIMS];
    to_float8<T>(v.w[j], vf);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] = fmaf(pw[j][h], vf[x], acc[h][x]);
      }
    }
  }
}

template <typename T, int HPW, bool FI>
__device__ __forceinline__ void attend(const KRegs &k, VRegs<FI> &v, int live,
                                       float (&qv)[HPW][LANE_DIMS],
                                       float (&acc)[HPW][LANE_DIMS],
                                       float (&m)[HPW], float (&s)[HPW]) {
  float dot[KEYS][HPW];
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    float kf[LANE_DIMS];
    to_float8<T>(k.w[j], kf);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      float d = 0.0f;
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        d = fmaf(qv[h][x], kf[x], d);
      }
      dot[j][h] = d;
    }
  }
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
#pragma unroll
      for (int h = 0; h < HPW; ++h) {
        dot[j][h] += __shfl_xor_sync(FULL_MASK, dot[j][h], o);
      }
    }
  }
  // Butterfly sums are bitwise equal in every lane, so the softmax state and this branch stay warp-uniform.
  float mx[HPW];
  bool grow = false;
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    float top = m[h];
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      if (j < live) {
        top = fmaxf(top, dot[j][h]);
      }
    }
    mx[h] = top;
    grow = grow || top > m[h];
  }
  if (grow) {
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      const float c = mx[h] > m[h] ? __expf(m[h] - mx[h]) : 1.0f;
      s[h] *= c;
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] *= c;
      }
      m[h] = mx[h];
    }
  }
  float pw[KEYS][HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      pw[j][h] = j < live ? __expf(dot[j][h] - m[h]) : 0.0f;
      sum += pw[j][h];
    }
    s[h] += sum;
  }
  if (live < KEYS) {
    mask_dead_keys(v, live);
  }
  accumulate_v<T, HPW>(v, pw, acc);
}

// Grid (tokens, kv_heads * slices, splits): split z takes a contiguous run of the query's blocks, tail block last.
template <typename T, int HPW, bool FI, bool PACKED_INT8 = false,
          bool SINGLE_SPLIT = false>
__global__ void __launch_bounds__(THREADS) qsa_attn_kernel(const AttnParams p) {
  static_assert(!PACKED_INT8 || FI, "I8G64 vectors use contiguous head dimensions");
  __shared__ AttnSmem<HPW> sm;
  const Pages<T> pages{static_cast<const T *>(p.k_cache),
                       static_cast<const T *>(p.v_cache),
                       (size_t)p.paged.block_size};
  const int t = blockIdx.x;
  const int g = blockIdx.y / p.slices;
  const int h0 = (blockIdx.y % p.slices) * HPW;
  const int n_heads = min(HPW, p.group - h0);
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const size_t row0 = (size_t)t * p.n_q_heads + g * p.group + h0;

  int seq;
  int pos;
  int n_sel;
  int tail_start;
  const int n_groups = decode_token_groups(p.tokens, p.paged, p.n_selected, t,
                                           seq, pos, n_sel, tail_start);
  int g_begin = 0;
  int g_end = n_groups;
  if constexpr (!SINGLE_SPLIT) {
    const int split = blockIdx.z;
    const int splits = gridDim.z;
    const int active_splits = decode_active_splits(splits, n_groups);
    if (split >= active_splits) {
      return;
    }
    g_begin = (int)((long long)n_groups * split / active_splits);
    g_end = (int)((long long)n_groups * (split + 1) / active_splits);
  }

  if (g_begin >= g_end) {
    for (int h = 0; h < n_heads; ++h) {
      const size_t row = row0 + h;
      if constexpr (SINGLE_SPLIT) {
        T *out = static_cast<T *>(p.out);
        for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
          out[row * HEAD_DIM + d] = from_float<T>(0.0f);
        }
      } else if (threadIdx.x == 0) {
        const int split = blockIdx.z;
        const int splits = gridDim.z;
        p.part_ml[(row * splits + split) * 2] = -FLT_MAX;
        p.part_ml[(row * splits + split) * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  // Padded heads of the last slice keep q = 0 and are never written.
  float qv[HPW][LANE_DIMS];
  const T *q = static_cast<const T *>(p.q);
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    if (h < n_heads) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(
          q + (row0 + h) * HEAD_DIM + lane * LANE_DIMS);
      to_float8<T>(raw, qv[h]);
    } else {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        qv[h][x] = 0.0f;
      }
    }
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      qv[h][x] *= p.scale;
    }
  }

  float acc[HPW][LANE_DIMS];
  float m[HPW];
  float s[HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    m[h] = -FLT_MAX;
    s[h] = 0.0f;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      acc[h][x] = 0.0f;
    }
  }

  for (int c_begin = g_begin; c_begin < g_end; c_begin += SLOT_CAP) {
    const int n_chunk = min(SLOT_CAP, g_end - c_begin);
#pragma unroll 4
    for (int i = threadIdx.x; i < n_chunk; i += THREADS) {
      const int gi = c_begin + i;
      const bool full = gi < n_sel;
      const int blk_idx =
          (p.selected != nullptr) ? __ldg(p.selected + (size_t)t * p.topk + gi) : gi;
      const int first = full ? blk_idx * KEYS : tail_start;
      const int live = full ? KEYS : pos + 1 - tail_start;
      const int blk = __ldg(p.paged.block_tables +
                            (size_t)seq * p.paged.max_blocks_per_seq +
                            first / p.paged.block_size);
      sm.slots.head[i] = blk * p.n_kv_heads + g;
      // first is a multiple of KEYS, so the low bits are free for live - 1
      sm.slots.off_live[i] = first % p.paged.block_size + live - 1;
    }
    __syncthreads();
    if (warp < n_chunk) {
      int head = sm.slots.head[warp];
      int ol = sm.slots.off_live[warp];
      KRegs kc;
      load_k<FI, PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, kc);
      for (int i = warp; i < n_chunk; i += WARPS) {
        VRegs<FI> vc;
        load_v<PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, vc);
        const int live = (ol & (KEYS - 1)) + 1;
        KRegs kn = kc;
        if (i + WARPS < n_chunk) {
          head = sm.slots.head[i + WARPS];
          ol = sm.slots.off_live[i + WARPS];
          load_k<FI, PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, kn);
        }
        attend<T, HPW, FI>(kc, vc, live, qv, acc, m, s);
        kc = kn;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int h = 0; h < HPW; ++h) {
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      sm.merge.acc[warp][h][acc_dim<FI>(x, lane)] = acc[h][x];
    }
    if (lane == 0) {
      sm.merge.m[warp][h] = m[h];
      sm.merge.s[warp][h] = s[h];
    }
  }
  __syncthreads();
  for (int h = 0; h < n_heads; ++h) {
    float top = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (sm.merge.s[w][h] > 0.0f) {
        top = fmaxf(top, sm.merge.m[w][h]);
      }
    }
    float wt[WARPS];
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      wt[w] = sm.merge.s[w][h] > 0.0f ? __expf(sm.merge.m[w][h] - top) : 0.0f;
      total = fmaf(sm.merge.s[w][h], wt[w], total);
    }
    const size_t row = row0 + h;
    if constexpr (SINGLE_SPLIT) {
      T *out = static_cast<T *>(p.out);
      const int head = g * p.group + h0 + h;
      for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
          a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
        }
        out[row * HEAD_DIM + d] =
            (total > 0.0f)
                ? apply_optional_gate<T>(a / total, p.gate, p.gate_row_stride,
                                         p.gate_head_stride, t, head, d)
                : from_float<T>(0.0f);
      }
    } else {
      const int split = blockIdx.z;
      const int splits = gridDim.z;
      for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
          a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
        }
        p.part_acc[(row * splits + split) * HEAD_DIM + d] = a;
      }
      if (threadIdx.x == 0) {
        p.part_ml[(row * splits + split) * 2] = top;
        p.part_ml[(row * splits + split) * 2 + 1] = total;
      }
    }
  }
}

// Grid (tokens * q_heads, 256 / REDUCE_DIMS): 4-warp merge with zero-barrier active_splits == 1 fast path.
template <typename T, bool STAGED = false>
__global__ void __launch_bounds__(REDUCE_THREADS)
    qsa_attn_reduce_kernel(const DecodeReduceParams p) {
  __shared__ float weight[MAX_SPLITS];
  __shared__ float lanes[REDUCE_LANES][REDUCE_DIMS];
  __shared__ float sh_inv_total;
  const int row_i = static_cast<int>(blockIdx.x);
  const size_t row = static_cast<size_t>(row_i);
  const int tid = threadIdx.x;
  const int dl = tid & (WARP - 1);
  const int k = tid >> 5;
  const int d = blockIdx.y * REDUCE_DIMS + dl;
  const int token = row_i / p.n_q_heads;
  const int head = row_i - token * p.n_q_heads;

  int n_groups = 0;
  if constexpr (STAGED) {
    const int n_full = max(0, p.n_pools[token]);
    const int t_live = (p.tail_live != nullptr) ? min(max(p.tail_live[token], 0), KEYS - 1) : 0;
    n_groups = min(n_full + (t_live > 0 ? 1 : 0), p.slot_stride);
  } else {
    int seq;
    int pos;
    int n_sel;
    int tail_start;
    n_groups = decode_token_groups(p.tokens, p.paged, p.n_selected, token, seq, pos, n_sel, tail_start);
  }
  const int active_splits = decode_active_splits(p.splits, n_groups);
  const float2 *ml2 = reinterpret_cast<const float2 *>(p.part_ml + row * p.splits * 2);

  if (active_splits == 1) {
    if (k == 0) {
      const float total = ml2[0].y;
      if (total > 0.0f) {
        const float a = p.part_acc[(row * p.splits) * HEAD_DIM + d];
        static_cast<T *>(p.out)[row * HEAD_DIM + d] = apply_optional_gate<T>(
            a / total, p.gate, p.gate_row_stride, p.gate_head_stride, token, head, d);
      } else {
        static_cast<T *>(p.out)[row * HEAD_DIM + d] = from_float<T>(0.0f);
      }
    }
    return;
  }

  if (k == 0) {
    if (active_splits <= DEFAULT_MAX_SPLITS) {
      const int sp0 = dl;
      const int sp1 = dl + WARP;
      const float2 p0 = (sp0 < active_splits) ? ml2[sp0] : make_float2(-FLT_MAX, 0.0f);
      const float2 p1 = (sp1 < active_splits) ? ml2[sp1] : make_float2(-FLT_MAX, 0.0f);
      float top = -FLT_MAX;
      if (p0.y > 0.0f) {
        top = fmaxf(top, p0.x);
      }
      if (p1.y > 0.0f) {
        top = fmaxf(top, p1.x);
      }
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(FULL_MASK, top, off));
      }
      const float w0 = (p0.y > 0.0f) ? __expf(p0.x - top) : 0.0f;
      const float w1 = (p1.y > 0.0f) ? __expf(p1.x - top) : 0.0f;
      if (sp0 < active_splits) {
        weight[sp0] = w0;
      }
      if (sp1 < active_splits) {
        weight[sp1] = w1;
      }
      float total = fmaf(p0.y, w0, p1.y * w1);
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        total += __shfl_xor_sync(FULL_MASK, total, off);
      }
      if (dl == 0) {
        sh_inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
      }
    } else {
      float top = -FLT_MAX;
      for (int sp = dl; sp < active_splits; sp += WARP) {
        const float2 p_ml = ml2[sp];
        if (p_ml.y > 0.0f) {
          top = fmaxf(top, p_ml.x);
        }
      }
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(FULL_MASK, top, off));
      }
      float total = 0.0f;
      for (int sp = dl; sp < active_splits; sp += WARP) {
        const float2 p_ml = ml2[sp];
        const float wt = (p_ml.y > 0.0f) ? __expf(p_ml.x - top) : 0.0f;
        weight[sp] = wt;
        total = fmaf(p_ml.y, wt, total);
      }
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        total += __shfl_xor_sync(FULL_MASK, total, off);
      }
      if (dl == 0) {
        sh_inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
      }
    }
  }
  __syncthreads();

  float a = 0.0f;
  for (int sp = k; sp < active_splits; sp += REDUCE_LANES) {
    const float w = weight[sp];
    if (w > 0.0f) { // empty splits never wrote their acc
      a = fmaf(p.part_acc[(row * p.splits + sp) * HEAD_DIM + d], w, a);
    }
  }
  lanes[k][dl] = a;
  __syncthreads();
  if (k == 0) {
    const float inv = sh_inv_total;
    if (inv > 0.0f) {
      float sum = 0.0f;
#pragma unroll
      for (int kk = 0; kk < REDUCE_LANES; ++kk) {
        sum += lanes[kk][dl];
      }
      static_cast<T *>(p.out)[row * HEAD_DIM + d] = apply_optional_gate<T>(
          sum * inv, p.gate, p.gate_row_stride, p.gate_head_stride, token, head, d);
    } else {
      static_cast<T *>(p.out)[row * HEAD_DIM + d] = from_float<T>(0.0f);
    }
  }
}

DecodeReduceParams make_paged_reduce_params(const AttnParams &p, int splits) {
  DecodeReduceParams rp{};
  rp.part_acc = p.part_acc;
  rp.part_ml = p.part_ml;
  rp.out = p.out;
  rp.gate = p.gate;
  rp.gate_row_stride = p.gate_row_stride;
  rp.gate_head_stride = p.gate_head_stride;
  rp.tokens = p.tokens;
  rp.paged = p.paged;
  rp.n_selected = p.n_selected;
  rp.n_q_heads = p.n_q_heads;
  rp.splits = splits;
  return rp;
}

int heads_per_cta(int group) {
  const int slices = (group + MAX_HPW - 1) / MAX_HPW;
  const int per = (group + slices - 1) / slices;
  return per <= 1 ? 1 : per <= 2 ? 2 : per <= 3 ? 3 : per <= 4 ? 4 : MAX_HPW;
}

int cta_slices(int group) {
  const int hpw = heads_per_cta(group);
  return (group + hpw - 1) / hpw;
}

template <typename T, bool FI, bool PACKED_INT8 = false, bool SINGLE_SPLIT = false>
void launch_attn_split(const AttnParams &p, int hpw, dim3 grid, cudaStream_t s) {
  switch (hpw) {
  case 1:
    qsa_attn_kernel<T, 1, FI, PACKED_INT8, SINGLE_SPLIT><<<grid, THREADS, 0, s>>>(p);
    break;
  case 2:
    qsa_attn_kernel<T, 2, FI, PACKED_INT8, SINGLE_SPLIT><<<grid, THREADS, 0, s>>>(p);
    break;
  case 3:
    qsa_attn_kernel<T, 3, FI, PACKED_INT8, SINGLE_SPLIT><<<grid, THREADS, 0, s>>>(p);
    break;
  case 4:
    qsa_attn_kernel<T, 4, FI, PACKED_INT8, SINGLE_SPLIT><<<grid, THREADS, 0, s>>>(p);
    break;
  default:
    qsa_attn_kernel<T, MAX_HPW, FI, PACKED_INT8, SINGLE_SPLIT><<<grid, THREADS, 0, s>>>(p);
    break;
  }
}

template <typename T, bool FI, bool PACKED_INT8 = false>
void launch_attn(const AttnParams &p, int hpw, dim3 grid, cudaStream_t s) {
  if (grid.z == 1) {
    launch_attn_split<T, FI, PACKED_INT8, true>(p, hpw, grid, s);
  } else {
    launch_attn_split<T, FI, PACKED_INT8, false>(p, hpw, grid, s);
  }
}

template <typename T>
void launch(const AttnParams &p, bool fi, int splits, cudaStream_t s) {
  const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, splits);
  const int hpw = heads_per_cta(p.group);
  if (fi) {
    launch_attn<T, true>(p, hpw, grid, s);
  } else {
    launch_attn<T, false>(p, hpw, grid, s);
  }
  if (splits > 1) {
    const dim3 reduce_grid(p.tokens.n_tokens * p.n_q_heads,
                           HEAD_DIM / REDUCE_DIMS);
    const DecodeReduceParams rp = make_paged_reduce_params(p, splits);
    qsa_attn_reduce_kernel<T, false><<<reduce_grid, REDUCE_THREADS, 0, s>>>(rp);
  }
}

// Single-kernel co-resident decode attention + L2 barrier + gated reduce for short-ctx (<= 80 CTAs).
template <typename T, int HPW, bool FI, bool PACKED_INT8 = false>
__global__ void __launch_bounds__(THREADS)
    qsa_attn_fused_kernel(const AttnParams p, uint32_t *barrier) {
  static_assert(!PACKED_INT8 || FI, "I8G64 vectors use contiguous head dimensions");
  __shared__ AttnSmem<HPW> sm;
  __shared__ uint32_t sh_ep;
  const Pages<T> pages{static_cast<const T *>(p.k_cache),
                       static_cast<const T *>(p.v_cache),
                       static_cast<size_t>(p.paged.block_size)};
  const int t = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y) / p.slices;
  const int h0 = (static_cast<int>(blockIdx.y) % p.slices) * HPW;
  const int n_heads = min(HPW, p.group - h0);
  const int split = static_cast<int>(blockIdx.z);
  const int splits = static_cast<int>(gridDim.z);
  const int warp = static_cast<int>(threadIdx.x) / WARP;
  const int lane = static_cast<int>(threadIdx.x) % WARP;
  const size_t row0 = static_cast<size_t>(t) * p.n_q_heads + g * p.group + h0;

  int seq;
  int pos;
  int n_sel;
  int tail_start;
  const int n_groups = decode_token_groups(p.tokens, p.paged, p.n_selected, t,
                                           seq, pos, n_sel, tail_start);
  const int active_splits = decode_fused_active_splits(splits, n_groups);
  if (split >= active_splits) {
    return;
  }
  const bool direct_out = (active_splits == 1);
  const int group_id = t * (p.n_kv_heads * p.slices) + static_cast<int>(blockIdx.y);
  uint32_t ep = 0u;
  if (!direct_out) {
    if (threadIdx.x == 0) {
      sh_ep = ld_acquire_gpu_u32(barrier + group_id * FUSED_BARRIER_STRIDE + 2);
    }
    __syncthreads();
    ep = sh_ep;
  }

  const int g_begin = direct_out ? 0 : static_cast<int>(static_cast<long long>(n_groups) * split / active_splits);
  const int g_end = direct_out ? n_groups : static_cast<int>(static_cast<long long>(n_groups) * (split + 1) / active_splits);

  if (g_begin >= g_end) {
    for (int h = 0; h < n_heads; ++h) {
      const size_t row = row0 + h;
      if (direct_out) {
        T *out = static_cast<T *>(p.out);
        for (int d = static_cast<int>(threadIdx.x); d < HEAD_DIM; d += THREADS) {
          out[row * HEAD_DIM + d] = from_float<T>(0.0f);
        }
      } else if (threadIdx.x == 0) {
        st_cg_f32(&p.part_ml[(row * splits + split) * 2], -FLT_MAX);
        st_cg_f32(&p.part_ml[(row * splits + split) * 2 + 1], 0.0f);
      }
    }
    if (direct_out) {
      return;
    }
  } else {
    float qv[HPW][LANE_DIMS];
    const T *q = static_cast<const T *>(p.q);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      if (h < n_heads) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(
            q + (row0 + h) * HEAD_DIM + lane * LANE_DIMS);
        to_float8<T>(raw, qv[h]);
      } else {
#pragma unroll
        for (int x = 0; x < LANE_DIMS; ++x) {
          qv[h][x] = 0.0f;
        }
      }
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        qv[h][x] *= p.scale;
      }
    }

    float acc[HPW][LANE_DIMS];
    float m[HPW];
    float s[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      m[h] = -FLT_MAX;
      s[h] = 0.0f;
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] = 0.0f;
      }
    }

    for (int c_begin = g_begin; c_begin < g_end; c_begin += SLOT_CAP) {
      const int n_chunk = min(SLOT_CAP, g_end - c_begin);
#pragma unroll 4
      for (int i = static_cast<int>(threadIdx.x); i < n_chunk; i += THREADS) {
        const int gi = c_begin + i;
        const bool full = gi < n_sel;
        const int blk_idx =
            (p.selected != nullptr) ? __ldg(p.selected + static_cast<size_t>(t) * p.topk + gi) : gi;
        const int first = full ? blk_idx * KEYS : tail_start;
        const int live = full ? KEYS : pos + 1 - tail_start;
        const int blk = __ldg(p.paged.block_tables +
                              static_cast<size_t>(seq) * p.paged.max_blocks_per_seq +
                              first / p.paged.block_size);
        sm.slots.head[i] = blk * p.n_kv_heads + g;
        sm.slots.off_live[i] = first % p.paged.block_size + live - 1;
      }
      __syncthreads();
      if (warp < n_chunk) {
        int head = sm.slots.head[warp];
        int ol = sm.slots.off_live[warp];
        KRegs kc;
        load_k<FI, PACKED_INT8>(pages, static_cast<size_t>(head), ol & ~(KEYS - 1), lane, kc);
        for (int i = warp; i < n_chunk; i += WARPS) {
          VRegs<FI> vc;
          load_v<PACKED_INT8>(pages, static_cast<size_t>(head), ol & ~(KEYS - 1), lane, vc);
          const int live = (ol & (KEYS - 1)) + 1;
          KRegs kn = kc;
          if (i + WARPS < n_chunk) {
            head = sm.slots.head[i + WARPS];
            ol = sm.slots.off_live[i + WARPS];
            load_k<FI, PACKED_INT8>(pages, static_cast<size_t>(head), ol & ~(KEYS - 1), lane, kn);
          }
          attend<T, HPW, FI>(kc, vc, live, qv, acc, m, s);
          kc = kn;
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < HPW; ++h) {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        sm.merge.acc[warp][h][acc_dim<FI>(x, lane)] = acc[h][x];
      }
      if (lane == 0) {
        sm.merge.m[warp][h] = m[h];
        sm.merge.s[warp][h] = s[h];
      }
    }
    __syncthreads();
    for (int h = 0; h < n_heads; ++h) {
      float top = -FLT_MAX;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (sm.merge.s[w][h] > 0.0f) {
          top = fmaxf(top, sm.merge.m[w][h]);
        }
      }
      float wt[WARPS];
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        wt[w] = sm.merge.s[w][h] > 0.0f ? __expf(sm.merge.m[w][h] - top) : 0.0f;
        total = fmaf(sm.merge.s[w][h], wt[w], total);
      }
      const size_t row = row0 + h;
      if (direct_out) {
        T *out = static_cast<T *>(p.out);
        const int head = g * p.group + h0 + h;
        for (int d = static_cast<int>(threadIdx.x); d < HEAD_DIM; d += THREADS) {
          float a = 0.0f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) {
            a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
          }
          out[row * HEAD_DIM + d] =
              (total > 0.0f)
                  ? apply_optional_gate<T>(a / total, p.gate, p.gate_row_stride,
                                           p.gate_head_stride, t, head, d)
                  : from_float<T>(0.0f);
        }
      } else {
        for (int d = static_cast<int>(threadIdx.x); d < HEAD_DIM; d += THREADS) {
          float a = 0.0f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) {
            a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
          }
          st_cg_f32(&p.part_acc[(row * splits + split) * HEAD_DIM + d], a);
        }
        if (threadIdx.x == 0) {
          st_cg_f32(&p.part_ml[(row * splits + split) * 2], top);
          st_cg_f32(&p.part_ml[(row * splits + split) * 2 + 1], total);
        }
      }
    }
    if (direct_out) {
      return;
    }
  }

  // Dual-epoch L2 arrival barrier; last CTA resets alternate epoch slot for next launch/replay.
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t *grp_bar = barrier + group_id * FUSED_BARRIER_STRIDE;
    const uint32_t target = static_cast<uint32_t>(active_splits);
    const uint32_t prev = atom_add_acq_rel_gpu_u32(grp_bar + ep, 1u);
    if (prev + 1u == target) {
      st_release_gpu_u32(grp_bar + (ep ^ 1u), 0u);
      st_release_gpu_u32(grp_bar + 2, ep ^ 1u);
    } else {
      while (ld_acquire_gpu_u32(grp_bar + ep) < target) {
      }
    }
  }
  __syncthreads();

  T *out = static_cast<T *>(p.out);
  for (int h = split; h < n_heads; h += active_splits) {
    const size_t row = row0 + h;
    const int head = g * p.group + h0 + h;
    if (warp == 0) {
      const float2 *ml2 = reinterpret_cast<const float2 *>(p.part_ml + row * splits * 2);
      const float2 ml = (lane < active_splits) ? ld_cg_f32x2(ml2 + lane) : make_float2(-FLT_MAX, 0.0f);
      float top = (ml.y > 0.0f) ? ml.x : -FLT_MAX;
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(FULL_MASK, top, off));
      }
      const float w = (lane < active_splits && ml.y > 0.0f) ? __expf(ml.x - top) : 0.0f;
      if (lane < active_splits) {
        sm.red.weight[lane] = w;
      }
      float total = ml.y * w;
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        total += __shfl_xor_sync(FULL_MASK, total, off);
      }
      if (lane == 0) {
        sm.red.inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
      }
    }
    __syncthreads();
    const float inv = sm.red.inv_total;
    for (int d = static_cast<int>(threadIdx.x); d < HEAD_DIM; d += THREADS) {
      if (inv > 0.0f) {
        float a = 0.0f;
        for (int sp = 0; sp < active_splits; ++sp) {
          const float w = sm.red.weight[sp];
          if (w > 0.0f) {
            a = fmaf(ld_cg_f32(&p.part_acc[(row * splits + sp) * HEAD_DIM + d]), w, a);
          }
        }
        out[row * HEAD_DIM + d] = apply_optional_gate<T>(
            a * inv, p.gate, p.gate_row_stride, p.gate_head_stride, t, head, d);
      } else {
        out[row * HEAD_DIM + d] = from_float<T>(0.0f);
      }
    }
    __syncthreads();
  }
}

template <typename T, bool FI, bool PACKED_INT8 = false>
void launch_attn_fused(const AttnParams &p, int hpw, dim3 grid, uint32_t *barrier, cudaStream_t s) {
  switch (hpw) {
  case 1:
    qsa_attn_fused_kernel<T, 1, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, barrier);
    break;
  case 2:
    qsa_attn_fused_kernel<T, 2, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, barrier);
    break;
  case 3:
    qsa_attn_fused_kernel<T, 3, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, barrier);
    break;
  case 4:
    qsa_attn_fused_kernel<T, 4, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, barrier);
    break;
  default:
    qsa_attn_fused_kernel<T, MAX_HPW, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, barrier);
    break;
  }
}

} // namespace

extern "C" bool mistralrs_v100_qsa_decode_attn_supported(int32_t ratio,
                                                         int32_t block_size,
                                                         int32_t n_q_heads,
                                                         int32_t n_kv_heads) {
  return ratio == KEYS && block_size >= KEYS && block_size % KEYS == 0 &&
         n_kv_heads >= 1 && n_q_heads >= n_kv_heads &&
         n_q_heads % n_kv_heads == 0;
}

// Splits per (token, kv head, slice): bounded by DEFAULT_MAX_SPLITS and WARPS blocks/split for L2-resident partials.
extern "C" int32_t mistralrs_v100_qsa_decode_attn_splits(int32_t n_tokens,
                                                        int32_t n_q_heads,
                                                        int32_t n_kv_heads,
                                                        int32_t topk) {
  if (n_tokens < 1 || n_kv_heads < 1 || n_q_heads < n_kv_heads) {
    return 1;
  }
  const long long ctas =
      (long long)n_tokens * n_kv_heads * cta_slices(n_q_heads / n_kv_heads);
  const long long want = ctas >= TARGET_CTAS ? 1 : TARGET_CTAS / ctas;
  const long long max_useful = ((long long)topk + 1 + WARPS - 1) / WARPS;
  const long long cap =
      std::min<long long>(DEFAULT_MAX_SPLITS, max_useful < 1 ? 1 : max_useful);
  return (int32_t)std::min<long long>(want, cap);
}

// q [tokens, q_heads, 256]; selected [tokens, topk], first n_selected[t] valid; part_* [tokens * q_heads * splits, 256 | 2].
extern "C" int32_t mistralrs_v100_qsa_decode_attn(
    const void *q, const void *k_cache, const void *v_cache,
    V100QsaTokens layout, V100QsaPaged paged, const int32_t *selected,
    const int32_t *n_selected, int32_t topk, int32_t n_q_heads,
    int32_t n_kv_heads, int32_t splits, float scale, int32_t flashinfer_layout,
    void *out, float *part_acc, float *part_ml, int32_t dtype, int64_t stream) {
  if (n_kv_heads < 1 || n_q_heads < n_kv_heads ||
      n_q_heads % n_kv_heads != 0 || splits < 1 || splits > MAX_SPLITS ||
      (splits > 1 && (part_acc == nullptr || part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (layout.n_tokens == 0) {
    return cudaSuccess;
  }
  AttnParams p{};
  p.q = q;
  p.k_cache = k_cache;
  p.v_cache = v_cache;
  p.tokens = layout;
  p.paged = paged;
  p.selected = selected;
  p.n_selected = n_selected;
  p.out = out;
  p.part_acc = part_acc;
  p.part_ml = part_ml;
  p.gate = nullptr;
  p.gate_row_stride = 0;
  p.gate_head_stride = 0;
  p.topk = topk;
  p.n_q_heads = n_q_heads;
  p.n_kv_heads = n_kv_heads;
  p.group = n_q_heads / n_kv_heads;
  p.slices = cta_slices(p.group);
  p.scale = scale;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch<__half>(p, flashinfer_layout != 0, splits, s);
  } else {
    launch<__nv_bfloat16>(p, flashinfer_layout != 0, splits, s);
  }
  return cudaGetLastError();
}

struct MistralrsQsaInt8DecodeParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  V100QsaTokens layout;
  V100QsaPaged paged;
  const int32_t *selected;
  const int32_t *n_selected;
  int32_t topk;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t splits;
  float scale;
  void *out;
  float *part_acc;
  float *part_ml;
};
constexpr size_t INT8_DECODE_PARAMS_BYTES = 160;
static_assert(sizeof(MistralrsQsaInt8DecodeParams) == INT8_DECODE_PARAMS_BYTES, "sparse I8G64 launch ABI");

extern "C" int32_t mistralrs_v100_qsa_decode_attn_int8(
    const MistralrsQsaInt8DecodeParams *ctx, int64_t stream) {
  if (ctx->paged.block_size != mistralrs_qsa_i8g64::BLOCK_SIZE ||
      ctx->n_kv_heads < 1 || ctx->n_q_heads % ctx->n_kv_heads != 0 ||
      ctx->splits < 1 || ctx->splits > MAX_SPLITS ||
      (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const AttnParams p = {ctx->q, ctx->k_cache, ctx->v_cache, ctx->layout, ctx->paged,
                        ctx->selected, ctx->n_selected, ctx->out, ctx->part_acc, ctx->part_ml,
                        nullptr, 0, 0,
                        ctx->topk, ctx->n_q_heads, ctx->n_kv_heads, group, cta_slices(group), ctx->scale};
  const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, ctx->splits);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  launch_attn<__half, true, true>(p, heads_per_cta(group), grid, s);
  if (ctx->splits > 1) {
    const dim3 reduce_grid(p.tokens.n_tokens * p.n_q_heads, HEAD_DIM / REDUCE_DIMS);
    const DecodeReduceParams rp = make_paged_reduce_params(p, ctx->splits);
    qsa_attn_reduce_kernel<__half, false><<<reduce_grid, REDUCE_THREADS, 0, s>>>(rp);
  }
  return cudaGetLastError();
}

struct MistralrsQsaDecodeExtParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  V100QsaTokens layout;
  V100QsaPaged paged;
  const int32_t *selected;
  const int32_t *n_selected;
  void *out;
  float *part_acc;
  float *part_ml;
  const void *gate;
  int64_t gate_row_stride;
  int64_t gate_head_stride;
  int32_t topk;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t splits;
  int32_t packed_int8;
  int32_t flashinfer_layout;
  int32_t dtype;
  float scale;
};
constexpr size_t DECODE_EXT_PARAMS_BYTES = 192;
static_assert(sizeof(MistralrsQsaDecodeExtParams) == DECODE_EXT_PARAMS_BYTES, "decode ext launch ABI");

extern "C" int32_t mistralrs_v100_qsa_decode_attn_ext(
    const MistralrsQsaDecodeExtParams *ctx, int64_t stream) {
  if (ctx == nullptr || ctx->n_kv_heads < 1 || ctx->n_q_heads < ctx->n_kv_heads ||
      ctx->n_q_heads % ctx->n_kv_heads != 0 || ctx->splits < 1 || ctx->splits > MAX_SPLITS ||
      (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr)) ||
      (ctx->packed_int8 != 0 &&
       (ctx->paged.block_size != mistralrs_qsa_i8g64::BLOCK_SIZE || ctx->dtype != 0))) {
    return cudaErrorInvalidValue;
  }
  if (ctx->layout.n_tokens == 0) {
    return cudaSuccess;
  }
  const bool short_dense = (ctx->selected == nullptr || ctx->n_selected == nullptr);
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const AttnParams p = {ctx->q,
                        ctx->k_cache,
                        ctx->v_cache,
                        ctx->layout,
                        ctx->paged,
                        short_dense ? nullptr : ctx->selected,
                        short_dense ? nullptr : ctx->n_selected,
                        ctx->out,
                        ctx->part_acc,
                        ctx->part_ml,
                        ctx->gate,
                        ctx->gate_row_stride,
                        ctx->gate_head_stride,
                        ctx->topk,
                        ctx->n_q_heads,
                        ctx->n_kv_heads,
                        group,
                        cta_slices(group),
                        ctx->scale};
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (ctx->packed_int8 != 0) {
    const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, ctx->splits);
    launch_attn<__half, true, true>(p, heads_per_cta(group), grid, s);
    if (ctx->splits > 1) {
      const dim3 reduce_grid(p.tokens.n_tokens * p.n_q_heads, HEAD_DIM / REDUCE_DIMS);
      const DecodeReduceParams rp = make_paged_reduce_params(p, ctx->splits);
      qsa_attn_reduce_kernel<__half, false><<<reduce_grid, REDUCE_THREADS, 0, s>>>(rp);
    }
  } else if (ctx->dtype == 0) {
    launch<__half>(p, ctx->flashinfer_layout != 0, ctx->splits, s);
  } else {
    launch<__nv_bfloat16>(p, ctx->flashinfer_layout != 0, ctx->splits, s);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_decode_attn_fused_splits(
    int32_t n_tokens, int32_t n_q_heads, int32_t n_kv_heads, int32_t max_blocks) {
  if (n_tokens < 1 || n_kv_heads < 1 || n_q_heads < n_kv_heads || n_q_heads % n_kv_heads != 0) {
    return 0;
  }
  const long long base_ctas =
      static_cast<long long>(n_tokens) * n_kv_heads * cta_slices(n_q_heads / n_kv_heads);
  if (base_ctas > FUSED_MAX_CTAS) {
    return 0;
  }
  const long long max_useful = (static_cast<long long>(max_blocks) + 1 + WARPS - 1) / WARPS;
  if (max_useful <= 1 || base_ctas > FUSED_MAX_GROUPS) {
    return 1;
  }
  long long want = FUSED_MAX_CTAS / base_ctas;
  if (want > FUSED_MAX_SPLITS) {
    want = FUSED_MAX_SPLITS;
  }
  if (want > max_useful) {
    want = max_useful;
  }
  return static_cast<int32_t>(want < 1 ? 1 : want);
}

extern "C" void mistralrs_v100_qsa_decode_fused_prewarm(int64_t stream) {
  (void)get_fused_decode_barrier(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int32_t mistralrs_v100_qsa_decode_attn_ext_fused(
    const MistralrsQsaDecodeExtParams *ctx, int64_t stream) {
  if (ctx == nullptr || ctx->n_kv_heads < 1 || ctx->n_q_heads < ctx->n_kv_heads ||
      ctx->n_q_heads % ctx->n_kv_heads != 0 || ctx->splits < 1 || ctx->splits > FUSED_MAX_SPLITS ||
      (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr)) ||
      (ctx->packed_int8 != 0 &&
       (ctx->paged.block_size != mistralrs_qsa_i8g64::BLOCK_SIZE || ctx->dtype != 0))) {
    return cudaErrorInvalidValue;
  }
  if (ctx->layout.n_tokens == 0) {
    return cudaSuccess;
  }
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const int slices = cta_slices(group);
  const long long base_ctas =
      static_cast<long long>(ctx->layout.n_tokens) * ctx->n_kv_heads * slices;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  uint32_t *barrier = (ctx->splits > 1) ? get_fused_decode_barrier(s) : nullptr;
  if (base_ctas * ctx->splits > FUSED_MAX_CTAS ||
      (ctx->splits > 1 && (base_ctas > FUSED_MAX_GROUPS || barrier == nullptr))) {
    return mistralrs_v100_qsa_decode_attn_ext(ctx, stream);
  }
  const bool short_dense = (ctx->selected == nullptr || ctx->n_selected == nullptr);
  const AttnParams p = {ctx->q,
                        ctx->k_cache,
                        ctx->v_cache,
                        ctx->layout,
                        ctx->paged,
                        short_dense ? nullptr : ctx->selected,
                        short_dense ? nullptr : ctx->n_selected,
                        ctx->out,
                        ctx->part_acc,
                        ctx->part_ml,
                        ctx->gate,
                        ctx->gate_row_stride,
                        ctx->gate_head_stride,
                        ctx->topk,
                        ctx->n_q_heads,
                        ctx->n_kv_heads,
                        group,
                        slices,
                        ctx->scale};
  const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, ctx->splits);
  const int hpw = heads_per_cta(group);
  if (ctx->packed_int8 != 0) {
    launch_attn_fused<__half, true, true>(p, hpw, grid, barrier, s);
  } else if (ctx->dtype == 0) {
    if (ctx->flashinfer_layout != 0) {
      launch_attn_fused<__half, true, false>(p, hpw, grid, barrier, s);
    } else {
      launch_attn_fused<__half, false, false>(p, hpw, grid, barrier, s);
    }
  } else {
    if (ctx->flashinfer_layout != 0) {
      launch_attn_fused<__nv_bfloat16, true, false>(p, hpw, grid, barrier, s);
    } else {
      launch_attn_fused<__nv_bfloat16, false, false>(p, hpw, grid, barrier, s);
    }
  }
  return cudaGetLastError();
}

struct MistralrsQsaStagedAttnParams {
  const void *q;
  const void *k_pools;
  const void *v_pools;
  const int32_t *pool_slots;
  const int32_t *n_pools;
  const int32_t *tail_live;
  void *out;
  float *part_acc;
  float *part_ml;
  int32_t n_tokens;
  int32_t slot_stride;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t splits;
  int32_t packed_int8;
  float scale;
  int32_t pad;
};
constexpr size_t STAGED_ATTN_PARAMS_BYTES = 104;
static_assert(sizeof(MistralrsQsaStagedAttnParams) == STAGED_ATTN_PARAMS_BYTES, "staged QSA launch ABI");

namespace staged_attn {

template <bool PACKED_INT8>
__device__ __forceinline__ void load_k_pool(const void *k_pools, size_t pool_head, int live, int lane, KRegs &k) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j < live) {
      if constexpr (PACKED_INT8) {
        const uint8_t *row =
            static_cast<const uint8_t *>(k_pools) + (pool_head * KEYS + j) * mistralrs_qsa_i8g64::ROW_BYTES;
        k.w[j] = mistralrs_qsa_i8g64::load_vec(row, lane * LANE_DIMS);
      } else {
        const __half *row =
            static_cast<const __half *>(k_pools) + (pool_head * KEYS + j) * HEAD_DIM + lane * LANE_DIMS;
        k.w[j] = __ldg(reinterpret_cast<const uint4 *>(row));
      }
    } else {
      k.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <bool PACKED_INT8>
__device__ __forceinline__ void load_v_pool(const void *v_pools, size_t pool_head, int live, int lane, VRegs<true> &v) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j < live) {
      if constexpr (PACKED_INT8) {
        const uint8_t *row =
            static_cast<const uint8_t *>(v_pools) + (pool_head * KEYS + j) * mistralrs_qsa_i8g64::ROW_BYTES;
        v.w[j] = mistralrs_qsa_i8g64::load_vec(row, lane * LANE_DIMS);
      } else {
        const __half *row =
            static_cast<const __half *>(v_pools) + (pool_head * KEYS + j) * HEAD_DIM + lane * LANE_DIMS;
        v.w[j] = __ldg(reinterpret_cast<const uint4 *>(row));
      }
    } else {
      v.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Grid (n_tokens, n_kv_heads * slices, splits): attends over compact 4-key staged/LRU pools for B=1..=16 & MTP.
template <int HPW, bool PACKED_INT8>
__global__ void __launch_bounds__(THREADS)
    qsa_attn_staged_kernel(const MistralrsQsaStagedAttnParams p, int group, int slices) {
  __shared__ AttnSmem<HPW> sm;
  __half *out = static_cast<__half *>(p.out);
  const int t = blockIdx.x;
  const int g = blockIdx.y / slices;
  const int h0 = (blockIdx.y % slices) * HPW;
  const int n_heads = min(HPW, group - h0);
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const size_t row0 = static_cast<size_t>(t) * p.n_q_heads + g * group + h0;

  const int n_full = max(0, p.n_pools[t]);
  const int t_live = (p.tail_live != nullptr) ? min(max(p.tail_live[t], 0), KEYS - 1) : 0;
  const int n_groups = min(n_full + (t_live > 0 ? 1 : 0), p.slot_stride);
  const int active_splits = decode_active_splits(splits, n_groups);
  if (split >= active_splits) {
    return;
  }
  const int g_begin = static_cast<int>(static_cast<long long>(n_groups) * split / active_splits);
  const int g_end = static_cast<int>(static_cast<long long>(n_groups) * (split + 1) / active_splits);

  if (g_begin >= g_end) {
    for (int h = 0; h < n_heads; ++h) {
      const size_t row = row0 + h;
      if (splits == 1) {
        for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
          out[row * HEAD_DIM + d] = __float2half_rn(0.0f);
        }
      } else if (threadIdx.x == 0) {
        p.part_ml[(row * splits + split) * 2] = -FLT_MAX;
        p.part_ml[(row * splits + split) * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  float qv[HPW][LANE_DIMS];
  const __half *q = static_cast<const __half *>(p.q);
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    if (h < n_heads) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(q + (row0 + h) * HEAD_DIM + lane * LANE_DIMS);
      to_float8<__half>(raw, qv[h]);
    } else {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        qv[h][x] = 0.0f;
      }
    }
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      qv[h][x] *= p.scale;
    }
  }

  float acc[HPW][LANE_DIMS];
  float m[HPW];
  float s[HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    m[h] = -FLT_MAX;
    s[h] = 0.0f;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      acc[h][x] = 0.0f;
    }
  }

  for (int c_begin = g_begin; c_begin < g_end; c_begin += SLOT_CAP) {
    const int n_chunk = min(SLOT_CAP, g_end - c_begin);
#pragma unroll 4
    for (int i = threadIdx.x; i < n_chunk; i += THREADS) {
      const int gi = c_begin + i;
      const bool full = gi < n_full;
      const int live = full ? KEYS : t_live;
      const int slot = (p.pool_slots != nullptr) ? __ldg(p.pool_slots + static_cast<size_t>(t) * p.slot_stride + gi)
                                                 : (t * p.slot_stride + gi);
      sm.slots.head[i] = (slot >= 0) ? (slot * p.n_kv_heads + g) : -1;
      sm.slots.off_live[i] = (slot >= 0) ? live : 0;
    }
    __syncthreads();
    if (warp < n_chunk) {
      int head = sm.slots.head[warp];
      int live = sm.slots.off_live[warp];
      KRegs kc;
      if (head >= 0 && live > 0) {
        load_k_pool<PACKED_INT8>(p.k_pools, static_cast<size_t>(head), live, lane, kc);
      }
      for (int i = warp; i < n_chunk; i += WARPS) {
        VRegs<true> vc;
        if (head >= 0 && live > 0) {
          load_v_pool<PACKED_INT8>(p.v_pools, static_cast<size_t>(head), live, lane, vc);
        }
        const int cur_head = head;
        const int cur_live = live;
        KRegs kn = kc;
        if (i + WARPS < n_chunk) {
          head = sm.slots.head[i + WARPS];
          live = sm.slots.off_live[i + WARPS];
          if (head >= 0 && live > 0) {
            load_k_pool<PACKED_INT8>(p.k_pools, static_cast<size_t>(head), live, lane, kn);
          }
        }
        if (cur_head >= 0 && cur_live > 0) {
          attend<__half, HPW, true>(kc, vc, cur_live, qv, acc, m, s);
        }
        kc = kn;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int h = 0; h < HPW; ++h) {
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      sm.merge.acc[warp][h][acc_dim<true>(x, lane)] = acc[h][x];
    }
    if (lane == 0) {
      sm.merge.m[warp][h] = m[h];
      sm.merge.s[warp][h] = s[h];
    }
  }
  __syncthreads();
  for (int h = 0; h < n_heads; ++h) {
    float top = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (sm.merge.s[w][h] > 0.0f) {
        top = fmaxf(top, sm.merge.m[w][h]);
      }
    }
    float wt[WARPS];
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      wt[w] = sm.merge.s[w][h] > 0.0f ? __expf(sm.merge.m[w][h] - top) : 0.0f;
      total = fmaf(sm.merge.s[w][h], wt[w], total);
    }
    const size_t row = row0 + h;
    for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
      float a = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
      }
      if (splits == 1) {
        out[row * HEAD_DIM + d] = __float2half_rn(total > 0.0f ? a / total : 0.0f);
      } else {
        p.part_acc[(row * splits + split) * HEAD_DIM + d] = a;
      }
    }
    if (splits > 1 && threadIdx.x == 0) {
      p.part_ml[(row * splits + split) * 2] = top;
      p.part_ml[(row * splits + split) * 2 + 1] = total;
    }
  }
}

template <bool PACKED_INT8>
void launch_staged(const MistralrsQsaStagedAttnParams &p, int group, int slices, int hpw, dim3 grid, cudaStream_t s) {
  switch (hpw) {
  case 1:
    qsa_attn_staged_kernel<1, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 2:
    qsa_attn_staged_kernel<2, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 3:
    qsa_attn_staged_kernel<3, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 4:
    qsa_attn_staged_kernel<4, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  default:
    qsa_attn_staged_kernel<MAX_HPW, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  }
}

}  // namespace staged_attn

extern "C" int32_t mistralrs_v100_qsa_decode_attn_staged(const MistralrsQsaStagedAttnParams *ctx, int64_t stream) {
  if (ctx == nullptr || ctx->n_tokens < 0 || ctx->slot_stride < 1 || ctx->n_kv_heads < 1 ||
      ctx->n_q_heads < ctx->n_kv_heads || ctx->n_q_heads % ctx->n_kv_heads != 0 || ctx->splits < 1 ||
      ctx->splits > MAX_SPLITS || (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (ctx->n_tokens == 0) {
    return cudaSuccess;
  }
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const int slices = cta_slices(group);
  const int hpw = heads_per_cta(group);
  const dim3 grid(ctx->n_tokens, ctx->n_kv_heads * slices, ctx->splits);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (ctx->packed_int8 != 0) {
    staged_attn::launch_staged<true>(*ctx, group, slices, hpw, grid, s);
  } else {
    staged_attn::launch_staged<false>(*ctx, group, slices, hpw, grid, s);
  }
  if (ctx->splits > 1) {
    const dim3 reduce_grid(static_cast<unsigned int>(ctx->n_tokens * ctx->n_q_heads), HEAD_DIM / REDUCE_DIMS);
    DecodeReduceParams rp{};
    rp.part_acc = ctx->part_acc;
    rp.part_ml = ctx->part_ml;
    rp.out = ctx->out;
    rp.n_pools = ctx->n_pools;
    rp.tail_live = ctx->tail_live;
    rp.slot_stride = ctx->slot_stride;
    rp.n_q_heads = ctx->n_q_heads;
    rp.splits = ctx->splits;
    qsa_attn_reduce_kernel<__half, true><<<reduce_grid, REDUCE_THREADS, 0, s>>>(rp);
  }
  return cudaGetLastError();
}

struct MistralrsQsaRawTailSpecParams {
  const void *raw_key;
  const void *cos;
  const void *sin;
  void *tail_raw;
  void *tail_rope;
  void *verify_raw;
  void *verify_rope;
  uint32_t *verify_meta;
  const uint32_t *commit_state;
  const uint32_t *slots;
  const int64_t *slot_mapping;
  void *block_keys;
  const float *norm_weight;
  int64_t raw_key_stride;
  V100QsaTokens layout;
  V100QsaPaged paged;
  int32_t half_rot;
  int32_t max_verify_tokens;
  int32_t is_verify;
  int32_t dtype;
  float eps;
  int32_t pad;
};
constexpr size_t RAW_TAIL_SPEC_PARAMS_BYTES = 208;
static_assert(sizeof(MistralrsQsaRawTailSpecParams) == RAW_TAIL_SPEC_PARAMS_BYTES,
              "raw tail spec launch ABI");

namespace raw_tail_spec {

constexpr unsigned int TAIL_PAD_SLOT = 0xffffffffu;
constexpr int INDEX_HEAD_DIM = 128;
constexpr int TAIL_RATIO = 4;
constexpr int TAIL_TOKENS = TAIL_RATIO - 1;
constexpr int META_STRIDE = 3;
constexpr int FINALIZE_THREADS = 256;
constexpr int FINALIZE_WARPS = FINALIZE_THREADS / WARP;
constexpr int UPDATE_THREADS = 128;
constexpr int FUSED_MAX_Q_LEN = 32;
constexpr int BLOCK_KEY_I8_ROW_BYTES = 136;
constexpr int BLOCK_KEY_I8_SCALE_OFFSET = INDEX_HEAD_DIM;
constexpr float BLOCK_KEY_I8_QMAX = 127.0f;
constexpr float BLOCK_KEY_I8_INV_QMAX = 1.0f / 127.0f;
constexpr float BLOCK_KEY_I8_F16_MAX = 65504.0f;

template <typename T>
__device__ __forceinline__ float rt_to_f32(T v);

template <>
__device__ __forceinline__ float rt_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float rt_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T rt_from_f32(float v);

template <>
__device__ __forceinline__ __half rt_from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 rt_from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ int rt_start_of(const V100QsaTokens &l, int seq) {
  return l.seq_start ? l.seq_start[seq] : seq * l.q_len;
}

__device__ __forceinline__ int rt_len_of(const V100QsaTokens &l, int seq) {
  return l.seq_len ? l.seq_len[seq] : l.q_len;
}

__device__ __forceinline__ long long rt_paged_slot(const V100QsaPaged &pg, int seq, int pos) {
  const int page =
      pg.block_tables[static_cast<size_t>(seq) * pg.max_blocks_per_seq + pos / pg.block_size];
  return static_cast<long long>(page) * pg.block_size + pos % pg.block_size;
}

__device__ __forceinline__ bool rt_dup_slot(const uint32_t *slots, int seq, uint32_t slot) {
  for (int p = 0; p < seq; ++p) {
    if (slots[p] == slot) {
      return true;
    }
  }
  return false;
}

template <typename T>
__device__ __forceinline__ void apply_pending_seq(const MistralrsQsaRawTailSpecParams &p, int seq) {
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT || rt_dup_slot(p.slots, seq, slot)) {
    return;
  }
  const int len = rt_len_of(p.layout, seq);
  const int first = rt_start_of(p.layout, seq);
  if (len <= 0 || (p.slot_mapping != nullptr && p.slot_mapping[first] < 0)) {
    return;
  }
  if (p.commit_state == nullptr || p.verify_meta == nullptr) {
    return;
  }
  const int end = static_cast<int>(p.paged.kv_lens[seq]);
  const int base = end - len;
  uint32_t *meta = p.verify_meta + static_cast<size_t>(slot) * META_STRIDE;
  const uint32_t c_epoch = p.commit_state[static_cast<size_t>(slot) * 2 + 0];
  const uint32_t c_keep = p.commit_state[static_cast<size_t>(slot) * 2 + 1];
  const uint32_t a_epoch = meta[2];

  if (p.is_verify == 0 && base == 0) {
    if (threadIdx.x == 0) {
      meta[2] = c_epoch;
    }
    return;
  }
  if (c_epoch == a_epoch) {
    return;
  }

  const int v_base = static_cast<int>(meta[0]);
  const int v_len = static_cast<int>(meta[1]);
  const int keep = static_cast<int>(c_keep);
  if (keep > 0 && keep <= v_len && p.verify_raw != nullptr && p.verify_rope != nullptr) {
    const int v_end = v_base + keep;
    const int tail_len = v_end % TAIL_RATIO;
    const int start = v_end - tail_len;
    const int rope_stride = 2 * p.half_rot;
    T *tail = static_cast<T *>(p.tail_raw) +
              static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
    const T *v_raw = static_cast<const T *>(p.verify_raw) +
                     static_cast<size_t>(slot) * p.max_verify_tokens * INDEX_HEAD_DIM;
    for (int i = threadIdx.x; i < tail_len * INDEX_HEAD_DIM; i += blockDim.x) {
      const int pos = start + i / INDEX_HEAD_DIM;
      if (pos >= v_base) {
        tail[i] =
            v_raw[static_cast<size_t>(pos - v_base) * INDEX_HEAD_DIM + i % INDEX_HEAD_DIM];
      }
    }
    if (tail_len != 0 && start >= v_base) {
      T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
      const T *v_rope = static_cast<const T *>(p.verify_rope) +
                        static_cast<size_t>(slot) * p.max_verify_tokens * rope_stride +
                        static_cast<size_t>(start - v_base) * rope_stride;
      for (int i = threadIdx.x; i < rope_stride; i += blockDim.x) {
        rope[i] = v_rope[i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    meta[2] = c_epoch;
  }
}

template <typename T, bool WRITE_I8>
__device__ __forceinline__ void finalize_token_warp(const MistralrsQsaRawTailSpecParams &p,
                                                    int seq, int t, int local, int len, int lane) {
  const int kv_len = static_cast<int>(p.paged.kv_lens[seq]);
  const int base = kv_len - len;
  const int pos = base + local;
  if (pos < 0 || (pos + 1) % TAIL_RATIO != 0) {
    return;
  }
  if (p.slot_mapping != nullptr && p.slot_mapping[t] < 0) {
    return;
  }
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT) {
    return;
  }
  const int start = pos + 1 - TAIL_RATIO;
  const int first = rt_start_of(p.layout, seq);
  const T *tail = static_cast<const T *>(p.tail_raw) +
                  static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
  const T *raw = static_cast<const T *>(p.raw_key);
  const size_t raw_stride = static_cast<size_t>(p.raw_key_stride);
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < TAIL_RATIO; ++m) {
    const int pos_m = start + m;
    const T *src = pos_m < base
                       ? tail + (pos_m % TAIL_RATIO) * INDEX_HEAD_DIM
                       : raw + static_cast<size_t>(first + pos_m - base) * raw_stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += rt_to_f32(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = rt_to_f32(rt_from_f32<T>(v[i] * (1.0f / static_cast<float>(TAIL_RATIO))));
    ss = fmaf(v[i], v[i], ss);
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(FULL_MASK, ss, off);
  }
  const float inv = rsqrtf(ss * (1.0f / static_cast<float>(INDEX_HEAD_DIM)) + p.eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = rt_to_f32(rt_from_f32<T>(v[i] * inv * p.norm_weight[lane * 4 + i]));
  }
  const int half_rot = p.half_rot;
  const T *cs = start < base
                    ? static_cast<const T *>(p.tail_rope) + static_cast<size_t>(slot) * 2 * half_rot
                    : static_cast<const T *>(p.cos) +
                          static_cast<size_t>(first + start - base) * half_rot;
  const T *sn = start < base
                    ? cs + half_rot
                    : static_cast<const T *>(p.sin) +
                          static_cast<size_t>(first + start - base) * half_rot;
  const long long blk_row = rt_paged_slot(p.paged, seq, start) / TAIL_RATIO;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        FULL_MASK, v[i], d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if (d < half_rot) {
      out[i] = v[i] * rt_to_f32(cs[d]) - partner * rt_to_f32(sn[d]);
    } else if (d < 2 * half_rot) {
      out[i] = v[i] * rt_to_f32(cs[d - half_rot]) + partner * rt_to_f32(sn[d - half_rot]);
    }
  }
  __syncwarp();
  if constexpr (WRITE_I8) {
    float f[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f[i] = rt_to_f32(rt_from_f32<T>(out[i]));
      amax = fmaxf(amax, fabsf(f[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, off));
    }
    const float raw_scale = fminf(amax * BLOCK_KEY_I8_INV_QMAX, BLOCK_KEY_I8_F16_MAX);
    const __half scale_h = __float2half_rn(raw_scale);
    const float scale_f = __half2float(scale_h);
    const float inv_scale = scale_f > 0.0f ? (1.0f / scale_f) : 0.0f;
    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float qf = fminf(BLOCK_KEY_I8_QMAX, fmaxf(-BLOCK_KEY_I8_QMAX, rintf(f[i] * inv_scale)));
      const int qi = static_cast<int>(qf);
      packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * i);
    }
    uint8_t *dst_u8 = static_cast<uint8_t *>(p.block_keys) + blk_row * BLOCK_KEY_I8_ROW_BYTES;
    reinterpret_cast<uint32_t *>(dst_u8)[lane] = packed;
    if (lane == 0) {
      *reinterpret_cast<__half *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET) = scale_h;
      *reinterpret_cast<uint16_t *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET + 2) = 0u;
      *reinterpret_cast<uint32_t *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET + 4) = 0u;
    }
  } else {
    T *dst = static_cast<T *>(p.block_keys) + blk_row * INDEX_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[lane * 4 + i] = rt_from_f32<T>(out[i]);
    }
  }
}

template <typename T>
__device__ __forceinline__ void save_or_update_seq(const MistralrsQsaRawTailSpecParams &p, int seq) {
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT || rt_dup_slot(p.slots, seq, slot)) {
    return;
  }
  const int end = static_cast<int>(p.paged.kv_lens[seq]);
  const int len = rt_len_of(p.layout, seq);
  const int base = end - len;
  const int first = rt_start_of(p.layout, seq);
  if (len <= 0 || (p.slot_mapping != nullptr && p.slot_mapping[first] < 0)) {
    return;
  }

  const T *raw = static_cast<const T *>(p.raw_key);
  const size_t raw_stride = static_cast<size_t>(p.raw_key_stride);
  const T *cs_in = static_cast<const T *>(p.cos);
  const T *sn_in = static_cast<const T *>(p.sin);
  const int half_rot = p.half_rot;
  const int rope_stride = 2 * half_rot;

  if (p.is_verify != 0) {
    if (p.verify_raw == nullptr || p.verify_rope == nullptr) {
      return;
    }
    const int save_len = len < p.max_verify_tokens ? len : p.max_verify_tokens;
    T *v_raw = static_cast<T *>(p.verify_raw) +
               static_cast<size_t>(slot) * p.max_verify_tokens * INDEX_HEAD_DIM;
    T *v_rope = static_cast<T *>(p.verify_rope) +
                static_cast<size_t>(slot) * p.max_verify_tokens * rope_stride;
    for (int i = threadIdx.x; i < save_len * INDEX_HEAD_DIM; i += blockDim.x) {
      const int tok_off = i / INDEX_HEAD_DIM;
      const int dim = i - tok_off * INDEX_HEAD_DIM;
      v_raw[i] = raw[static_cast<size_t>(first + tok_off) * raw_stride + dim];
    }
    for (int i = threadIdx.x; i < save_len * rope_stride; i += blockDim.x) {
      const int q = i / rope_stride;
      const int r = i - q * rope_stride;
      v_rope[i] = r < half_rot ? cs_in[static_cast<size_t>(first + q) * half_rot + r]
                               : sn_in[static_cast<size_t>(first + q) * half_rot + (r - half_rot)];
    }
    if (threadIdx.x == 0 && p.verify_meta != nullptr) {
      uint32_t *meta = p.verify_meta + static_cast<size_t>(slot) * META_STRIDE;
      meta[0] = static_cast<uint32_t>(base);
      meta[1] = static_cast<uint32_t>(save_len);
    }
    return;
  }

  const int tail_len = end % TAIL_RATIO;
  const int start = end - tail_len;
  T *tail = static_cast<T *>(p.tail_raw) +
            static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
  for (int i = threadIdx.x; i < tail_len * INDEX_HEAD_DIM; i += blockDim.x) {
    const int tok_off = i / INDEX_HEAD_DIM;
    const int dim = i - tok_off * INDEX_HEAD_DIM;
    const int pos = start + tok_off;
    if (pos >= base) {
      tail[i] = raw[static_cast<size_t>(first + pos - base) * raw_stride + dim];
    }
  }
  if (base == 0) {
    for (int i = tail_len * INDEX_HEAD_DIM + threadIdx.x; i < TAIL_TOKENS * INDEX_HEAD_DIM;
         i += blockDim.x) {
      tail[i] = rt_from_f32<T>(0.0f);
    }
    if (tail_len == 0) {
      T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
      for (int i = threadIdx.x; i < rope_stride; i += blockDim.x) {
        rope[i] = rt_from_f32<T>(0.0f);
      }
    }
  }
  if (tail_len != 0 && start >= base) {
    T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
    const T *cs = cs_in + static_cast<size_t>(first + start - base) * half_rot;
    const T *sn = sn_in + static_cast<size_t>(first + start - base) * half_rot;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
      rope[i] = cs[i];
      rope[half_rot + i] = sn[i];
    }
  }
}

// Applies any committed speculative prefix into tail_raw/tail_rope before computing block keys.
template <typename T>
__global__ void qsa_tail_apply_pending_kernel(MistralrsQsaRawTailSpecParams p) {
  const int seq = blockIdx.x;
  if (seq < p.layout.n_seqs) {
    apply_pending_seq<T>(p, seq);
  }
}

template <typename T, bool WRITE_I8 = false>
__global__ void qsa_tail_finalize_spec_kernel(MistralrsQsaRawTailSpecParams p) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= p.layout.n_tokens) {
    return;
  }
  const int seq = p.layout.tok_seq ? p.layout.tok_seq[t] : t / p.layout.q_len;
  if (seq < 0) {
    return;
  }
  const int len = rt_len_of(p.layout, seq);
  const int local = p.layout.tok_seq ? p.layout.tok_local[t] : t % p.layout.q_len;
  finalize_token_warp<T, WRITE_I8>(p, seq, t, local, len, lane);
}

// Verify stages raw keys and cos/sin into verify_* without mutating tail_raw/tail_rope.
template <typename T>
__global__ void qsa_tail_save_or_update_kernel(MistralrsQsaRawTailSpecParams p) {
  const int seq = blockIdx.x;
  if (seq < p.layout.n_seqs) {
    save_or_update_seq<T>(p, seq);
  }
}

// Fuses apply_pending + finalize_spec + save_or_update into one CTA per sequence for decode/verify.
template <typename T, bool WRITE_I8 = false>
__global__ void __launch_bounds__(FINALIZE_THREADS)
    qsa_tail_spec_fused_kernel(MistralrsQsaRawTailSpecParams p) {
  const int seq = blockIdx.x;
  if (seq >= p.layout.n_seqs) {
    return;
  }
  apply_pending_seq<T>(p, seq);
  __syncthreads();
  const int len = rt_len_of(p.layout, seq);
  const int first = rt_start_of(p.layout, seq);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (int local = warp; local < len; local += FINALIZE_WARPS) {
    finalize_token_warp<T, WRITE_I8>(p, seq, first + local, local, len, lane);
  }
  __syncthreads();
  save_or_update_seq<T>(p, seq);
}

template <typename T, bool WRITE_I8 = false>
void launch_raw_tail_spec(const MistralrsQsaRawTailSpecParams &p, cudaStream_t s) {
  if (p.layout.n_seqs > 0 && p.layout.seq_len == nullptr && p.layout.tok_seq == nullptr &&
      p.layout.q_len <= FUSED_MAX_Q_LEN) {
    qsa_tail_spec_fused_kernel<T, WRITE_I8><<<p.layout.n_seqs, FINALIZE_THREADS, 0, s>>>(p);
    return;
  }
  if (p.layout.n_seqs > 0 && p.commit_state != nullptr && p.verify_meta != nullptr) {
    qsa_tail_apply_pending_kernel<T><<<p.layout.n_seqs, UPDATE_THREADS, 0, s>>>(p);
  }
  const int fin_blocks = (p.layout.n_tokens + FINALIZE_WARPS - 1) / FINALIZE_WARPS;
  if (fin_blocks > 0) {
    qsa_tail_finalize_spec_kernel<T, WRITE_I8><<<fin_blocks, FINALIZE_THREADS, 0, s>>>(p);
  }
  if (p.layout.n_seqs > 0) {
    qsa_tail_save_or_update_kernel<T><<<p.layout.n_seqs, UPDATE_THREADS, 0, s>>>(p);
  }
}

} // namespace raw_tail_spec

extern "C" int32_t mistralrs_v100_qsa_raw_tail_spec(
    const MistralrsQsaRawTailSpecParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->layout.n_tokens <= 0) {
    return cudaSuccess;
  }
  if (params->half_rot <= 0 || params->half_rot > 64 || (params->half_rot % 4) != 0 ||
      params->raw_key_stride < raw_tail_spec::INDEX_HEAD_DIM) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->dtype == 0) {
    raw_tail_spec::launch_raw_tail_spec<__half, false>(*params, s);
  } else if (params->dtype == 1) {
    raw_tail_spec::launch_raw_tail_spec<__nv_bfloat16, false>(*params, s);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_raw_tail_spec_i8(
    const MistralrsQsaRawTailSpecParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->layout.n_tokens <= 0) {
    return cudaSuccess;
  }
  if (params->half_rot <= 0 || params->half_rot > 64 || (params->half_rot % 4) != 0 ||
      params->raw_key_stride < raw_tail_spec::INDEX_HEAD_DIM) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->dtype == 0) {
    raw_tail_spec::launch_raw_tail_spec<__half, true>(*params, s);
  } else if (params->dtype == 1) {
    raw_tail_spec::launch_raw_tail_spec<__nv_bfloat16, true>(*params, s);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

struct MistralrsQsaInt8KvWriteParams {
  const void *key;
  const void *value;
  void *key_cache;
  void *value_cache;
  const int64_t *slots;
  int64_t key_seq_stride;
  int64_t key_tok_stride;
  int64_t key_head_stride;
  int64_t val_seq_stride;
  int64_t val_tok_stride;
  int64_t val_head_stride;
  int32_t heads;
  int32_t tokens;
  int32_t seq_len;
  int32_t pad;
};
constexpr size_t INT8_KV_WRITE_PARAMS_BYTES = 104;
static_assert(sizeof(MistralrsQsaInt8KvWriteParams) == INT8_KV_WRITE_PARAMS_BYTES,
              "strided I8G64 KV write ABI");

namespace int8_kv_write {

constexpr int WRITE_GROUPS = HEAD_DIM / mistralrs_qsa_i8g64::GROUP_SIZE;
constexpr int WRITE_THREADS = WRITE_GROUPS * WARP;
constexpr float QUANT_MAX = 127.0f;
constexpr float MIN_SCALE = 0x1p-24f;

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(FULL_MASK, value, offset));
  }
  return value;
}

// Bit-exact match to mistralrs-paged-attn/src/cuda/v100/int8_kv.cu write_kernel with strided views.
__global__ void __launch_bounds__(WRITE_THREADS)
    qsa_int8_kv_write_strided_kernel(MistralrsQsaInt8KvWriteParams p) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int64_t slot = p.slots[token];
  if (slot < 0) {
    return;
  }
  const int seq = token / p.seq_len;
  const int local = token - seq * p.seq_len;
  const int lane = threadIdx.x % WARP;
  const int group = threadIdx.x / WARP;
  const int dim0 = group * mistralrs_qsa_i8g64::GROUP_SIZE + lane;
  const int dim1 = dim0 + WARP;
  const __half *key = static_cast<const __half *>(p.key) +
                      static_cast<int64_t>(seq) * p.key_seq_stride +
                      static_cast<int64_t>(local) * p.key_tok_stride +
                      static_cast<int64_t>(head) * p.key_head_stride;
  const __half *value = static_cast<const __half *>(p.value) +
                        static_cast<int64_t>(seq) * p.val_seq_stride +
                        static_cast<int64_t>(local) * p.val_tok_stride +
                        static_cast<int64_t>(head) * p.val_head_stride;
  const float k0 = __half2float(key[dim0]);
  const float k1 = __half2float(key[dim1]);
  const float v0 = __half2float(value[dim0]);
  const float v1 = __half2float(value[dim1]);
  const __half ks = __float2half_rn(fmaxf(
      warp_max(fmaxf(fabsf(k0), fabsf(k1))) / QUANT_MAX, MIN_SCALE));
  const __half vs = __float2half_rn(fmaxf(
      warp_max(fmaxf(fabsf(v0), fabsf(v1))) / QUANT_MAX, MIN_SCALE));
  const size_t cache_head =
      static_cast<size_t>(slot / mistralrs_qsa_i8g64::BLOCK_SIZE) * p.heads + head;
  const int cache_off = static_cast<int>(slot % mistralrs_qsa_i8g64::BLOCK_SIZE);
  uint8_t *kc = const_cast<uint8_t *>(mistralrs_qsa_i8g64::row(p.key_cache, cache_head, cache_off));
  uint8_t *vc =
      const_cast<uint8_t *>(mistralrs_qsa_i8g64::row(p.value_cache, cache_head, cache_off));
  if (lane == 0) {
    reinterpret_cast<__half *>(kc + mistralrs_qsa_i8g64::SCALE_OFFSET)[group] = ks;
    reinterpret_cast<__half *>(vc + mistralrs_qsa_i8g64::SCALE_OFFSET)[group] = vs;
  }
  reinterpret_cast<int8_t *>(kc)[dim0] =
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(k0, __half2float(ks))))));
  reinterpret_cast<int8_t *>(kc)[dim1] =
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(k1, __half2float(ks))))));
  reinterpret_cast<int8_t *>(vc)[dim0] =
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(v0, __half2float(vs))))));
  reinterpret_cast<int8_t *>(vc)[dim1] =
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(v1, __half2float(vs))))));
}

} // namespace int8_kv_write

extern "C" int32_t mistralrs_v100_qsa_int8_kv_write_strided(
    const MistralrsQsaInt8KvWriteParams *params, int64_t stream) {
  if (params == nullptr || params->heads < 1 || params->tokens < 0 || params->seq_len < 1) {
    return cudaErrorInvalidValue;
  }
  if (params->tokens == 0) {
    return cudaSuccess;
  }
  const dim3 grid(static_cast<unsigned int>(params->tokens),
                  static_cast<unsigned int>(params->heads));
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  int8_kv_write::qsa_int8_kv_write_strided_kernel<<<grid, int8_kv_write::WRITE_THREADS, 0, s>>>(
      *params);
  return cudaGetLastError();
}

struct MistralrsQsaPrepKvTailParams {
  const void *q_in;
  const void *k_in;
  const void *v_in;
  const void *q_weight;
  const void *k_weight;
  const void *cos;
  const void *sin;
  void *q_out;
  void *key_cache;
  void *value_cache;
  const int64_t *slot_mapping;
  int64_t q_seq_stride;
  int64_t q_tok_stride;
  int64_t q_head_stride;
  int64_t k_seq_stride;
  int64_t k_tok_stride;
  int64_t k_head_stride;
  int64_t v_seq_stride;
  int64_t v_tok_stride;
  int64_t v_head_stride;
  int64_t cos_seq_stride;
  int32_t n_seqs;
  int32_t q_len;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t half_rot;
  int32_t block_size;
  int32_t kv_mode;
  int32_t has_raw_tail;
  int32_t block_keys_i8;
  float q_eps;
  float k_eps;
  int32_t pad;
  MistralrsQsaRawTailSpecParams raw_tail;
};
constexpr size_t PREP_KV_TAIL_PARAMS_BYTES = 424;
static_assert(sizeof(MistralrsQsaPrepKvTailParams) == PREP_KV_TAIL_PARAMS_BYTES,
              "fused prep+kv+tail launch ABI");

namespace prep_kv_tail {

constexpr int PREP_WARPS = 4;
constexpr int PREP_THREADS = PREP_WARPS * WARP;
constexpr int KV_MODE_FP16_STD = 0;
constexpr int KV_MODE_FP16_FI = 1;
constexpr int KV_MODE_I8G64 = 2;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, off);
  }
  return v;
}

__device__ __forceinline__ void rms_norm_head_to_smem(
    const __half *src, const __half *weight, float eps, int group, int lane,
    int dim0, int dim1, float *sh_norm, float *sh_warp_ss) {
  const float x0 = __half2float(src[dim0]);
  const float x1 = __half2float(src[dim1]);
  const float ss = warp_sum(fmaf(x0, x0, x1 * x1));
  if (lane == 0) {
    sh_warp_ss[group] = ss;
  }
  __syncthreads();
  const float total = sh_warp_ss[0] + sh_warp_ss[1] + sh_warp_ss[2] + sh_warp_ss[3];
  const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(HEAD_DIM)) + eps);
  sh_norm[dim0] = x0 * inv_rms * __half2float(weight[dim0]);
  sh_norm[dim1] = x1 * inv_rms * __half2float(weight[dim1]);
  __syncthreads();
}

__device__ __forceinline__ __half apply_neox_rope_dim(
    const float *sh_norm, const __half *cos_row, const __half *sin_row, int dim, int half_rot) {
  float v = sh_norm[dim];
  if (dim < half_rot) {
    const float y = sh_norm[dim + half_rot];
    const float c = __half2float(cos_row[dim]);
    const float s = __half2float(sin_row[dim]);
    v = v * c - y * s;
  } else if (dim < 2 * half_rot) {
    const int r = dim - half_rot;
    const float x = sh_norm[r];
    const float c = __half2float(cos_row[r]);
    const float s = __half2float(sin_row[r]);
    v = v * c + x * s;
  }
  return __float2half_rn(v);
}

// Single-launch Q/K RMSNorm+RoPE, paged KV write (k_rot kept in regs), and optional raw_tail update.
template <int KV_MODE, bool TAIL_I8>
__global__ void __launch_bounds__(PREP_THREADS)
    qsa_prep_kv_tail_fused_kernel(MistralrsQsaPrepKvTailParams p) {
  __shared__ float sh_norm[HEAD_DIM];
  __shared__ float sh_warp_ss[PREP_WARPS];
  const int cta = static_cast<int>(blockIdx.x);
  const int n_tokens = p.n_seqs * p.q_len;
  const int q_ctas = n_tokens * p.n_q_heads;
  const int k_ctas = n_tokens * p.n_kv_heads;
  const int group = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int dim0 = group * mistralrs_qsa_i8g64::GROUP_SIZE + lane;
  const int dim1 = dim0 + WARP;

  if (cta < q_ctas) {
    const int token = cta / p.n_q_heads;
    const int head = cta - token * p.n_q_heads;
    const int seq = token / p.q_len;
    const int local = token - seq * p.q_len;
    const __half *q_src = static_cast<const __half *>(p.q_in) +
                          static_cast<int64_t>(seq) * p.q_seq_stride +
                          static_cast<int64_t>(local) * p.q_tok_stride +
                          static_cast<int64_t>(head) * p.q_head_stride;
    rms_norm_head_to_smem(q_src, static_cast<const __half *>(p.q_weight), p.q_eps, group, lane,
                          dim0, dim1, sh_norm, sh_warp_ss);
    const int64_t cs_off = static_cast<int64_t>(seq) * p.cos_seq_stride +
                           static_cast<int64_t>(local) * p.half_rot;
    const __half *cos_row = static_cast<const __half *>(p.cos) + cs_off;
    const __half *sin_row = static_cast<const __half *>(p.sin) + cs_off;
    const __half q0 = apply_neox_rope_dim(sh_norm, cos_row, sin_row, dim0, p.half_rot);
    const __half q1 = apply_neox_rope_dim(sh_norm, cos_row, sin_row, dim1, p.half_rot);
    const size_t dst_row =
        (static_cast<size_t>(seq) * p.n_q_heads + head) * p.q_len + local;
    __half *dst = static_cast<__half *>(p.q_out) + dst_row * HEAD_DIM;
    dst[dim0] = q0;
    dst[dim1] = q1;
    return;
  }

  if (cta < q_ctas + k_ctas) {
    const int k_idx = cta - q_ctas;
    const int token = k_idx / p.n_kv_heads;
    const int head = k_idx - token * p.n_kv_heads;
    const int64_t slot = p.slot_mapping[token];
    if (slot < 0) {
      return;
    }
    const int seq = token / p.q_len;
    const int local = token - seq * p.q_len;
    const __half *k_src = static_cast<const __half *>(p.k_in) +
                          static_cast<int64_t>(seq) * p.k_seq_stride +
                          static_cast<int64_t>(local) * p.k_tok_stride +
                          static_cast<int64_t>(head) * p.k_head_stride;
    rms_norm_head_to_smem(k_src, static_cast<const __half *>(p.k_weight), p.k_eps, group, lane,
                          dim0, dim1, sh_norm, sh_warp_ss);
    const int64_t cs_off = static_cast<int64_t>(seq) * p.cos_seq_stride +
                           static_cast<int64_t>(local) * p.half_rot;
    const __half *cos_row = static_cast<const __half *>(p.cos) + cs_off;
    const __half *sin_row = static_cast<const __half *>(p.sin) + cs_off;
    const __half k0_h = apply_neox_rope_dim(sh_norm, cos_row, sin_row, dim0, p.half_rot);
    const __half k1_h = apply_neox_rope_dim(sh_norm, cos_row, sin_row, dim1, p.half_rot);
    const __half *v_src = static_cast<const __half *>(p.v_in) +
                          static_cast<int64_t>(seq) * p.v_seq_stride +
                          static_cast<int64_t>(local) * p.v_tok_stride +
                          static_cast<int64_t>(head) * p.v_head_stride;
    const __half v0_h = v_src[dim0];
    const __half v1_h = v_src[dim1];

    if constexpr (KV_MODE == KV_MODE_I8G64) {
      const float k0 = __half2float(k0_h);
      const float k1 = __half2float(k1_h);
      const float v0 = __half2float(v0_h);
      const float v1 = __half2float(v1_h);
      const __half ks = __float2half_rn(fmaxf(
          int8_kv_write::warp_max(fmaxf(fabsf(k0), fabsf(k1))) / int8_kv_write::QUANT_MAX,
          int8_kv_write::MIN_SCALE));
      const __half vs = __float2half_rn(fmaxf(
          int8_kv_write::warp_max(fmaxf(fabsf(v0), fabsf(v1))) / int8_kv_write::QUANT_MAX,
          int8_kv_write::MIN_SCALE));
      const size_t cache_head =
          static_cast<size_t>(slot / mistralrs_qsa_i8g64::BLOCK_SIZE) * p.n_kv_heads + head;
      const int cache_off = static_cast<int>(slot % mistralrs_qsa_i8g64::BLOCK_SIZE);
      uint8_t *kc =
          const_cast<uint8_t *>(mistralrs_qsa_i8g64::row(p.key_cache, cache_head, cache_off));
      uint8_t *vc =
          const_cast<uint8_t *>(mistralrs_qsa_i8g64::row(p.value_cache, cache_head, cache_off));
      if (lane == 0) {
        reinterpret_cast<__half *>(kc + mistralrs_qsa_i8g64::SCALE_OFFSET)[group] = ks;
        reinterpret_cast<__half *>(vc + mistralrs_qsa_i8g64::SCALE_OFFSET)[group] = vs;
      }
      reinterpret_cast<int8_t *>(kc)[dim0] = static_cast<int8_t>(
          max(-127, min(127, __float2int_rn(__fdiv_rn(k0, __half2float(ks))))));
      reinterpret_cast<int8_t *>(kc)[dim1] = static_cast<int8_t>(
          max(-127, min(127, __float2int_rn(__fdiv_rn(k1, __half2float(ks))))));
      reinterpret_cast<int8_t *>(vc)[dim0] = static_cast<int8_t>(
          max(-127, min(127, __float2int_rn(__fdiv_rn(v0, __half2float(vs))))));
      reinterpret_cast<int8_t *>(vc)[dim1] = static_cast<int8_t>(
          max(-127, min(127, __float2int_rn(__fdiv_rn(v1, __half2float(vs))))));
    } else if constexpr (KV_MODE == KV_MODE_FP16_FI) {
      const int64_t blk = slot / p.block_size;
      const int64_t off = slot % p.block_size;
      const size_t base =
          ((static_cast<size_t>(blk) * p.n_kv_heads + head) * p.block_size + off) * HEAD_DIM;
      __half *kc = static_cast<__half *>(p.key_cache) + base;
      __half *vc = static_cast<__half *>(p.value_cache) + base;
      kc[dim0] = k0_h;
      kc[dim1] = k1_h;
      vc[dim0] = v0_h;
      vc[dim1] = v1_h;
    } else {
      const int64_t blk = slot / p.block_size;
      const int64_t off = slot % p.block_size;
      const size_t head_base = static_cast<size_t>(blk) * p.n_kv_heads + head;
      __half *kc = static_cast<__half *>(p.key_cache);
      __half *vc = static_cast<__half *>(p.value_cache);
      const size_t k0_idx =
          ((head_base * (HEAD_DIM / K_SPLIT) + (dim0 >> 3)) * p.block_size + off) * K_SPLIT +
          (dim0 & 7);
      const size_t k1_idx =
          ((head_base * (HEAD_DIM / K_SPLIT) + (dim1 >> 3)) * p.block_size + off) * K_SPLIT +
          (dim1 & 7);
      kc[k0_idx] = k0_h;
      kc[k1_idx] = k1_h;
      vc[(head_base * HEAD_DIM + dim0) * p.block_size + off] = v0_h;
      vc[(head_base * HEAD_DIM + dim1) * p.block_size + off] = v1_h;
    }
    return;
  }

  if (p.has_raw_tail == 0) {
    return;
  }
  const int seq = cta - q_ctas - k_ctas;
  if (seq >= p.raw_tail.layout.n_seqs) {
    return;
  }
  raw_tail_spec::apply_pending_seq<__half>(p.raw_tail, seq);
  __syncthreads();
  const int len = raw_tail_spec::rt_len_of(p.raw_tail.layout, seq);
  const int first = raw_tail_spec::rt_start_of(p.raw_tail.layout, seq);
  for (int local = group; local < len; local += PREP_WARPS) {
    raw_tail_spec::finalize_token_warp<__half, TAIL_I8>(p.raw_tail, seq, first + local, local, len,
                                                        lane);
  }
  __syncthreads();
  raw_tail_spec::save_or_update_seq<__half>(p.raw_tail, seq);
}

template <int KV_MODE>
void launch_prep_kv_tail_mode(const MistralrsQsaPrepKvTailParams &p, int total_ctas,
                              cudaStream_t s) {
  if (p.block_keys_i8 != 0) {
    qsa_prep_kv_tail_fused_kernel<KV_MODE, true><<<total_ctas, PREP_THREADS, 0, s>>>(p);
  } else {
    qsa_prep_kv_tail_fused_kernel<KV_MODE, false><<<total_ctas, PREP_THREADS, 0, s>>>(p);
  }
}

} // namespace prep_kv_tail

extern "C" int32_t mistralrs_v100_qsa_prep_kv_tail_fused(
    const MistralrsQsaPrepKvTailParams *params, int64_t stream) {
  if (params == nullptr || params->n_seqs < 0 || params->q_len < 1 || params->n_q_heads < 1 ||
      params->n_kv_heads < 1 || params->half_rot <= 0 || params->half_rot > 128 ||
      (params->half_rot % 4) != 0 || params->block_size < 1 ||
      params->kv_mode < prep_kv_tail::KV_MODE_FP16_STD ||
      params->kv_mode > prep_kv_tail::KV_MODE_I8G64 ||
      (params->kv_mode == prep_kv_tail::KV_MODE_I8G64 &&
       params->block_size != mistralrs_qsa_i8g64::BLOCK_SIZE)) {
    return cudaErrorInvalidValue;
  }
  if (params->n_seqs == 0) {
    return cudaSuccess;
  }
  if (params->has_raw_tail != 0) {
    if (params->raw_tail.half_rot <= 0 || params->raw_tail.half_rot > 64 ||
        (params->raw_tail.half_rot % 4) != 0 ||
        params->raw_tail.raw_key_stride < raw_tail_spec::INDEX_HEAD_DIM ||
        params->raw_tail.dtype != 0 || params->raw_tail.layout.seq_len != nullptr ||
        params->raw_tail.layout.tok_seq != nullptr ||
        params->raw_tail.layout.q_len > raw_tail_spec::FUSED_MAX_Q_LEN) {
      return cudaErrorInvalidValue;
    }
  }
  const int n_tokens = params->n_seqs * params->q_len;
  const int total_ctas =
      n_tokens * (params->n_q_heads + params->n_kv_heads) +
      (params->has_raw_tail != 0 ? params->raw_tail.layout.n_seqs : 0);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->kv_mode == prep_kv_tail::KV_MODE_I8G64) {
    prep_kv_tail::launch_prep_kv_tail_mode<prep_kv_tail::KV_MODE_I8G64>(*params, total_ctas, s);
  } else if (params->kv_mode == prep_kv_tail::KV_MODE_FP16_FI) {
    prep_kv_tail::launch_prep_kv_tail_mode<prep_kv_tail::KV_MODE_FP16_FI>(*params, total_ctas, s);
  } else {
    prep_kv_tail::launch_prep_kv_tail_mode<prep_kv_tail::KV_MODE_FP16_STD>(*params, total_ctas, s);
  }
  return cudaGetLastError();
}
