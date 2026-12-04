// The front of a MoE block's decode step on SM70: softmax top-k routing (v100_router_topk.cuh) alone or fused
// with the shared expert's down projection (W8 or F16), optional shared-gate sigmoid, and fast decode route binning.

#include "v100_dense_gemv.cuh"
#include "v100_router_topk.cuh"

namespace gemv = v100_gemv;
namespace router = v100_router;

namespace {

constexpr int FRONT_SLOTS_256 = 8;
constexpr int FRONT_SLOTS_512 = 16;
constexpr int FRONT_TC_WARPS = 8;
constexpr int FRONT_TC_THREADS = FRONT_TC_WARPS * router::WARP;
constexpr int FRONT_TC_MIN_BLOCKS = 3;
constexpr int FRONT_TC_ROWS = 32;
constexpr int FRONT_TC_TILE_ROWS = 16;
constexpr int FRONT_TC_ROW_BLOCKS = FRONT_TC_ROWS / FRONT_TC_TILE_ROWS;
constexpr int FRONT_TC_K_BLKS = FRONT_TC_WARPS / FRONT_TC_ROW_BLOCKS;
constexpr int FRONT_TC_K_QUAD_PAIRS = 2;
constexpr int FRONT_TC_K_SPLITS = FRONT_TC_K_BLKS * FRONT_TC_K_QUAD_PAIRS;
constexpr int FRONT_TC_TOKEN_COLS = 8;
constexpr int FRONT_TC_SEG = 128;
constexpr int FRONT_TC_PITCH = FRONT_TC_SEG + gemv::HALVES_PER_VEC;
constexpr int FRONT_TC_F16_VECS = FRONT_TC_SEG / gemv::HALVES_PER_VEC;
constexpr int FRONT_TC_W8_U4_ALIGN = 16;
constexpr int FRONT_TC_W8_U4_VECS = FRONT_TC_SEG / FRONT_TC_W8_U4_ALIGN;
constexpr int FRONT_TC_W_F16_LOADS = (FRONT_TC_ROWS * FRONT_TC_F16_VECS) / FRONT_TC_THREADS;
constexpr int FRONT_TC_W_U4_LOADS = (FRONT_TC_ROWS * FRONT_TC_W8_U4_VECS) / FRONT_TC_THREADS;
constexpr int FRONT_TC_X_VECS = FRONT_TC_TOKEN_COLS * FRONT_TC_F16_VECS;
constexpr int FRONT_TC_SLICE_HALVES = FRONT_TC_SEG / FRONT_TC_K_SPLITS;
constexpr int FRONT_TC_SLICE_VECS = FRONT_TC_SLICE_HALVES / gemv::HALVES_PER_VEC;
constexpr int FRONT_TC_STAGE_HALVES = (FRONT_TC_ROWS + FRONT_TC_TOKEN_COLS) * FRONT_TC_PITCH;
constexpr int PROJ_WARPS = 4;
constexpr int PROJ_THREADS = PROJ_WARPS * router::WARP;
constexpr int PROJ_MIN_BLOCKS = 3;
constexpr int PROJ_ROWS = 8;
constexpr int PROJ_TOKEN_COLS = 8;
constexpr int PROJ_SEG = 64;
constexpr int PROJ_PITCH = PROJ_SEG + gemv::HALVES_PER_VEC;
constexpr int PROJ_VECS_PER_SEG = PROJ_SEG / gemv::HALVES_PER_VEC;
constexpr int PROJ_ROWS_PER_LOAD = router::WARP / PROJ_VECS_PER_SEG;
constexpr int PROJ_LOADS_W_F16 = (PROJ_ROWS * PROJ_VECS_PER_SEG) / router::WARP;
constexpr int PROJ_LOADS_X = (PROJ_TOKEN_COLS * PROJ_VECS_PER_SEG) / router::WARP;
constexpr int PROJ_W8_U4_VECS = PROJ_SEG / FRONT_TC_W8_U4_ALIGN;
constexpr int PROJ_SLICE_HALVES = PROJ_SEG / 4;
constexpr int PROJ_SLICE_VECS = PROJ_SLICE_HALVES / gemv::HALVES_PER_VEC;
constexpr int PROJ_WARP_STAGE_HALVES = (PROJ_ROWS + PROJ_TOKEN_COLS) * PROJ_PITCH;
constexpr int PROJ_STAGE_HALVES = PROJ_WARPS * PROJ_WARP_STAGE_HALVES;
constexpr int PROJ_SHFL_QP0 = 4;
constexpr int PROJ_SHFL_QP1 = 8;

constexpr int DECODE_TILE_M = 8;
constexpr int FAST_BIN_MAX_WARPS = 8;
constexpr int FAST_BIN_MAX_EXPERTS = 512;
constexpr int FAST_BIN_MAX_ROUTES = 256;
constexpr int FAST_BIN_EXP_PER_THREAD = FAST_BIN_MAX_EXPERTS / FRONT_TC_THREADS;
constexpr uint32_t FAST_BIN_INVALID_U32 = 0xffffu;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;

constexpr unsigned int I8_SIGN_XOR = 0x80808080u;
constexpr unsigned int F16_EXP1024_PACKED = 0x64646464u;
constexpr unsigned int F16_BIAS1152_PACKED = 0x64806480u;
constexpr unsigned int PRMT_LO_PAIR = 0x5140u;
constexpr unsigned int PRMT_HI_PAIR = 0x7362u;

static_assert(router::ROWS_PER_BLOCK * router::WARP == gemv::GEMV_THREADS,
              "a routing block and a GEMV block must have the same thread count");
static_assert(FRONT_TC_ROW_BLOCKS * FRONT_TC_K_BLKS == FRONT_TC_WARPS, "TC front warps cover row and K blocks");
static_assert(FRONT_TC_W_F16_LOADS * FRONT_TC_THREADS == FRONT_TC_ROWS * FRONT_TC_F16_VECS,
              "TC front F16 weight loads split evenly");
static_assert(FRONT_TC_W_U4_LOADS * FRONT_TC_THREADS == FRONT_TC_ROWS * FRONT_TC_W8_U4_VECS,
              "TC front W8 uint4 weight loads split evenly");
static_assert(FRONT_TC_X_VECS <= FRONT_TC_THREADS, "TC front X tile loads in one pass");
static_assert(FRONT_TC_SLICE_VECS * FRONT_TC_K_SPLITS == FRONT_TC_F16_VECS, "TC front K slice splits evenly");
static_assert(FRONT_TC_K_SPLITS * FRONT_TC_TOKEN_COLS * FRONT_TC_ROWS * sizeof(float) <=
                  FRONT_TC_STAGE_HALVES * sizeof(__half),
              "TC front partial sums fit inside stage shared memory");
static_assert(FAST_BIN_EXP_PER_THREAD * FRONT_TC_THREADS == FAST_BIN_MAX_EXPERTS,
              "fast bin experts split evenly across threads");
static_assert(PROJ_LOADS_W_F16 * router::WARP == PROJ_ROWS * PROJ_VECS_PER_SEG, "mixed proj F16 W splits evenly");
static_assert(PROJ_ROWS * PROJ_W8_U4_VECS == router::WARP, "mixed proj W8 uint4 loads 1 vec per lane");
static_assert(PROJ_LOADS_X * router::WARP == PROJ_TOKEN_COLS * PROJ_VECS_PER_SEG, "mixed proj X splits evenly");
static_assert(PROJ_WARPS * PROJ_TOKEN_COLS * PROJ_ROWS * sizeof(float) <= PROJ_STAGE_HALVES * sizeof(__half),
              "mixed proj partials fit inside stage shared memory");

// Matches MoeDecodeTile in v100_nvfp4_moe.cu and v100_fp8_moe.cu.
struct __align__(16) MoeDecodeTile {
  int32_t expert;
  int32_t count;
  uint16_t routes[DECODE_TILE_M];
  uint32_t pad[2];
};
static_assert(sizeof(MoeDecodeTile) == 32, "32B decode tile");

struct __align__(16) FastBinSmem {
  uint16_t warp_counts[FAST_BIN_MAX_WARPS * FAST_BIN_MAX_EXPERTS];
  uint16_t exp_route_base[FAST_BIN_MAX_EXPERTS];
  uint16_t ids[FAST_BIN_MAX_ROUTES];
  uint8_t local_rank[FAST_BIN_MAX_ROUTES];
  uint16_t sorted_routes[FAST_BIN_MAX_ROUTES];
  uint16_t tile_exp[FAST_BIN_MAX_ROUTES];
  uint16_t tile_off[FAST_BIN_MAX_ROUTES];
  uint8_t tile_cnt[FAST_BIN_MAX_ROUTES];
  int32_t warp_routes[FAST_BIN_MAX_WARPS];
  int32_t warp_tiles[FAST_BIN_MAX_WARPS];
  int32_t total_tiles;
};

union __align__(16) FrontTcSmem {
  FastBinSmem bin;
  __half stage[FRONT_TC_STAGE_HALVES];
};
static_assert(sizeof(FrontTcSmem) <= 16 * 1024, "FrontTcSmem fits 3+ CTAs per SM on SM70");

__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ int slot_of(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int acc_col(int lane, int i) { return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4; }
__device__ __forceinline__ int tile_row_of(int qp_row, int slot) { return (slot & 3) + 4 * qp_row + 8 * (slot >> 2); }

__device__ __forceinline__ uint4 unpack_i8x8_to_f16(uint2 qw) {
  const uint32_t ux = qw.x ^ I8_SIGN_XOR;
  const uint32_t uy = qw.y ^ I8_SIGN_XOR;
  const uint32_t h0_u = __byte_perm(ux, F16_EXP1024_PACKED, PRMT_LO_PAIR);
  const uint32_t h1_u = __byte_perm(ux, F16_EXP1024_PACKED, PRMT_HI_PAIR);
  const uint32_t h2_u = __byte_perm(uy, F16_EXP1024_PACKED, PRMT_LO_PAIR);
  const uint32_t h3_u = __byte_perm(uy, F16_EXP1024_PACKED, PRMT_HI_PAIR);
  const uint32_t bias_u = F16_BIAS1152_PACKED;
  const __half2 bias = *reinterpret_cast<const __half2 *>(&bias_u);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
  h[0] = __hsub2(*reinterpret_cast<const __half2 *>(&h0_u), bias);
  h[1] = __hsub2(*reinterpret_cast<const __half2 *>(&h1_u), bias);
  h[2] = __hsub2(*reinterpret_cast<const __half2 *>(&h2_u), bias);
  h[3] = __hsub2(*reinterpret_cast<const __half2 *>(&h3_u), bias);
  return out;
}

__device__ __forceinline__ unsigned int match_same_u32(unsigned int mask, uint32_t val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  return __match_any_sync(mask, val);
#else
  unsigned int peers = 0u;
  unsigned int rem = mask;
  while (rem != 0u) {
    const int src = __ffs(rem) - 1;
    const uint32_t leader_val = __shfl_sync(mask, val, src);
    const unsigned int eq = __ballot_sync(mask, val == leader_val);
    if (val == leader_val) {
      peers = eq;
    }
    rem &= ~eq;
  }
  return peers;
#endif
}

__device__ __forceinline__ float sigmoid_f16(const __half *p) {
  const float gl = __half2float(__ldg(p));
  return 1.0f / (1.0f + __expf(-gl));
}

template <int SLOTS>
__global__ void __launch_bounds__(router::ROWS_PER_BLOCK *router::WARP)
    router_topk_softmax_kernel(router::RouterArgs args, const __half *__restrict__ shared_gate_logits,
                               int shared_gate_ld, float *__restrict__ shared_gate_sigmoid) {
  const int row = blockIdx.x * router::ROWS_PER_BLOCK + threadIdx.y;
  if (row < args.n_rows) {
    router::router_topk_row<SLOTS>(args, row, threadIdx.x);
    if (shared_gate_logits != nullptr && threadIdx.x == 0) {
      shared_gate_sigmoid[row] = sigmoid_f16(shared_gate_logits + static_cast<size_t>(row) * shared_gate_ld);
    }
  }
}

template <int SLOTS>
cudaError_t launch_router(const router::RouterArgs &args, const __half *shared_gate_logits, int shared_gate_ld,
                          float *shared_gate_sigmoid, cudaStream_t stream) {
  const dim3 block(router::WARP, router::ROWS_PER_BLOCK);
  router_topk_softmax_kernel<SLOTS>
      <<<(args.n_rows + router::ROWS_PER_BLOCK - 1) / router::ROWS_PER_BLOCK, block, 0, stream>>>(
          args, shared_gate_logits, shared_gate_ld, shared_gate_sigmoid);
  return cudaGetLastError();
}

template <int LANES>
__device__ __forceinline__ void w8_glu_gemv_m1_block(gemv::XRows xr, const int8_t *__restrict__ w,
                                                     const float *__restrict__ scales, __half *__restrict__ y, int n,
                                                     int k, int block) {
  constexpr int ROWS_PER_BLOCK = gemv::GEMV_THREADS / LANES;
  constexpr int IN_FLIGHT = gemv::VECS_IN_FLIGHT;
  const int row = block * ROWS_PER_BLOCK + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  const bool valid = row < n;
  const int k_vecs = k / gemv::HALVES_PER_VEC;
  const uint2 *wr = reinterpret_cast<const uint2 *>(w + static_cast<size_t>(valid ? row : 0) * k);

  float acc = 0.0f;
  for (int base = 0; base < k_vecs; base += LANES * IN_FLIGHT) {
    uint2 wv[IN_FLIGHT];
    uint4 xv[IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
        xv[v] = gemv::load_x<true>(xr, 0, c);
      }
    }
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        acc += gemv::dot8(unpack_i8x8_to_f16(wv[v]), xv[v]);
      }
    }
  }
#pragma unroll
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    acc += __shfl_xor_sync(gemv::FULL_MASK, acc, offset);
  }
  if (valid && lane == 0) {
    y[row] = __float2half_rn(acc * scales[row]);
  }
}

template <int SLOTS, int LANES, bool W8>
__global__ void __launch_bounds__(gemv::GEMV_THREADS)
    moe_front_m1_kernel(router::RouterArgs args, gemv::XRows xr, const void *__restrict__ w,
                        const float *__restrict__ w_scales, SplitOut out,
                        const __half *__restrict__ shared_gate_logits, float *__restrict__ shared_gate_sigmoid, int n,
                        int k) {
  if (blockIdx.x == 0) {
    if (threadIdx.x < router::WARP) {
      router::router_topk_row<SLOTS>(args, 0, threadIdx.x);
      if (shared_gate_logits != nullptr && threadIdx.x == 0) {
        shared_gate_sigmoid[0] = sigmoid_f16(shared_gate_logits);
      }
    }
    return;
  }
  if constexpr (W8) {
    w8_glu_gemv_m1_block<LANES>(xr, static_cast<const int8_t *>(w), w_scales, out.ptr[0], n, k,
                                static_cast<int>(blockIdx.x) - 1);
  } else {
    gemv::dense_gemv_block<LANES, 1, true>(xr, static_cast<const __half *>(w), nullptr, out, n, k,
                                           static_cast<int>(blockIdx.x) - 1);
  }
}

// Fast expert-major decode route binner specialized for routes <= 256 and experts <= 512 inside CTA 0.
__device__ __forceinline__ void fast_bin_decode_routes(int routes, int experts, MoeDecodeTile *__restrict__ tiles,
                                                       int32_t *__restrict__ num_tiles_out, FastBinSmem &s) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / router::WARP;
  const int lane = tid % router::WARP;
  const int active_warps = (routes + router::WARP - 1) / router::WARP;

  if (warp < active_warps) {
    const int r = warp * router::WARP + lane;
    const bool valid = r < routes;
    const uint32_t e = valid ? static_cast<uint32_t>(s.ids[r]) : FAST_BIN_INVALID_U32;
    const unsigned int active = __ballot_sync(router::FULL_MASK, valid);
    if (valid) {
      const unsigned int peers = match_same_u32(active, e);
      const int peer_rank = __popc(peers & ((1u << lane) - 1u));
      const int leader = __ffs(peers) - 1;
      if (lane == leader) {
        s.warp_counts[warp * experts + e] = static_cast<uint16_t>(__popc(peers));
      }
      s.local_rank[r] = static_cast<uint8_t>(peer_rank);
    }
  }
  __syncthreads();

  int cnt[FAST_BIN_EXP_PER_THREAD];
  int ntiles[FAST_BIN_EXP_PER_THREAD];
  int my_routes = 0;
  int my_tiles = 0;
#pragma unroll
  for (int j = 0; j < FAST_BIN_EXP_PER_THREAD; ++j) {
    const int e = tid * FAST_BIN_EXP_PER_THREAD + j;
    int sum = 0;
    if (e < experts) {
      for (int w = 0; w < active_warps; ++w) {
        const uint16_t wc = s.warp_counts[w * experts + e];
        s.warp_counts[w * experts + e] = static_cast<uint16_t>(sum);
        sum += wc;
      }
    }
    cnt[j] = sum;
    ntiles[j] = (sum + DECODE_TILE_M - 1) / DECODE_TILE_M;
    my_routes += sum;
    my_tiles += ntiles[j];
  }

  int route_inc = my_routes;
  int tile_inc = my_tiles;
#pragma unroll
  for (int offset = 1; offset < router::WARP; offset <<= 1) {
    const int r_up = __shfl_up_sync(router::FULL_MASK, route_inc, offset);
    const int t_up = __shfl_up_sync(router::FULL_MASK, tile_inc, offset);
    if (lane >= offset) {
      route_inc += r_up;
      tile_inc += t_up;
    }
  }
  if (lane == router::WARP - 1) {
    s.warp_routes[warp] = route_inc;
    s.warp_tiles[warp] = tile_inc;
  }
  __syncthreads();

  int r_cur = route_inc - my_routes;
  int t_cur = tile_inc - my_tiles;
#pragma unroll
  for (int w = 0; w < FAST_BIN_MAX_WARPS; ++w) {
    if (w < warp) {
      r_cur += s.warp_routes[w];
      t_cur += s.warp_tiles[w];
    }
  }
  if (tid == FRONT_TC_THREADS - 1) {
    const int total = t_cur + my_tiles;
    s.total_tiles = total;
    *num_tiles_out = total;
  }

#pragma unroll
  for (int j = 0; j < FAST_BIN_EXP_PER_THREAD; ++j) {
    const int e = tid * FAST_BIN_EXP_PER_THREAD + j;
    const int c = cnt[j];
    if (c > 0) {
      s.exp_route_base[e] = static_cast<uint16_t>(r_cur);
      int rem = c;
      int roff = r_cur;
      for (int ti = 0; ti < ntiles[j]; ++ti) {
        const int tc = rem < DECODE_TILE_M ? rem : DECODE_TILE_M;
        s.tile_exp[t_cur + ti] = static_cast<uint16_t>(e);
        s.tile_off[t_cur + ti] = static_cast<uint16_t>(roff);
        s.tile_cnt[t_cur + ti] = static_cast<uint8_t>(tc);
        roff += DECODE_TILE_M;
        rem -= DECODE_TILE_M;
      }
      r_cur += c;
      t_cur += ntiles[j];
    }
  }
  __syncthreads();

  if (tid < routes) {
    const uint16_t e = s.ids[tid];
    const uint16_t rk = s.warp_counts[warp * experts + e] + static_cast<uint16_t>(s.local_rank[tid]);
    s.sorted_routes[s.exp_route_base[e] + rk] = static_cast<uint16_t>(tid);
  }
  __syncthreads();

  const int total_vecs = s.total_tiles * 2;
  uint4 *dst_vecs = reinterpret_cast<uint4 *>(tiles);
  for (int v = tid; v < total_vecs; v += FRONT_TC_THREADS) {
    const int t = v >> 1;
    const int cnt_t = s.tile_cnt[t];
    const uint16_t *rp = s.sorted_routes + s.tile_off[t];
    if ((v & 1) == 0) {
      const uint32_t r0 = 0 < cnt_t ? rp[0] : 0u;
      const uint32_t r1 = 1 < cnt_t ? rp[1] : 0u;
      const uint32_t r2 = 2 < cnt_t ? rp[2] : 0u;
      const uint32_t r3 = 3 < cnt_t ? rp[3] : 0u;
      dst_vecs[v] = make_uint4(s.tile_exp[t], static_cast<uint32_t>(cnt_t), r0 | (r1 << 16), r2 | (r3 << 16));
    } else {
      const uint32_t r4 = 4 < cnt_t ? rp[4] : 0u;
      const uint32_t r5 = 5 < cnt_t ? rp[5] : 0u;
      const uint32_t r6 = 6 < cnt_t ? rp[6] : 0u;
      const uint32_t r7 = 7 < cnt_t ? rp[7] : 0u;
      dst_vecs[v] = make_uint4(r4 | (r5 << 16), r6 | (r7 << 16), 0u, 0u);
    }
  }
}

// CTA 0 runs router top-k + shared-gate sigmoid + fast decode binning in parallel with CTAs 1..N running TC shared_down.
template <int SLOTS, bool W8, bool W8_U4>
__global__ void __launch_bounds__(FRONT_TC_THREADS, FRONT_TC_MIN_BLOCKS)
    moe_front_tc_kernel(router::RouterArgs args, gemv::XRows xr, const void *__restrict__ w,
                        const float *__restrict__ w_scales, __half *__restrict__ y,
                        const __half *__restrict__ shared_gate_logits, int shared_gate_ld,
                        float *__restrict__ shared_gate_sigmoid, MoeDecodeTile *__restrict__ tiles,
                        int32_t *__restrict__ num_tiles, int n, int k) {
  __shared__ FrontTcSmem smem;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / router::WARP;
  const int lane = tid % router::WARP;

  if (blockIdx.x == 0) {
    if (warp < args.n_rows) {
      router::router_topk_row<SLOTS>(args, warp, lane);
      if (shared_gate_logits != nullptr && lane == 0) {
        shared_gate_sigmoid[warp] = sigmoid_f16(shared_gate_logits + static_cast<size_t>(warp) * shared_gate_ld);
      }
      if (tiles != nullptr && num_tiles != nullptr && lane < args.top_k) {
        smem.bin.ids[warp * args.top_k + lane] =
            static_cast<uint16_t>(args.ids[static_cast<size_t>(warp) * args.top_k + lane]);
      }
    }
    if (tiles == nullptr || num_tiles == nullptr) {
      return;
    }
    const int routes = args.n_rows * args.top_k;
    const int active_warps = (routes + router::WARP - 1) / router::WARP;
    const int wc_vecs = (active_warps * args.n_experts + gemv::HALVES_PER_VEC - 1) / gemv::HALVES_PER_VEC;
    for (int v = tid; v < wc_vecs; v += FRONT_TC_THREADS) {
      reinterpret_cast<uint4 *>(smem.bin.warp_counts)[v] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    fast_bin_decode_routes(routes, args.n_experts, tiles, num_tiles, smem.bin);
    return;
  }

  __half *w_sh = smem.stage;
  __half *x_sh = smem.stage + FRONT_TC_ROWS * FRONT_TC_PITCH;
  const int r_blk = warp % FRONT_TC_ROW_BLOCKS;
  const int k_blk = warp / FRONT_TC_ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int qp_row = quad_pair & 1;
  const int qp_k = quad_pair >> 1;
  const int k_split = k_blk * FRONT_TC_K_QUAD_PAIRS + qp_k;
  const int slot = slot_of(lane);
  const int tile_base = (static_cast<int>(blockIdx.x) - 1) * FRONT_TC_ROWS;
  const int tokens = args.n_rows;
  const int segments = (k + FRONT_TC_SEG - 1) / FRONT_TC_SEG;

  float acc[8] = {};
  uint4 w_f16[FRONT_TC_W_F16_LOADS];
  uint2 w_i8_u2[FRONT_TC_W_F16_LOADS];
  uint4 w_i8_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xv = make_uint4(0u, 0u, 0u, 0u);

  const auto load_raw = [&](int seg) {
    if constexpr (W8 && W8_U4) {
      const int w_r = tid / FRONT_TC_W8_U4_VECS;
      const int w_vec = tid % FRONT_TC_W8_U4_VECS;
      const int w_col = seg * FRONT_TC_SEG + w_vec * FRONT_TC_W8_U4_ALIGN;
      if (w_col < k) {
        const int row = min(tile_base + w_r, n - 1);
        const int8_t *wi = static_cast<const int8_t *>(w);
        w_i8_u4 = __ldcs(reinterpret_cast<const uint4 *>(wi + static_cast<size_t>(row) * k + w_col));
      } else {
        w_i8_u4 = make_uint4(0u, 0u, 0u, 0u);
      }
    } else if constexpr (W8) {
      const int8_t *wi = static_cast<const int8_t *>(w);
#pragma unroll
      for (int m = 0; m < FRONT_TC_W_F16_LOADS; ++m) {
        const int wi_idx = tid + m * FRONT_TC_THREADS;
        const int w_r = wi_idx / FRONT_TC_F16_VECS;
        const int w_vec = wi_idx % FRONT_TC_F16_VECS;
        const int w_col = seg * FRONT_TC_SEG + w_vec * gemv::HALVES_PER_VEC;
        if (w_col < k) {
          const int row = min(tile_base + w_r, n - 1);
          w_i8_u2[m] = __ldcs(reinterpret_cast<const uint2 *>(wi + static_cast<size_t>(row) * k + w_col));
        } else {
          w_i8_u2[m] = make_uint2(0u, 0u);
        }
      }
    } else {
      const __half *wh = static_cast<const __half *>(w);
#pragma unroll
      for (int m = 0; m < FRONT_TC_W_F16_LOADS; ++m) {
        const int wi_idx = tid + m * FRONT_TC_THREADS;
        const int w_r = wi_idx / FRONT_TC_F16_VECS;
        const int w_vec = wi_idx % FRONT_TC_F16_VECS;
        const int w_col = seg * FRONT_TC_SEG + w_vec * gemv::HALVES_PER_VEC;
        if (w_col < k) {
          const int row = min(tile_base + w_r, n - 1);
          w_f16[m] = __ldcs(reinterpret_cast<const uint4 *>(wh + static_cast<size_t>(row) * k + w_col));
        } else {
          w_f16[m] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < FRONT_TC_X_VECS) {
      const int tok = min(tid / FRONT_TC_F16_VECS, tokens - 1);
      const int x_vec = tid % FRONT_TC_F16_VECS;
      const int x_col = seg * FRONT_TC_SEG + x_vec * gemv::HALVES_PER_VEC;
      xv = x_col < k ? gemv::load_x<true>(xr, tok, x_col / gemv::HALVES_PER_VEC) : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto store = [&]() {
    if constexpr (W8 && W8_U4) {
      const int w_r = tid / FRONT_TC_W8_U4_VECS;
      const int w_vec = tid % FRONT_TC_W8_U4_VECS;
      uint4 *dst = reinterpret_cast<uint4 *>(w_sh + w_r * FRONT_TC_PITCH + w_vec * FRONT_TC_W8_U4_ALIGN);
      dst[0] = unpack_i8x8_to_f16(make_uint2(w_i8_u4.x, w_i8_u4.y));
      dst[1] = unpack_i8x8_to_f16(make_uint2(w_i8_u4.z, w_i8_u4.w));
    } else if constexpr (W8) {
#pragma unroll
      for (int m = 0; m < FRONT_TC_W_F16_LOADS; ++m) {
        const int wi_idx = tid + m * FRONT_TC_THREADS;
        const int w_r = wi_idx / FRONT_TC_F16_VECS;
        const int w_vec = wi_idx % FRONT_TC_F16_VECS;
        *reinterpret_cast<uint4 *>(w_sh + w_r * FRONT_TC_PITCH + w_vec * gemv::HALVES_PER_VEC) =
            unpack_i8x8_to_f16(w_i8_u2[m]);
      }
    } else {
#pragma unroll
      for (int m = 0; m < FRONT_TC_W_F16_LOADS; ++m) {
        const int wi_idx = tid + m * FRONT_TC_THREADS;
        const int w_r = wi_idx / FRONT_TC_F16_VECS;
        const int w_vec = wi_idx % FRONT_TC_F16_VECS;
        *reinterpret_cast<uint4 *>(w_sh + w_r * FRONT_TC_PITCH + w_vec * gemv::HALVES_PER_VEC) = w_f16[m];
      }
    }
    if (tid < FRONT_TC_X_VECS) {
      const int tok = tid / FRONT_TC_F16_VECS;
      const int x_vec = tid % FRONT_TC_F16_VECS;
      *reinterpret_cast<uint4 *>(x_sh + tok * FRONT_TC_PITCH + x_vec * gemv::HALVES_PER_VEC) = xv;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_offset = k_split * FRONT_TC_SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * FRONT_TC_TILE_ROWS + tile_row_of(qp_row, slot)) * FRONT_TC_PITCH + k_offset;
  const __half *b_row = x_sh + slot * FRONT_TC_PITCH + k_offset;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < FRONT_TC_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }

  __syncthreads();
  float *partial = reinterpret_cast<float *>(smem.stage);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = r_blk * FRONT_TC_TILE_ROWS + tile_row_of(qp_row, acc_row(lane, i));
    const int t = acc_col(lane, i);
    partial[(k_split * FRONT_TC_TOKEN_COLS + t) * FRONT_TC_ROWS + r] = acc[i];
  }
  __syncthreads();

  const int r = tid % FRONT_TC_ROWS;
  const int t = tid / FRONT_TC_ROWS;
  const int row = tile_base + r;
  if (row >= n || t >= tokens) {
    return;
  }
  float sum = partial[t * FRONT_TC_ROWS + r];
#pragma unroll
  for (int ks = 1; ks < FRONT_TC_K_SPLITS; ++ks) {
    sum += partial[(ks * FRONT_TC_TOKEN_COLS + t) * FRONT_TC_ROWS + r];
  }
  if constexpr (W8) {
    sum *= w_scales[row];
  }
  y[static_cast<size_t>(t) * n + row] = __float2half_rn(sum);
}

// Single-launch mixed precision front projection (M=1): F16 router (+ optional shared_gate) and W8 shared_gate_up.
template <int LANES>
__global__ void __launch_bounds__(gemv::GEMV_THREADS)
    moe_front_proj_mixed_m1_kernel(const __half *__restrict__ x, const __half *__restrict__ router_w,
                                   const __half *__restrict__ shared_gate_w, const int8_t *__restrict__ gu_w_i8,
                                   const float *__restrict__ gu_scales, __half *__restrict__ router_out,
                                   __half *__restrict__ shared_gate_out, __half *__restrict__ gu_out, int n_experts,
                                   int n_gu, int k, int grid_f16) {
  constexpr int ROWS_PER_BLOCK = gemv::GEMV_THREADS / LANES;
  constexpr int IN_FLIGHT = gemv::VECS_IN_FLIGHT;
  const int lane = static_cast<int>(threadIdx.x) % LANES;
  const int row_in_blk = static_cast<int>(threadIdx.x) / LANES;
  const int k_vecs = k / gemv::HALVES_PER_VEC;
  const uint4 *xv_base = reinterpret_cast<const uint4 *>(x);
  const int blk = static_cast<int>(blockIdx.x);

  if (blk < grid_f16) {
    const int n_f16 = n_experts + (shared_gate_w != nullptr ? 1 : 0);
    const int row = blk * ROWS_PER_BLOCK + row_in_blk;
    const bool valid = row < n_f16;
    const __half *wr_h =
        (row < n_experts) ? (router_w + static_cast<size_t>(row) * k)
                          : ((row == n_experts && shared_gate_w != nullptr) ? shared_gate_w : router_w);
    const uint4 *wr = reinterpret_cast<const uint4 *>(wr_h);
    float acc = 0.0f;
    for (int base = 0; base < k_vecs; base += LANES * IN_FLIGHT) {
      uint4 wv[IN_FLIGHT];
      uint4 xv[IN_FLIGHT];
#pragma unroll
      for (int v = 0; v < IN_FLIGHT; ++v) {
        const int c = base + lane + v * LANES;
        if (valid && c < k_vecs) {
          wv[v] = __ldg(wr + c);
          xv[v] = __ldg(xv_base + c);
        }
      }
#pragma unroll
      for (int v = 0; v < IN_FLIGHT; ++v) {
        const int c = base + lane + v * LANES;
        if (valid && c < k_vecs) {
          acc += gemv::dot8(wv[v], xv[v]);
        }
      }
    }
#pragma unroll
    for (int offset = LANES / 2; offset > 0; offset /= 2) {
      acc += __shfl_xor_sync(gemv::FULL_MASK, acc, offset);
    }
    if (valid && lane == 0) {
      if (row < n_experts) {
        router_out[row] = __float2half_rn(acc);
      } else if (shared_gate_out != nullptr) {
        shared_gate_out[0] = __float2half_rn(acc);
      }
    }
    return;
  }

  const int row = (blk - grid_f16) * ROWS_PER_BLOCK + row_in_blk;
  const bool valid = row < n_gu;
  const uint2 *wr = reinterpret_cast<const uint2 *>(gu_w_i8 + static_cast<size_t>(valid ? row : 0) * k);
  float acc = 0.0f;
  for (int base = 0; base < k_vecs; base += LANES * IN_FLIGHT) {
    uint2 wv[IN_FLIGHT];
    uint4 xv[IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
        xv[v] = __ldg(xv_base + c);
      }
    }
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        acc += gemv::dot8(unpack_i8x8_to_f16(wv[v]), xv[v]);
      }
    }
  }
#pragma unroll
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    acc += __shfl_xor_sync(gemv::FULL_MASK, acc, offset);
  }
  if (valid && lane == 0) {
    gu_out[row] = __float2half_rn(acc * gu_scales[row]);
  }
}

// Single-launch mixed precision front projection (M in 2..=8): F16 router (+ optional shared_gate) and W8 shared_gate_up.
template <bool W8_U4>
__global__ void __launch_bounds__(PROJ_THREADS, PROJ_MIN_BLOCKS)
    moe_front_proj_mixed_tc8_kernel(const __half *__restrict__ x, const __half *__restrict__ router_w,
                                    const __half *__restrict__ shared_gate_w, const int8_t *__restrict__ gu_w_i8,
                                    const float *__restrict__ gu_scales, __half *__restrict__ router_out,
                                    __half *__restrict__ shared_gate_out, __half *__restrict__ gu_out, int tokens,
                                    int n_experts, int n_gu, int k, int grid_f16) {
  __shared__ __align__(16) __half stage[PROJ_STAGE_HALVES];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / router::WARP;
  const int lane = tid % router::WARP;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  __half *w_tile = stage + warp * PROJ_WARP_STAGE_HALVES;
  __half *x_tile = w_tile + PROJ_ROWS * PROJ_PITCH;
  const int load_row = lane / PROJ_VECS_PER_SEG;
  const int load_vec = lane % PROJ_VECS_PER_SEG;
  const int blk = static_cast<int>(blockIdx.x);
  const bool is_w8 = blk >= grid_f16;

  const int segments = (k + PROJ_SEG - 1) / PROJ_SEG;
  const int per_warp = segments / PROJ_WARPS;
  const int extra = segments % PROJ_WARPS;
  const int first = warp * per_warp + (warp < extra ? warp : extra);
  const int count = per_warp + (warp < extra ? 1 : 0);

  const int k_offset = quad_pair * PROJ_SLICE_HALVES;
  const __half *a_row = w_tile + slot * PROJ_PITCH + k_offset;
  const __half *b_row = x_tile + slot * PROJ_PITCH + k_offset;

  float acc[8] = {};
  uint4 xv[PROJ_LOADS_X];

  if (!is_w8) {
    const int tile_base = blk * PROJ_ROWS;
    uint4 w_f16[PROJ_LOADS_W_F16];
    const auto load_f16 = [&](int seg) {
      const int col = seg * PROJ_SEG + load_vec * gemv::HALVES_PER_VEC;
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_W_F16; ++m) {
        const int r_abs = tile_base + load_row + PROJ_ROWS_PER_LOAD * m;
        if (col < k && r_abs < n_experts) {
          w_f16[m] = __ldg(reinterpret_cast<const uint4 *>(router_w + static_cast<size_t>(r_abs) * k + col));
        } else if (col < k && r_abs == n_experts && shared_gate_w != nullptr) {
          w_f16[m] = __ldg(reinterpret_cast<const uint4 *>(shared_gate_w + col));
        } else {
          w_f16[m] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_X; ++m) {
        const int tok = min(load_row + PROJ_ROWS_PER_LOAD * m, tokens - 1);
        xv[m] = col < k ? __ldg(reinterpret_cast<const uint4 *>(x + static_cast<size_t>(tok) * k + col))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    const auto store_f16 = [&]() {
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_W_F16; ++m) {
        *reinterpret_cast<uint4 *>(w_tile + (load_row + PROJ_ROWS_PER_LOAD * m) * PROJ_PITCH +
                                   load_vec * gemv::HALVES_PER_VEC) = w_f16[m];
      }
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_X; ++m) {
        *reinterpret_cast<uint4 *>(x_tile + (load_row + PROJ_ROWS_PER_LOAD * m) * PROJ_PITCH +
                                   load_vec * gemv::HALVES_PER_VEC) = xv[m];
      }
    };
    if (count > 0) {
      load_f16(first);
    }
    for (int i = 0; i < count; ++i) {
      __syncwarp();
      store_f16();
      __syncwarp();
      if (i + 1 < count) {
        load_f16(first + i + 1);
      }
#pragma unroll
      for (int c = 0; c < PROJ_SLICE_VECS; ++c) {
        const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * gemv::HALVES_PER_VEC);
        const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * gemv::HALVES_PER_VEC);
        mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
        mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
      }
    }
#pragma unroll
    for (int i = 0; i < PROJ_ROWS; ++i) {
      acc[i] += __shfl_xor_sync(gemv::FULL_MASK, acc[i], PROJ_SHFL_QP0);
      acc[i] += __shfl_xor_sync(gemv::FULL_MASK, acc[i], PROJ_SHFL_QP1);
    }
    __syncthreads();
    float *partial = reinterpret_cast<float *>(stage);
    if (quad_pair == 0) {
#pragma unroll
      for (int i = 0; i < PROJ_ROWS; ++i) {
        partial[(warp * PROJ_TOKEN_COLS + acc_col(lane, i)) * PROJ_ROWS + acc_row(lane, i)] = acc[i];
      }
    }
    __syncthreads();
    if (tid < PROJ_TOKEN_COLS * PROJ_ROWS) {
      const int r = tid % PROJ_ROWS;
      const int t = tid / PROJ_ROWS;
      const int row = tile_base + r;
      if (t >= tokens) {
        return;
      }
      float sum = 0.0f;
#pragma unroll
      for (int ks = 0; ks < PROJ_WARPS; ++ks) {
        sum += partial[(ks * PROJ_TOKEN_COLS + t) * PROJ_ROWS + r];
      }
      if (row < n_experts) {
        router_out[static_cast<size_t>(t) * n_experts + row] = __float2half_rn(sum);
      } else if (row == n_experts && shared_gate_out != nullptr) {
        shared_gate_out[t] = __float2half_rn(sum);
      }
    }
    return;
  }

  const int tile_base = (blk - grid_f16) * PROJ_ROWS;
  const int w8_r = lane / PROJ_W8_U4_VECS;
  const int w8_vec = lane % PROJ_W8_U4_VECS;
  uint4 w_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint2 w_u2[PROJ_LOADS_W_F16];
  const auto load_w8 = [&](int seg) {
    if constexpr (W8_U4) {
      const int col = seg * PROJ_SEG + w8_vec * FRONT_TC_W8_U4_ALIGN;
      const int r_abs = min(tile_base + w8_r, n_gu - 1);
      w_u4 = col < k ? __ldcs(reinterpret_cast<const uint4 *>(gu_w_i8 + static_cast<size_t>(r_abs) * k + col))
                     : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const int col = seg * PROJ_SEG + load_vec * gemv::HALVES_PER_VEC;
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_W_F16; ++m) {
        const int r_abs = min(tile_base + load_row + PROJ_ROWS_PER_LOAD * m, n_gu - 1);
        w_u2[m] = col < k ? __ldcs(reinterpret_cast<const uint2 *>(gu_w_i8 + static_cast<size_t>(r_abs) * k + col))
                          : make_uint2(0u, 0u);
      }
    }
    const int x_col = seg * PROJ_SEG + load_vec * gemv::HALVES_PER_VEC;
#pragma unroll
    for (int m = 0; m < PROJ_LOADS_X; ++m) {
      const int tok = min(load_row + PROJ_ROWS_PER_LOAD * m, tokens - 1);
      xv[m] = x_col < k ? __ldg(reinterpret_cast<const uint4 *>(x + static_cast<size_t>(tok) * k + x_col))
                        : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  const auto store_w8 = [&]() {
    if constexpr (W8_U4) {
      uint4 *dst = reinterpret_cast<uint4 *>(w_tile + w8_r * PROJ_PITCH + w8_vec * FRONT_TC_W8_U4_ALIGN);
      dst[0] = unpack_i8x8_to_f16(make_uint2(w_u4.x, w_u4.y));
      dst[1] = unpack_i8x8_to_f16(make_uint2(w_u4.z, w_u4.w));
    } else {
#pragma unroll
      for (int m = 0; m < PROJ_LOADS_W_F16; ++m) {
        *reinterpret_cast<uint4 *>(w_tile + (load_row + PROJ_ROWS_PER_LOAD * m) * PROJ_PITCH +
                                   load_vec * gemv::HALVES_PER_VEC) = unpack_i8x8_to_f16(w_u2[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < PROJ_LOADS_X; ++m) {
      *reinterpret_cast<uint4 *>(x_tile + (load_row + PROJ_ROWS_PER_LOAD * m) * PROJ_PITCH +
                                 load_vec * gemv::HALVES_PER_VEC) = xv[m];
    }
  };
  if (count > 0) {
    load_w8(first);
  }
  for (int i = 0; i < count; ++i) {
    __syncwarp();
    store_w8();
    __syncwarp();
    if (i + 1 < count) {
      load_w8(first + i + 1);
    }
#pragma unroll
    for (int c = 0; c < PROJ_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
  }
#pragma unroll
  for (int i = 0; i < PROJ_ROWS; ++i) {
    acc[i] += __shfl_xor_sync(gemv::FULL_MASK, acc[i], PROJ_SHFL_QP0);
    acc[i] += __shfl_xor_sync(gemv::FULL_MASK, acc[i], PROJ_SHFL_QP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
  if (quad_pair == 0) {
#pragma unroll
    for (int i = 0; i < PROJ_ROWS; ++i) {
      partial[(warp * PROJ_TOKEN_COLS + acc_col(lane, i)) * PROJ_ROWS + acc_row(lane, i)] = acc[i];
    }
  }
  __syncthreads();
  if (tid < PROJ_TOKEN_COLS * PROJ_ROWS) {
    const int r = tid % PROJ_ROWS;
    const int t = tid / PROJ_ROWS;
    const int row = tile_base + r;
    if (t >= tokens || row >= n_gu) {
      return;
    }
    float sum = 0.0f;
#pragma unroll
    for (int ks = 0; ks < PROJ_WARPS; ++ks) {
      sum += partial[(ks * PROJ_TOKEN_COLS + t) * PROJ_ROWS + r];
    }
    gu_out[static_cast<size_t>(t) * n_gu + row] = __float2half_rn(sum * gu_scales[row]);
  }
}

template <int LANES>
cudaError_t launch_front_proj_mixed_m1(const __half *x, const __half *router_w, const __half *shared_gate_w,
                                       const int8_t *gu_w_i8, const float *gu_scales, __half *router_out,
                                       __half *shared_gate_out, __half *gu_out, int n_experts, int n_gu, int k,
                                       cudaStream_t stream) {
  constexpr int ROWS_PER_BLOCK = gemv::GEMV_THREADS / LANES;
  const int n_f16 = n_experts + (shared_gate_w != nullptr ? 1 : 0);
  const int grid_f16 = (n_f16 + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  const int grid_w8 = (n_gu + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  moe_front_proj_mixed_m1_kernel<LANES><<<grid_f16 + grid_w8, gemv::GEMV_THREADS, 0, stream>>>(
      x, router_w, shared_gate_w, gu_w_i8, gu_scales, router_out, shared_gate_out, gu_out, n_experts, n_gu, k,
      grid_f16);
  return cudaGetLastError();
}

template <int SLOTS, int LANES>
cudaError_t launch_front_m1(const router::RouterArgs &args, const gemv::XRows &xr, const void *w, const float *w_scales,
                            const SplitOut &out, const __half *shared_gate_logits, float *shared_gate_sigmoid, int n,
                            int k, cudaStream_t stream) {
  constexpr int ROWS_PER_BLOCK = gemv::GEMV_THREADS / LANES;
  const int blocks = 1 + (n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  if (w_scales != nullptr) {
    moe_front_m1_kernel<SLOTS, LANES, true><<<blocks, gemv::GEMV_THREADS, 0, stream>>>(
        args, xr, w, w_scales, out, shared_gate_logits, shared_gate_sigmoid, n, k);
  } else {
    moe_front_m1_kernel<SLOTS, LANES, false><<<blocks, gemv::GEMV_THREADS, 0, stream>>>(
        args, xr, w, nullptr, out, shared_gate_logits, shared_gate_sigmoid, n, k);
  }
  return cudaGetLastError();
}

template <int SLOTS>
cudaError_t launch_front_m1_lanes(const router::RouterArgs &args, const gemv::XRows &xr, const void *w,
                                  const float *w_scales, const SplitOut &out, const __half *shared_gate_logits,
                                  float *shared_gate_sigmoid, int n, int k, cudaStream_t stream) {
  switch (gemv::lanes_for(k)) {
#define V100_FRONT_LANES(L)                                                                                        \
  case L:                                                                                                          \
    return launch_front_m1<SLOTS, L>(args, xr, w, w_scales, out, shared_gate_logits, shared_gate_sigmoid, n, k,    \
                                     stream);
    V100_FRONT_LANES(4)
    V100_FRONT_LANES(8)
    V100_FRONT_LANES(16)
    V100_FRONT_LANES(32)
#undef V100_FRONT_LANES
    default:
      return cudaErrorInvalidValue;
  }
}

template <int SLOTS>
cudaError_t launch_front_tc(const router::RouterArgs &args, const gemv::XRows &xr, const void *w, const float *w_scales,
                            __half *y, const __half *shared_gate_logits, int shared_gate_ld, float *shared_gate_sigmoid,
                            MoeDecodeTile *tiles, int32_t *num_tiles, int n, int k, cudaStream_t stream) {
  const int blocks = 1 + (n + FRONT_TC_ROWS - 1) / FRONT_TC_ROWS;
  if (w_scales != nullptr) {
    const bool u4_aligned = (k % FRONT_TC_W8_U4_ALIGN == 0) && ((reinterpret_cast<uintptr_t>(w) & VEC_ALIGN_MASK) == 0);
    if (u4_aligned) {
      moe_front_tc_kernel<SLOTS, true, true><<<blocks, FRONT_TC_THREADS, 0, stream>>>(
          args, xr, w, w_scales, y, shared_gate_logits, shared_gate_ld, shared_gate_sigmoid, tiles, num_tiles, n, k);
    } else {
      moe_front_tc_kernel<SLOTS, true, false><<<blocks, FRONT_TC_THREADS, 0, stream>>>(
          args, xr, w, w_scales, y, shared_gate_logits, shared_gate_ld, shared_gate_sigmoid, tiles, num_tiles, n, k);
    }
  } else {
    moe_front_tc_kernel<SLOTS, false, false><<<blocks, FRONT_TC_THREADS, 0, stream>>>(
        args, xr, w, nullptr, y, shared_gate_logits, shared_gate_ld, shared_gate_sigmoid, tiles, num_tiles, n, k);
  }
  return cudaGetLastError();
}

cudaError_t launch_router_slots(const router::RouterArgs &args, const __half *shared_gate_logits, int shared_gate_ld,
                                float *shared_gate_sigmoid, cudaStream_t stream) {
  switch (router::slots_for(args.n_experts)) {
#define V100_ROUTER_SLOTS(S)                                                                                \
  case S:                                                                                                   \
    return launch_router<S>(args, shared_gate_logits, shared_gate_ld, shared_gate_sigmoid, stream);
    V100_ROUTER_SLOTS(1)
    V100_ROUTER_SLOTS(2)
    V100_ROUTER_SLOTS(4)
    V100_ROUTER_SLOTS(8)
    V100_ROUTER_SLOTS(16)
    V100_ROUTER_SLOTS(32)
#undef V100_ROUTER_SLOTS
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

// Arguments of mistralrs_v100_moe_front; the Rust side mirrors this layout.
struct MoeFrontArgs {
  const void *logits;              // [tokens, n_experts] f16
  float *weights;                  // [tokens, top_k] f32
  uint32_t *ids;                   // [tokens, top_k] u32
  const void *gate_up;             // token rows `ld` halves apart holding [gate (k) | up (k)], f16
  const void *w;                   // [n, k] f16 (w_scales == null) or i8 (w_scales != null)
  const float *w_scales;           // [n] f32 or null
  void *y;                         // [tokens, n] f16
  const void *shared_gate_logits;  // [tokens, shared_gate_ld] f16 or null
  float *shared_gate_sigmoid;      // [tokens] f32 or null
  void *tiles;                     // [max_tiles] MoeDecodeTile or null
  int32_t *num_tiles;              // [1] i32 or null
  int32_t tokens;
  int32_t n_experts;
  int32_t top_k;
  int32_t ld;
  int32_t n;
  int32_t k;
  int32_t shared_gate_ld;
  float output_scale;
  bool renormalize;
};

extern "C" bool mistralrs_v100_router_topk_supported(int32_t n_experts, int32_t top_k) {
  return n_experts >= 1 && n_experts <= router::MAX_EXPERTS && top_k >= 1 && top_k <= router::MAX_TOPK &&
         top_k <= n_experts;
}

extern "C" int32_t mistralrs_v100_router_topk_softmax(const void *logits, float *weights, uint32_t *ids,
                                                      int32_t n_rows, int32_t n_experts, int32_t top_k,
                                                      bool renormalize, float output_scale, cudaStream_t stream) {
  if (!mistralrs_v100_router_topk_supported(n_experts, top_k)) {
    return cudaErrorInvalidValue;
  }
  const router::RouterArgs args = {static_cast<const __half *>(logits), weights, ids, n_rows, n_experts, top_k,
                                   renormalize, output_scale};
  return launch_router_slots(args, nullptr, 0, nullptr, stream);
}

extern "C" int32_t mistralrs_v100_router_topk_softmax_with_gate(
    const void *logits, float *weights, uint32_t *ids, const void *shared_gate_logits, int32_t shared_gate_ld,
    float *shared_gate_sigmoid, int32_t n_rows, int32_t n_experts, int32_t top_k, bool renormalize, float output_scale,
    cudaStream_t stream) {
  if (!mistralrs_v100_router_topk_supported(n_experts, top_k)) {
    return cudaErrorInvalidValue;
  }
  if (shared_gate_logits != nullptr && (shared_gate_sigmoid == nullptr || shared_gate_ld <= 0)) {
    return cudaErrorInvalidValue;
  }
  const router::RouterArgs args = {static_cast<const __half *>(logits), weights, ids, n_rows, n_experts, top_k,
                                   renormalize, output_scale};
  return launch_router_slots(args, static_cast<const __half *>(shared_gate_logits), shared_gate_ld,
                             shared_gate_sigmoid, stream);
}

extern "C" bool mistralrs_v100_moe_front_supported(int32_t tokens, int32_t n_experts, int32_t top_k, int32_t k) {
  const int lanes = gemv::lanes_for(k);
  const int slots = router::slots_for(n_experts);
  return tokens >= 1 && tokens <= gemv::MAX_TOKENS && mistralrs_v100_router_topk_supported(n_experts, top_k) &&
         (slots == FRONT_SLOTS_256 || slots == FRONT_SLOTS_512) && k % gemv::HALVES_PER_VEC == 0 &&
         (lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32);
}

struct MoeFrontProjMixedArgs {
  const void *x;
  const void *router_w;
  const void *shared_gate_w;
  const void *gu_w_i8;
  const float *gu_scales;
  void *router_out;
  void *shared_gate_out;
  void *gu_out;
  int32_t tokens;
  int32_t n_experts;
  int32_t n_gu;
  int32_t k;
};

extern "C" int32_t mistralrs_v100_moe_front_proj_mixed(const MoeFrontProjMixedArgs *a, cudaStream_t stream) {
  if (a->tokens < 1 || a->tokens > PROJ_TOKEN_COLS || a->n_experts <= 0 || a->n_gu <= 0 || a->k <= 0 ||
      a->k % gemv::HALVES_PER_VEC != 0) {
    return cudaErrorInvalidValue;
  }
  if ((a->shared_gate_w == nullptr) != (a->shared_gate_out == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const __half *x = static_cast<const __half *>(a->x);
  const __half *router_w = static_cast<const __half *>(a->router_w);
  const __half *sg_w = static_cast<const __half *>(a->shared_gate_w);
  const int8_t *gu_w = static_cast<const int8_t *>(a->gu_w_i8);
  __half *router_out = static_cast<__half *>(a->router_out);
  __half *sg_out = static_cast<__half *>(a->shared_gate_out);
  __half *gu_out = static_cast<__half *>(a->gu_out);
  if (a->tokens == 1) {
    switch (gemv::lanes_for(a->k)) {
#define V100_PROJ_MIXED_LANES(L)                                                                                      \
  case L:                                                                                                             \
    return launch_front_proj_mixed_m1<L>(x, router_w, sg_w, gu_w, a->gu_scales, router_out, sg_out, gu_out,           \
                                         a->n_experts, a->n_gu, a->k, stream);
      V100_PROJ_MIXED_LANES(1)
      V100_PROJ_MIXED_LANES(2)
      V100_PROJ_MIXED_LANES(4)
      V100_PROJ_MIXED_LANES(8)
      V100_PROJ_MIXED_LANES(16)
      V100_PROJ_MIXED_LANES(32)
#undef V100_PROJ_MIXED_LANES
      default:
        return cudaErrorInvalidValue;
    }
  }
  const int n_f16 = a->n_experts + (sg_w != nullptr ? 1 : 0);
  const int grid_f16 = (n_f16 + PROJ_ROWS - 1) / PROJ_ROWS;
  const int grid_w8 = (a->n_gu + PROJ_ROWS - 1) / PROJ_ROWS;
  const bool u4_aligned =
      (a->k % FRONT_TC_W8_U4_ALIGN == 0) && ((reinterpret_cast<uintptr_t>(gu_w) & VEC_ALIGN_MASK) == 0);
  if (u4_aligned) {
    moe_front_proj_mixed_tc8_kernel<true><<<grid_f16 + grid_w8, PROJ_THREADS, 0, stream>>>(
        x, router_w, sg_w, gu_w, a->gu_scales, router_out, sg_out, gu_out, a->tokens, a->n_experts, a->n_gu, a->k,
        grid_f16);
  } else {
    moe_front_proj_mixed_tc8_kernel<false><<<grid_f16 + grid_w8, PROJ_THREADS, 0, stream>>>(
        x, router_w, sg_w, gu_w, a->gu_scales, router_out, sg_out, gu_out, a->tokens, a->n_experts, a->n_gu, a->k,
        grid_f16);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_moe_front(const MoeFrontArgs *a, cudaStream_t stream) {
  if (!mistralrs_v100_moe_front_supported(a->tokens, a->n_experts, a->top_k, a->k)) {
    return cudaErrorInvalidValue;
  }
  if (a->shared_gate_logits != nullptr && (a->shared_gate_sigmoid == nullptr || a->shared_gate_ld <= 0)) {
    return cudaErrorInvalidValue;
  }
  const router::RouterArgs args = {static_cast<const __half *>(a->logits), a->weights, a->ids, a->tokens,
                                   a->n_experts, a->top_k, a->renormalize, a->output_scale};
  const gemv::XRows rows = {static_cast<const __half *>(a->gate_up), a->ld, a->k};
  const __half *sg_logits = static_cast<const __half *>(a->shared_gate_logits);
  const int slots = router::slots_for(a->n_experts);
  if (a->tokens == 1) {
    SplitOut out = {};
    out.ptr[0] = static_cast<__half *>(a->y);
    out.start[1] = a->n;
    out.parts = 1;
    if (slots == FRONT_SLOTS_256) {
      return launch_front_m1_lanes<FRONT_SLOTS_256>(args, rows, a->w, a->w_scales, out, sg_logits,
                                                    a->shared_gate_sigmoid, a->n, a->k, stream);
    }
    return launch_front_m1_lanes<FRONT_SLOTS_512>(args, rows, a->w, a->w_scales, out, sg_logits,
                                                  a->shared_gate_sigmoid, a->n, a->k, stream);
  }
  MoeDecodeTile *tiles = static_cast<MoeDecodeTile *>(a->tiles);
  if (slots == FRONT_SLOTS_256) {
    return launch_front_tc<FRONT_SLOTS_256>(args, rows, a->w, a->w_scales, static_cast<__half *>(a->y), sg_logits,
                                            a->shared_gate_ld, a->shared_gate_sigmoid, tiles, a->num_tiles, a->n, a->k,
                                            stream);
  }
  return launch_front_tc<FRONT_SLOTS_512>(args, rows, a->w, a->w_scales, static_cast<__half *>(a->y), sg_logits,
                                          a->shared_gate_ld, a->shared_gate_sigmoid, tiles, a->num_tiles, a->n, a->k,
                                          stream);
}
