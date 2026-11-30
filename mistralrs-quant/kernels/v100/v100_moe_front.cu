// The front of a MoE block's decode step on SM70: softmax top-k routing (v100_router_topk.cuh) on its own, and in
// one launch with the shared expert's GLU down GEMV (v100_dense_gemv.cuh), which does not depend on the routing.

#include "v100_dense_gemv.cuh"
#include "v100_router_topk.cuh"

namespace gemv = v100_gemv;
namespace router = v100_router;

namespace {

// Slots per lane the fused launch is built for: 512 experts over 32 lanes.
constexpr int FRONT_SLOTS = 16;
static_assert(router::ROWS_PER_BLOCK * router::WARP == gemv::GEMV_THREADS,
              "a routing block and a GEMV block must have the same thread count");

template <int SLOTS>
__global__ void __launch_bounds__(router::ROWS_PER_BLOCK *router::WARP)
    router_topk_softmax_kernel(router::RouterArgs args) {
  const int row = blockIdx.x * router::ROWS_PER_BLOCK + threadIdx.y;
  if (row < args.n_rows) {
    router::router_topk_row<SLOTS>(args, row, threadIdx.x);
  }
}

template <int SLOTS>
cudaError_t launch_router(const router::RouterArgs &args, cudaStream_t stream) {
  const dim3 block(router::WARP, router::ROWS_PER_BLOCK);
  router_topk_softmax_kernel<SLOTS>
      <<<(args.n_rows + router::ROWS_PER_BLOCK - 1) / router::ROWS_PER_BLOCK, block, 0, stream>>>(args);
  return cudaGetLastError();
}

// The first blocks route, ROWS_PER_BLOCK rows each; the rest are blocks of the shared expert's GLU GEMV.
template <int SLOTS, int LANES, int TOKENS>
__global__ void __launch_bounds__(gemv::GEMV_THREADS)
    moe_front_kernel(router::RouterArgs args, gemv::XRows xr, const __half *__restrict__ w, SplitOut out, int n,
                     int k) {
  const int router_blocks = (args.n_rows + router::ROWS_PER_BLOCK - 1) / router::ROWS_PER_BLOCK;
  if (blockIdx.x < router_blocks) {
    const int row = blockIdx.x * router::ROWS_PER_BLOCK + threadIdx.x / router::WARP;
    if (row < args.n_rows) {
      router::router_topk_row<SLOTS>(args, row, threadIdx.x % router::WARP);
    }
    return;
  }
  gemv::dense_gemv_block<LANES, TOKENS, true>(xr, w, nullptr, out, n, k, blockIdx.x - router_blocks);
}

template <int LANES, int TOKENS>
cudaError_t launch_front(const router::RouterArgs &args, const gemv::XRows &xr, const void *w, const SplitOut &out,
                         int n, int k, cudaStream_t stream) {
  constexpr int ROWS_PER_BLOCK = gemv::GEMV_THREADS / LANES;
  const int router_blocks = (args.n_rows + router::ROWS_PER_BLOCK - 1) / router::ROWS_PER_BLOCK;
  const int blocks = router_blocks + (n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  moe_front_kernel<FRONT_SLOTS, LANES, TOKENS>
      <<<blocks, gemv::GEMV_THREADS, 0, stream>>>(args, xr, static_cast<const __half *>(w), out, n, k);
  return cudaGetLastError();
}

template <int LANES>
cudaError_t launch_front_tokens(const router::RouterArgs &args, const gemv::XRows &xr, const void *w,
                                const SplitOut &out, int n, int k, cudaStream_t stream) {
  switch (args.n_rows) {
#define V100_FRONT_TOKENS(T)                                                  \
  case T:                                                                     \
    return launch_front<LANES, T>(args, xr, w, out, n, k, stream);
    V100_FRONT_TOKENS(1)
    V100_FRONT_TOKENS(2)
    V100_FRONT_TOKENS(3)
    V100_FRONT_TOKENS(4)
    V100_FRONT_TOKENS(5)
    V100_FRONT_TOKENS(6)
    V100_FRONT_TOKENS(7)
    V100_FRONT_TOKENS(8)
#undef V100_FRONT_TOKENS
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t launch_front_lanes(const router::RouterArgs &args, const gemv::XRows &xr, const void *w,
                               const SplitOut &out, int n, int k, cudaStream_t stream) {
  switch (gemv::lanes_for(k)) {
#define V100_FRONT_LANES(L)                                                   \
  case L:                                                                     \
    return launch_front_tokens<L>(args, xr, w, out, n, k, stream);
    V100_FRONT_LANES(4)
    V100_FRONT_LANES(8)
    V100_FRONT_LANES(16)
    V100_FRONT_LANES(32)
#undef V100_FRONT_LANES
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t launch_router_slots(const router::RouterArgs &args, cudaStream_t stream) {
  switch (router::slots_for(args.n_experts)) {
#define V100_ROUTER_SLOTS(S)                                                  \
  case S:                                                                     \
    return launch_router<S>(args, stream);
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
  const void *logits;   // [tokens, n_experts] f16
  float *weights;       // [tokens, top_k]
  uint32_t *ids;        // [tokens, top_k]
  const void *gate_up;  // token rows `ld` halves apart holding [gate (k) | up (k)], f16
  const void *w;        // [n, k] f16
  void *y;              // [tokens, n] f16
  int32_t tokens;
  int32_t n_experts;
  int32_t top_k;
  int32_t ld;
  int32_t n;
  int32_t k;
  float output_scale;
  bool renormalize;
};

extern "C" bool mistralrs_v100_router_topk_supported(int32_t n_experts, int32_t top_k) {
  return n_experts >= 1 && n_experts <= router::MAX_EXPERTS && top_k >= 1 && top_k <= router::MAX_TOPK &&
         top_k <= n_experts;
}

// logits: [n_rows, n_experts] f16; weights f32 and ids u32: [n_rows, top_k].
extern "C" int32_t mistralrs_v100_router_topk_softmax(const void *logits, float *weights, uint32_t *ids,
                                                      int32_t n_rows, int32_t n_experts, int32_t top_k,
                                                      bool renormalize, float output_scale, cudaStream_t stream) {
  if (!mistralrs_v100_router_topk_supported(n_experts, top_k)) {
    return cudaErrorInvalidValue;
  }
  const router::RouterArgs args = {static_cast<const __half *>(logits), weights, ids, n_rows, n_experts, top_k,
                                   renormalize, output_scale};
  return launch_router_slots(args, stream);
}

// Whether mistralrs_v100_moe_front takes these shapes: 1 to MAX_TOKENS rows, a router with FRONT_SLOTS slots per lane,
// and a shared down row width with a built lane count.
extern "C" bool mistralrs_v100_moe_front_supported(int32_t tokens, int32_t n_experts, int32_t top_k, int32_t k) {
  const int lanes = gemv::lanes_for(k);
  return tokens >= 1 && tokens <= gemv::MAX_TOKENS && mistralrs_v100_router_topk_supported(n_experts, top_k) &&
         router::slots_for(n_experts) == FRONT_SLOTS && k % gemv::HALVES_PER_VEC == 0 &&
         (lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32);
}

// Softmax top-k routing of the logits and the shared expert's down GEMV y = (silu(gate) * up) @ w.T in one launch.
extern "C" int32_t mistralrs_v100_moe_front(const MoeFrontArgs *a, cudaStream_t stream) {
  if (!mistralrs_v100_moe_front_supported(a->tokens, a->n_experts, a->top_k, a->k)) {
    return cudaErrorInvalidValue;
  }
  const router::RouterArgs args = {static_cast<const __half *>(a->logits), a->weights, a->ids, a->tokens,
                                   a->n_experts, a->top_k, a->renormalize, a->output_scale};
  const gemv::XRows rows = {static_cast<const __half *>(a->gate_up), a->ld, a->k};
  SplitOut out = {};
  out.ptr[0] = static_cast<__half *>(a->y);
  out.start[1] = a->n;
  out.parts = 1;
  return launch_front_lanes(args, rows, a->w, out, a->n, a->k, stream);
}
