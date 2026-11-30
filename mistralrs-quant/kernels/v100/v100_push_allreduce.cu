// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0, and through it from
// sglang-V100 (https://github.com/haohervchb/sglang-V100), Apache License 2.0; modified. See THIRD_PARTY_NOTICES.md.
// One-shot all-reduce of small f16 or f32 payloads across NVLink peers on SM70, one process per GPU. Each rank
// pushes its 16-byte packs straight into every peer's IPC-shared buffer and polls its own buffer until no
// pack holds the sentinel any more: the data is the flag, so there is no separate barrier. Each CTA
// alternates between two slot sets; a rank can only reuse a set after every peer has sent it the next call's
// packs, which they do only once their previous kernel, including its slot reset, has finished. The same
// buffers also carry a packet region for all-gathers fused into other kernels.

#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int PUSH_THREADS = 128;
constexpr int MAX_RANKS = 8;
constexpr int MAX_CTAS = 2048;
constexpr int MAX_PACKS = MAX_CTAS * PUSH_THREADS;
constexpr int EPOCHS = 2;
constexpr int PACK_BYTES = 16;
constexpr int WORDS_PER_PACK = PACK_BYTES / 4;
constexpr size_t HEADER_BYTES = MAX_CTAS * sizeof(unsigned int);
// A NaN no real reduction input needs to keep bit-exact; inputs with it are sent as the canonical NaN.
constexpr unsigned short SENTINEL_HALF = 0x7f7f;
constexpr unsigned int SENTINEL_WORD = 0x7f7f7f7fu;
constexpr unsigned short CANONICAL_NAN = 0x7e00;
constexpr int SENTINEL_BYTE = 0x7f;
// As f32 the sentinel word is a finite value near FLT_MAX that no activation sum reaches; an input holding it is
// sent as its neighbour toward zero.
constexpr unsigned int F32_SENTINEL_ESCAPE = SENTINEL_WORD - 1;
// Element codes of mistralrs_v100_push_ar; keep in sync with PushElement in v100/push_allreduce.rs.
constexpr int32_t ELEMENT_F16 = 0;
constexpr int32_t ELEMENT_F32 = 1;
// Fused all-gathers in other kernels pass packets through a zeroed region after the all-reduce slots: per-CTA
// generation counters, call-level counters, u32 packets (16-bit tag << 16 | 16-bit payload) as
// [2][world][GATHER_SLOT_ELEMS], then 8-byte packets (32-bit tag, 32-bit payload) as [2][world][GATHER_WIDE_ELEMS].
constexpr int GATHER_MAX_CTAS = 4096;
constexpr int GATHER_GLOBALS = 64;
constexpr int GATHER_SLOT_ELEMS = 65536;
constexpr int GATHER_WIDE_ELEMS = 65536;
constexpr size_t GATHER_ALIGN = 256;

size_t reduce_bytes(int world) {
  return HEADER_BYTES + (size_t)EPOCHS * world * MAX_PACKS * PACK_BYTES;
}

size_t gather_offset(int world) {
  return (reduce_bytes(world) + GATHER_ALIGN - 1) / GATHER_ALIGN * GATHER_ALIGN;
}

size_t gather_globals_offset(int world) {
  return gather_offset(world) + GATHER_MAX_CTAS * sizeof(unsigned int);
}

size_t gather_packets_offset(int world) {
  return gather_globals_offset(world) + GATHER_GLOBALS * sizeof(unsigned int);
}

size_t gather_wide_offset(int world) {
  return gather_packets_offset(world) +
         (size_t)EPOCHS * world * GATHER_SLOT_ELEMS * sizeof(unsigned int);
}

struct PeerBases {
  char *base[MAX_RANKS];
};

__device__ __forceinline__ uint4 *slot(char *base, int epoch, int src, int pack,
                                       int world) {
  return reinterpret_cast<uint4 *>(
      base + HEADER_BYTES +
      (((size_t)epoch * world + src) * MAX_PACKS + pack) * PACK_BYTES);
}

// A pack's element type: how a word escapes the sentinel, whether a word is still the sentinel, and how packs
// accumulate in f32 and narrow back.
struct HalfPacks {
  static constexpr int VALUES = PACK_BYTES / 2;

  __device__ __forceinline__ static unsigned int escape(unsigned int w) {
    if ((w & 0xffffu) == SENTINEL_HALF) {
      w = (w & 0xffff0000u) | CANONICAL_NAN;
    }
    if ((w >> 16) == SENTINEL_HALF) {
      w = (w & 0xffffu) | ((unsigned int)CANONICAL_NAN << 16);
    }
    return w;
  }

  __device__ __forceinline__ static bool pending(unsigned int w) {
    return (w & 0xffffu) == SENTINEL_HALF || (w >> 16) == SENTINEL_HALF;
  }

  __device__ __forceinline__ static void add(const uint4 &v, float *acc) {
    const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
    for (int i = 0; i < VALUES / 2; ++i) {
      const float2 f = __half22float2(h[i]);
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }

  __device__ __forceinline__ static uint4 narrow(const float *acc) {
    uint4 res;
    __half2 *h = reinterpret_cast<__half2 *>(&res);
#pragma unroll
    for (int i = 0; i < VALUES / 2; ++i) {
      h[i] = __floats2half2_rn(acc[2 * i], acc[2 * i + 1]);
    }
    return res;
  }
};

struct FloatPacks {
  static constexpr int VALUES = WORDS_PER_PACK;

  __device__ __forceinline__ static unsigned int escape(unsigned int w) {
    return w == SENTINEL_WORD ? F32_SENTINEL_ESCAPE : w;
  }

  __device__ __forceinline__ static bool pending(unsigned int w) { return w == SENTINEL_WORD; }

  __device__ __forceinline__ static void add(const uint4 &v, float *acc) {
    acc[0] += __uint_as_float(v.x);
    acc[1] += __uint_as_float(v.y);
    acc[2] += __uint_as_float(v.z);
    acc[3] += __uint_as_float(v.w);
  }

  __device__ __forceinline__ static uint4 narrow(const float *acc) {
    return make_uint4(__float_as_uint(acc[0]), __float_as_uint(acc[1]),
                      __float_as_uint(acc[2]), __float_as_uint(acc[3]));
  }
};

template <class Packs>
__device__ __forceinline__ bool has_sentinel(const uint4 &v) {
  return Packs::pending(v.x) || Packs::pending(v.y) || Packs::pending(v.z) ||
         Packs::pending(v.w);
}

__device__ __forceinline__ void store_volatile(uint4 *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 load_volatile(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// `self` is peers.base[rank] passed apart: indexing the by-value peers with the runtime rank copies it to local memory.
// `OUT_HALF` narrows the f32 sum to f16 in the epilogue: same f32 sum, one rounding, identical to a following cast.
template <class Packs, bool OUT_HALF = false>
__global__ void __launch_bounds__(PUSH_THREADS)
    push_allreduce_kernel(const uint4 *__restrict__ in, uint4 *__restrict__ out,
                          int n_packs, PeerBases peers, char *self, int rank, int world) {
  static_assert(!OUT_HALF || Packs::VALUES == WORDS_PER_PACK,
                "only the f32 sum narrows to f16 on output");
  unsigned int *epochs = reinterpret_cast<unsigned int *>(self);
  const int epoch =
      *reinterpret_cast<volatile unsigned int *>(epochs + blockIdx.x);
  const int pack = blockIdx.x * PUSH_THREADS + threadIdx.x;
  if (pack < n_packs) {
    uint4 v = in[pack];
    v.x = Packs::escape(v.x);
    v.y = Packs::escape(v.y);
    v.z = Packs::escape(v.z);
    v.w = Packs::escape(v.w);
#pragma unroll
    for (int dst = 0; dst < MAX_RANKS; ++dst) {
      if (dst < world) {
        store_volatile(slot(peers.base[dst], epoch, rank, pack, world), v);
      }
    }
    // Fixed source order so every rank produces bit-identical sums.
    float acc[Packs::VALUES] = {};
    const uint4 sentinel = make_uint4(SENTINEL_WORD, SENTINEL_WORD,
                                      SENTINEL_WORD, SENTINEL_WORD);
#pragma unroll
    for (int src = 0; src < MAX_RANKS; ++src) {
      if (src < world) {
        uint4 *s = slot(self, epoch, src, pack, world);
        uint4 got;
        do {
          got = load_volatile(s);
        } while (has_sentinel<Packs>(got));
        Packs::add(got, acc);
        store_volatile(s, sentinel);
      }
    }
    if constexpr (OUT_HALF) {
      uint2 narrowed;
      __half2 *h = reinterpret_cast<__half2 *>(&narrowed);
      h[0] = __floats2half2_rn(acc[0], acc[1]);
      h[1] = __floats2half2_rn(acc[2], acc[3]);
      reinterpret_cast<uint2 *>(out)[pack] = narrowed;
    } else {
      out[pack] = Packs::narrow(acc);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    epochs[blockIdx.x] = epoch ^ 1;
  }
}

}  // namespace

extern "C" size_t mistralrs_v100_push_ar_buffer_bytes(int32_t world) {
  return gather_wide_offset(world) + (size_t)EPOCHS * world * GATHER_WIDE_ELEMS * sizeof(uint2);
}

// The gather region of a buffer: byte offsets from its base and capacities.
struct GatherLayout {
  int64_t counters;
  int64_t globals;
  int64_t packets;
  int64_t wide;
  int32_t slot_elems;
  int32_t wide_elems;
  int32_t max_ctas;
  int32_t max_globals;
};

extern "C" void mistralrs_v100_push_gather_layout(int32_t world, GatherLayout *layout) {
  layout->counters = (int64_t)gather_offset(world);
  layout->globals = (int64_t)gather_globals_offset(world);
  layout->packets = (int64_t)gather_packets_offset(world);
  layout->wide = (int64_t)gather_wide_offset(world);
  layout->slot_elems = GATHER_SLOT_ELEMS;
  layout->wide_elems = GATHER_WIDE_ELEMS;
  layout->max_ctas = GATHER_MAX_CTAS;
  layout->max_globals = GATHER_GLOBALS;
}

extern "C" int32_t mistralrs_v100_push_ar_max_bytes() {
  return MAX_PACKS * PACK_BYTES;
}

extern "C" int32_t mistralrs_v100_push_ar_max_ranks() { return MAX_RANKS; }

extern "C" int32_t mistralrs_v100_can_access_peer(int32_t device, int32_t peer,
                                                  int32_t allow_pcie_p2p,
                                                  int32_t *can) {
  if (can == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  int access = 0;
  cudaError_t err = cudaDeviceCanAccessPeer(&access, device, peer);
  if (err != cudaSuccess || access == 0) {
    *can = 0;
    if (err != cudaSuccess) {
      cudaGetLastError();
    }
    return static_cast<int32_t>(err);
  }
  int native_atomic = 0;
  err = cudaDeviceGetP2PAttribute(&native_atomic,
                                  cudaDevP2PAttrNativeAtomicSupported, device,
                                  peer);
  if (err != cudaSuccess) {
    cudaGetLastError();
  }
  if (err == cudaSuccess && native_atomic != 0) {
    *can = 1;
    return static_cast<int32_t>(cudaSuccess);
  }
  if (allow_pcie_p2p != 0) {
    *can = 1;
    return static_cast<int32_t>(cudaSuccess);
  }
  *can = 0;
  return static_cast<int32_t>(err);
}

// Zeroed epochs, sentinel-filled slots and a zeroed gather region; `handle` gets the 64-byte IPC handle peers
// open.
extern "C" int32_t mistralrs_v100_push_ar_alloc(int32_t world, void **buffer,
                                                void *handle) {
  const size_t bytes = mistralrs_v100_push_ar_buffer_bytes(world);
  cudaError_t err = cudaMalloc(buffer, bytes);
  if (err != cudaSuccess) {
    return err;
  }
  char *base = static_cast<char *>(*buffer);
  const size_t gather = gather_offset(world);
  if ((err = cudaMemset(base, 0, HEADER_BYTES)) != cudaSuccess ||
      (err = cudaMemset(base + HEADER_BYTES, SENTINEL_BYTE,
                        gather - HEADER_BYTES)) != cudaSuccess ||
      (err = cudaMemset(base + gather, 0, bytes - gather)) != cudaSuccess ||
      (err = cudaDeviceSynchronize()) != cudaSuccess) {
    cudaFree(*buffer);
    return err;
  }
  cudaIpcMemHandle_t h;
  if ((err = cudaIpcGetMemHandle(&h, *buffer)) != cudaSuccess) {
    cudaFree(*buffer);
    return err;
  }
  memcpy(handle, &h, sizeof(h));
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_push_ar_handle_bytes() {
  return sizeof(cudaIpcMemHandle_t);
}

extern "C" int32_t mistralrs_v100_push_ar_open(const void *handle,
                                               void **buffer) {
  cudaIpcMemHandle_t h;
  memcpy(&h, handle, sizeof(h));
  const cudaError_t status =
      cudaIpcOpenMemHandle(buffer, h, cudaIpcMemLazyEnablePeerAccess);
  if (status != cudaSuccess) {
    // Setup negotiates NCCL fallback; do not leave its consumed error for a later kernel.
    cudaGetLastError();
  }
  return status;
}

extern "C" int32_t mistralrs_v100_push_ar_close(void *buffer) {
  return cudaIpcCloseMemHandle(buffer);
}

extern "C" int32_t mistralrs_v100_push_ar_free(void *buffer) {
  return cudaFree(buffer);
}

// `bases[r]` is rank r's buffer as mapped in this process; `bytes` must be a multiple of 16 and at most
// mistralrs_v100_push_ar_max_bytes(); every rank must launch the same sizes and elements in the same order.
// `out_element` may be f16 while `element` is f32: the sum stays f32 and is narrowed once on the way out.
extern "C" int32_t mistralrs_v100_push_ar(const void *in, void *out,
                                          int64_t bytes, int32_t element,
                                          int32_t out_element,
                                          const uint64_t *bases, int32_t rank,
                                          int32_t world, cudaStream_t stream) {
  if (bytes % PACK_BYTES != 0 || bytes > (int64_t)MAX_PACKS * PACK_BYTES ||
      world > MAX_RANKS || bytes == 0 ||
      (element != ELEMENT_F16 && element != ELEMENT_F32) ||
      (out_element != ELEMENT_F16 && out_element != ELEMENT_F32) ||
      // f16 input payloads are summed as f32 and narrowed on output; f16 -> f32 would move the
      // partial-sum rounding point, which is not this kernel's contract.
      (element == ELEMENT_F16 && out_element != ELEMENT_F16)) {
    return cudaErrorInvalidValue;
  }
  PeerBases peers = {};
  for (int r = 0; r < world; ++r) {
    peers.base[r] = reinterpret_cast<char *>(bases[r]);
  }
  const int n_packs = (int)(bytes / PACK_BYTES);
  const dim3 grid((n_packs + PUSH_THREADS - 1) / PUSH_THREADS);
  const uint4 *packs_in = static_cast<const uint4 *>(in);
  uint4 *packs_out = static_cast<uint4 *>(out);
  if (element == ELEMENT_F32) {
    if (out_element == ELEMENT_F16) {
      push_allreduce_kernel<FloatPacks, true><<<grid, PUSH_THREADS, 0, stream>>>(
          packs_in, packs_out, n_packs, peers, peers.base[rank], rank, world);
    } else {
      push_allreduce_kernel<FloatPacks, false><<<grid, PUSH_THREADS, 0, stream>>>(
          packs_in, packs_out, n_packs, peers, peers.base[rank], rank, world);
    }
  } else {
    push_allreduce_kernel<HalfPacks, false><<<grid, PUSH_THREADS, 0, stream>>>(
        packs_in, packs_out, n_packs, peers, peers.base[rank], rank, world);
  }
  return cudaGetLastError();
}
