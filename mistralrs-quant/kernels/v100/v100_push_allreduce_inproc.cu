// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0, and through it from
// sglang-V100 (https://github.com/haohervchb/sglang-V100), Apache License 2.0; modified. See THIRD_PARTY_NOTICES.md.
// One-shot all-reduce of small f16 or f32 payloads across NVLink peers on SM70 for ranks that are threads of ONE
// process: peers are reached through their raw device pointers with peer access enabled, because CUDA refuses to
// open an IPC handle that the same process exported. Each rank pushes its 16-byte packs straight into every peer's
// buffer and polls its own buffer until no pack holds the sentinel any more: the data is the flag, so there is no
// separate barrier. Each CTA alternates between two slot sets; a rank can only reuse a set after every peer has sent
// it the next call's packs, which they do only once their previous kernel, including its slot reset, has finished.

#include <cstdint>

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
// Element codes of mistralrs_v100_push_inproc_launch; keep in sync with Element in v100/push_allreduce_inproc.rs.
constexpr int32_t ELEMENT_F16 = 0;
constexpr int32_t ELEMENT_F32 = 1;

size_t buffer_bytes(int world) {
  return HEADER_BYTES + (size_t)EPOCHS * world * MAX_PACKS * PACK_BYTES;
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
template <class Packs>
__global__ void __launch_bounds__(PUSH_THREADS)
    push_inproc_kernel(const uint4 *__restrict__ in, uint4 *__restrict__ out,
                       int n_packs, PeerBases peers, char *self, int rank, int world) {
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
    out[pack] = Packs::narrow(acc);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    epochs[blockIdx.x] = epoch ^ 1;
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_push_inproc_max_bytes() {
  return MAX_PACKS * PACK_BYTES;
}

extern "C" int32_t mistralrs_v100_push_inproc_max_ranks() { return MAX_RANKS; }

extern "C" int32_t mistralrs_v100_push_inproc_can_access_peer(int32_t device, int32_t peer,
                                                              int32_t *can) {
  return cudaDeviceCanAccessPeer(can, device, peer);
}

// Zeroed epochs and sentinel-filled slots, on the calling thread's current device.
extern "C" int32_t mistralrs_v100_push_inproc_alloc(int32_t world, void **buffer) {
  cudaError_t err = cudaMalloc(buffer, buffer_bytes(world));
  if (err != cudaSuccess) {
    return err;
  }
  char *base = static_cast<char *>(*buffer);
  if ((err = cudaMemset(base, 0, HEADER_BYTES)) != cudaSuccess ||
      (err = cudaMemset(base + HEADER_BYTES, SENTINEL_BYTE,
                        buffer_bytes(world) - HEADER_BYTES)) != cudaSuccess ||
      (err = cudaDeviceSynchronize()) != cudaSuccess) {
    cudaFree(*buffer);
    return err;
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_push_inproc_free(void *buffer) {
  return cudaFree(buffer);
}

// `bases[r]` is rank r's buffer as seen from this thread's device; `bytes` must be a multiple of 16 and at most
// mistralrs_v100_push_inproc_max_bytes(); every rank must launch the same sizes and elements in the same order.
extern "C" int32_t mistralrs_v100_push_inproc_launch(const void *in, void *out,
                                                     int64_t bytes, int32_t element,
                                                     const uint64_t *bases, int32_t rank,
                                                     int32_t world, cudaStream_t stream) {
  if (bytes % PACK_BYTES != 0 || bytes > (int64_t)MAX_PACKS * PACK_BYTES ||
      world > MAX_RANKS || bytes == 0 ||
      (element != ELEMENT_F16 && element != ELEMENT_F32)) {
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
    push_inproc_kernel<FloatPacks><<<grid, PUSH_THREADS, 0, stream>>>(
        packs_in, packs_out, n_packs, peers, peers.base[rank], rank, world);
  } else {
    push_inproc_kernel<HalfPacks><<<grid, PUSH_THREADS, 0, stream>>>(
        packs_in, packs_out, n_packs, peers, peers.base[rank], rank, world);
  }
  return cudaGetLastError();
}
