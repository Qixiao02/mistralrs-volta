// Dual-island hierarchical SM70 all-reduce across two NVLink2 cliques over host bridge or async DMA.

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 128;
constexpr int LARGE_THREADS = 256;
constexpr int LARGE_MAX_BLOCKS = 320;
constexpr int CTA_PACKS = 64;
constexpr int PACK_BYTES = 16;
// 512 CTAs stay co-resident across 80 V100 SMs (max 1280 at 128 threads/CTA) and cover 1..=64 decode/verify rows.
constexpr int MAX_BYTES = 512 * 1024;
constexpr int MAX_CTAS = MAX_BYTES / (CTA_PACKS * PACK_BYTES);
constexpr int LARGE_CHUNK_BYTES = 64 * 1024 * 1024;
constexpr int LARGE_MAX_BYTES = 128 * 1024 * 1024;
constexpr int LARGE_SCATTER_PACKS = LARGE_CHUNK_BYTES / PACK_BYTES;
constexpr int LARGE_STRIPE_PACKS = LARGE_SCATTER_PACKS / 2;
constexpr int ZC_PROXY_SLOT_BYTES = 512 * 1024;
constexpr int ZC_PROXY_SLOT_PACKS = ZC_PROXY_SLOT_BYTES / PACK_BYTES;
constexpr int ZC_1CTA_THREADS = 512;
constexpr int ZC_1CTA_MAX_BYTES = 64 * 1024;
constexpr int ZC_MCTA_BLOCKS = 8;
constexpr int ZC_MCTA_THREADS = 256;
constexpr int ZC_MCTA_MAX_ITERS = 4;
constexpr int LARGE_HALF_SCATTER_PACKS = LARGE_SCATTER_PACKS / 2;
constexpr int LARGE_HALF_STRIPE_PACKS = LARGE_STRIPE_PACKS / 2;
constexpr int INT8_GROUP_PACKS = 2;
constexpr int INT8_SB_GROUPS = 8;
constexpr int INT8_SB_IN_PACKS = INT8_GROUP_PACKS * INT8_SB_GROUPS;
constexpr int INT8_SB_OUT_PACKS = 9;
constexpr int INT6_SB_OUT_PACKS = 7;
constexpr int INT5_SB_OUT_PACKS = 6;
constexpr int INT4_SB_OUT_PACKS = 5;
constexpr int INT4_MAX_Q = 7;
constexpr int32_t COMPRESS_NONE = 0;
constexpr int32_t COMPRESS_INT8 = 1;
constexpr int32_t COMPRESS_INT6 = 2;
constexpr int32_t COMPRESS_INT5 = 3;
constexpr int32_t COMPRESS_INT4 = 4;
constexpr int LARGE_STRIPE_Q_PACKS =
    ((LARGE_STRIPE_PACKS + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
    INT8_SB_OUT_PACKS;
constexpr int LARGE_HALF_STRIPE_Q_PACKS =
    ((LARGE_HALF_STRIPE_PACKS + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
    INT8_SB_OUT_PACKS;
static_assert(LARGE_HALF_STRIPE_Q_PACKS * 2 <= LARGE_STRIPE_Q_PACKS,
              "two int8 band halves exceed q buffer");
constexpr int LARGE_QUARTER_SCATTER_PACKS = LARGE_SCATTER_PACKS / 4;
constexpr int LARGE_QUARTER_STRIPE_PACKS = LARGE_STRIPE_PACKS / 4;
constexpr int LARGE_QUARTER_STRIPE_Q_PACKS =
    ((LARGE_QUARTER_STRIPE_PACKS + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
    INT8_SB_OUT_PACKS;
static_assert(LARGE_QUARTER_STRIPE_Q_PACKS * 4 <= LARGE_STRIPE_Q_PACKS,
              "four int8 band quarters exceed q buffer");
static_assert(LARGE_HALF_STRIPE_PACKS == 2 * LARGE_QUARTER_STRIPE_PACKS &&
                  LARGE_HALF_STRIPE_Q_PACKS == 2 * LARGE_QUARTER_STRIPE_Q_PACKS,
              "half and quarter stripe layouts must align");
constexpr int RING_SLOTS = 4;
constexpr uint32_t RING_MASK = RING_SLOTS - 1;
constexpr uint32_t SPIN_SLEEP_NS = 16;
constexpr int NUM_ISLANDS = 2;
constexpr int MAX_ISLANDS = 4;
constexpr int MAX_CLIQUE = 4;
constexpr int MAX_LARGE_PEERS = 8;

constexpr int32_t ELEMENT_F16 = 0;
constexpr int32_t ELEMENT_F32 = 1;

struct CrossWeights {
  int32_t cum[5];
};

struct alignas(16) IslandPeerBuffer {
  uint32_t local_cta_seq[MAX_CTAS];
  uint32_t stage_rs_seq[MAX_CTAS];
  uint32_t stage_ag_seq[MAX_CTAS];
  uint32_t scatter_tag[RING_SLOTS][MAX_CTAS];
  uint32_t gather_tag[RING_SLOTS][MAX_CTAS];
  uint32_t stage_rs_tag[RING_SLOTS][MAX_CTAS];
  uint32_t stage_ag_tag[RING_SLOTS][MAX_CTAS];
  uint32_t cross_tag[RING_SLOTS][MAX_CTAS];
  uint32_t zc_global_seq;
  uint32_t zc_cta_done[RING_SLOTS];
  uint32_t zc_rx_ready[RING_SLOTS];
  uint32_t pad[MAX_CTAS - 1 - 2 * RING_SLOTS];
  uint4 scatter_data[RING_SLOTS][MAX_CTAS][CTA_PACKS];
  uint4 gather_data[RING_SLOTS][MAX_CTAS][CTA_PACKS / 2];
  uint4 cross_data[RING_SLOTS][MAX_CTAS][CTA_PACKS];
  uint4 stage_contig_local[MAX_CTAS * CTA_PACKS];
  uint4 stage_contig_remote[MAX_CTAS * CTA_PACKS];
};

struct alignas(16) LargePeerBuffer {
  uint32_t seq[2];
  uint32_t cross_seq;
  uint32_t pad0;
  uint32_t rs_tag[RING_SLOTS];
  uint32_t ag_tag[RING_SLOTS];
  uint32_t cross_tag[RING_SLOTS];
  uint32_t pad1[4];
  uint4 scatter_data[LARGE_SCATTER_PACKS];
  uint4 stripe_local[LARGE_STRIPE_PACKS];
  uint4 stripe_remote[LARGE_STRIPE_PACKS];
  uint4 stripe_q_local[LARGE_STRIPE_Q_PACKS];
};

struct alignas(16) HostBridge {
  uint32_t tag[RING_SLOTS][MAX_ISLANDS][MAX_CLIQUE][MAX_CTAS];
  uint4 data[RING_SLOTS][MAX_ISLANDS][MAX_CTAS][CTA_PACKS * 2];
};

struct alignas(64) ZcProxyBridge {
  uint32_t tx_seq[RING_SLOTS];
  uint32_t tx_bytes[RING_SLOTS];
  uint32_t rx_seq[RING_SLOTS];
  uint32_t pad0[RING_SLOTS];
  uint4 tx_data[RING_SLOTS][ZC_PROXY_SLOT_PACKS];
  uint4 rx_data[RING_SLOTS][ZC_PROXY_SLOT_PACKS];
};

struct IslandBases {
  IslandPeerBuffer *base[MAX_CLIQUE];
};

struct LargeIslandBases {
  LargePeerBuffer *base[MAX_LARGE_PEERS];
};

__device__ __forceinline__ void st_vol_u4(uint4 *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld_vol_u4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_u2(uint2 *p, const uint2 &v) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1, %2};" ::"l"(p), "r"(v.x),
               "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint2 ld_vol_u2(const uint2 *p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_u32(uint32_t *p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_wt_u4(uint4 *p, const uint4 &v) {
  asm volatile("st.global.wt.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.cv.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_wt_u32(uint32_t *p, uint32_t v) {
  asm volatile("st.global.wt.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint4 f4_to_u4(const float4 &f) {
  return make_uint4(__float_as_uint(f.x), __float_as_uint(f.y),
                    __float_as_uint(f.z), __float_as_uint(f.w));
}

__device__ __forceinline__ float4 u4_to_f4(const uint4 &u) {
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                     __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ float4 h4_to_f4(const uint2 &u) {
  const __half2 *h = reinterpret_cast<const __half2 *>(&u);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 f4_to_h4(const float4 &f) {
  uint2 res;
  __half2 *h = reinterpret_cast<__half2 *>(&res);
  h[0] = __floats2half2_rn(f.x, f.y);
  h[1] = __floats2half2_rn(f.z, f.w);
  return res;
}

__device__ __forceinline__ float4 add_f4(const float4 &a, const float4 &b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ void spin_pause() {
#if __CUDA_ARCH__ >= 700
  __nanosleep(SPIN_SLEEP_NS);
#endif
}

// Skipping 0 on u32 wrap preserves (seq & RING_MASK) == 0 while never colliding with zero-initialized tags.
__device__ __forceinline__ uint32_t next_nonzero_seq(uint32_t prev) {
  const uint32_t next = prev + 1u;
  return next == 0u ? static_cast<uint32_t>(RING_SLOTS) : next;
}

// Constant-index ternary select keeps IslandBases in registers instead of spilling to local memory.
template <int K>
__device__ __forceinline__ IslandPeerBuffer *select_peer(const IslandBases &peers, int idx) {
  if constexpr (K == 4) {
    return idx < 2 ? (idx == 0 ? peers.base[0] : peers.base[1])
                   : (idx == 2 ? peers.base[2] : peers.base[3]);
  } else {
    return idx == 0 ? peers.base[0] : peers.base[1];
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(THREADS)
    v100_island_ar_kernel(const uint4 *__restrict__ in, void *__restrict__ out,
                          int total_packs, IslandBases peers,
                          IslandPeerBuffer *own, HostBridge *bridge,
                          int island, int lane, int num_islands) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  constexpr int STRIPE_PACKS = CTA_PACKS / K;
  constexpr int STRIPE_VECS =
      (IN_ELEM == ELEMENT_F16) ? (STRIPE_PACKS * 2) : STRIPE_PACKS;

  const int cta = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(own->local_cta_seq[cta]);
    own->local_cta_seq[cta] = next_seq;
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const uint4 v = global_pack < total_packs ? in[global_pack]
                                              : make_uint4(0u, 0u, 0u, 0u);
    st_vol_u4(&own->scatter_data[slot][cta][t], v);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->scatter_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  float4 local_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (t < STRIPE_VECS) {
    const int vec_idx = lane * STRIPE_VECS + t;
#pragma unroll
    for (int p = 0; p < K; ++p) {
      if constexpr (IN_ELEM == ELEMENT_F16) {
        const uint2 raw = ld_vol_u2(
            reinterpret_cast<const uint2 *>(peers.base[p]->scatter_data[slot][cta]) +
            vec_idx);
        local_sum = add_f4(local_sum, h4_to_f4(raw));
      } else {
        const uint4 raw = ld_vol_u4(&peers.base[p]->scatter_data[slot][cta][vec_idx]);
        local_sum = add_f4(local_sum, u4_to_f4(raw));
      }
    }
    st_wt_u4(&bridge->data[slot][island][cta][vec_idx], f4_to_u4(local_sum));
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_wt_u32(&bridge->tag[slot][island][lane][cta], seq);
    __threadfence_system();
    for (int other = 0; other < num_islands; ++other) {
      if (other != island) {
        while (ld_cv_u32(&bridge->tag[slot][other][lane][cta]) != seq) {
          spin_pause();
        }
      }
    }
    __threadfence_system();
  }
  __syncthreads();

  if (t < STRIPE_VECS) {
    const int vec_idx = lane * STRIPE_VECS + t;
    float4 total;
    if (num_islands == 2) {
      const float4 remote_sum =
          u4_to_f4(ld_cv_u4(&bridge->data[slot][1 - island][cta][vec_idx]));
      // Both islands add island 0 before island 1 so every rank observes bit-identical rounding.
      total = (island == 0) ? add_f4(local_sum, remote_sum)
                            : add_f4(remote_sum, local_sum);
    } else {
      total = (island == 0)
                  ? local_sum
                  : u4_to_f4(ld_cv_u4(&bridge->data[slot][0][cta][vec_idx]));
      for (int isl = 1; isl < num_islands; ++isl) {
        const float4 v =
            (isl == island)
                ? local_sum
                : u4_to_f4(ld_cv_u4(&bridge->data[slot][isl][cta][vec_idx]));
        total = add_f4(total, v);
      }
    }
    if constexpr (OUT_ELEM == ELEMENT_F16) {
      st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + t,
                f4_to_h4(total));
    } else {
      st_vol_u4(&own->gather_data[slot][cta][t], f4_to_u4(total));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->gather_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const int src_lane = t / STRIPE_PACKS;
    const int src_idx = t % STRIPE_PACKS;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      const uint2 narrowed = ld_vol_u2(
          reinterpret_cast<const uint2 *>(src_peer->gather_data[slot][cta]) +
          src_idx);
      if (global_pack < total_packs) {
        reinterpret_cast<uint2 *>(out)[global_pack] = narrowed;
      }
    } else {
      const uint4 full = ld_vol_u4(&src_peer->gather_data[slot][cta][src_idx]);
      if (global_pack < total_packs) {
        reinterpret_cast<uint4 *>(out)[global_pack] = full;
      }
    }
  }
}

template <int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(THREADS)
    v100_island_ar_nvlink_cross_kernel(const uint4 *__restrict__ in,
                                       void *__restrict__ out, int total_packs,
                                       IslandBases peers, IslandPeerBuffer *own,
                                       IslandPeerBuffer *partner,
                                       CrossWeights cw, int island, int lane) {
  constexpr int K = 4;
  const int cta = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(own->local_cta_seq[cta]);
    own->local_cta_seq[cta] = next_seq;
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const uint4 v = global_pack < total_packs ? in[global_pack]
                                              : make_uint4(0u, 0u, 0u, 0u);
    st_vol_u4(&own->scatter_data[slot][cta][t], v);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->scatter_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  const int lane_start = (CTA_PACKS * cw.cum[lane]) / cw.cum[K];
  const int lane_end = (CTA_PACKS * cw.cum[lane + 1]) / cw.cum[K];
  const int lane_packs = lane_end - lane_start;
  const int stripe_vecs =
      (IN_ELEM == ELEMENT_F16) ? (lane_packs * 2) : lane_packs;
  const int vec_base = (IN_ELEM == ELEMENT_F16) ? (lane_start * 2) : lane_start;

  float4 local_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (t < stripe_vecs) {
    const int vec_idx = vec_base + t;
#pragma unroll
    for (int p = 0; p < K; ++p) {
      const int src_p = (lane + p) & 3;
      if constexpr (IN_ELEM == ELEMENT_F16) {
        const uint2 raw = ld_vol_u2(
            reinterpret_cast<const uint2 *>(peers.base[src_p]->scatter_data[slot][cta]) +
            vec_idx);
        local_sum = add_f4(local_sum, h4_to_f4(raw));
      } else {
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[slot][cta][vec_idx]);
        local_sum = add_f4(local_sum, u4_to_f4(raw));
      }
    }
    st_vol_u4(&own->cross_data[slot][cta][t], f4_to_u4(local_sum));
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->cross_tag[slot][cta], seq);
    while (ld_vol_u32(&partner->cross_tag[slot][cta]) != seq) {
      spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  if (t < stripe_vecs) {
    const float4 remote_sum =
        u4_to_f4(ld_vol_u4(&partner->cross_data[slot][cta][t]));
    const float4 total = (island == 0) ? add_f4(local_sum, remote_sum)
                                       : add_f4(remote_sum, local_sum);
    if constexpr (OUT_ELEM == ELEMENT_F16) {
      st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + t,
                f4_to_h4(total));
    } else {
      st_vol_u4(&own->gather_data[slot][cta][t], f4_to_u4(total));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->gather_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    int src_lane = 0;
    int src_start = 0;
#pragma unroll
    for (int l = 0; l < K - 1; ++l) {
      const int next_start = (CTA_PACKS * cw.cum[l + 1]) / cw.cum[K];
      if (t >= next_start) {
        src_lane = l + 1;
        src_start = next_start;
      }
    }
    const int src_idx = t - src_start;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      const uint2 narrowed = ld_vol_u2(
          reinterpret_cast<const uint2 *>(src_peer->gather_data[slot][cta]) +
          src_idx);
      if (global_pack < total_packs) {
        reinterpret_cast<uint2 *>(out)[global_pack] = narrowed;
      }
    } else {
      const uint4 full = ld_vol_u4(&src_peer->gather_data[slot][cta][src_idx]);
      if (global_pack < total_packs) {
        reinterpret_cast<uint4 *>(out)[global_pack] = full;
      }
    }
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(ZC_1CTA_THREADS)
    v100_island_ar_zc_1cta_kernel(const uint4 *__restrict__ in,
                                   void *__restrict__ out, int total_packs,
                                   IslandBases peers, IslandPeerBuffer *own,
                                   ZcProxyBridge *zc, int island, int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(ld_vol_u32(&own->zc_global_seq));
    st_vol_u32(&own->zc_global_seq, next_seq);
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  uint4 *own_scat = &own->scatter_data[slot][0][0];
  for (int i = t; i < total_packs; i += ZC_1CTA_THREADS) {
    st_vol_u4(own_scat + i, in[i]);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][0], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->scatter_tag[slot][0]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  const int stripe_packs = (total_packs + K - 1) / K;
  const int base_pack = lane * stripe_packs;
  uint4 *own_gath = &own->gather_data[slot][0][0];

  if (stripe_packs <= ZC_1CTA_THREADS) {
    float4 reg_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 reg_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < stripe_packs) {
      const int gp = base_pack + t;
      if constexpr (IN_ELEM == ELEMENT_F16) {
        if (gp < total_packs) {
#pragma unroll
          for (int p = 0; p < K; ++p) {
            const uint4 raw =
                ld_vol_u4(&peers.base[p]->scatter_data[slot][0][0] + gp);
            reg_lo = add_f4(reg_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
            reg_hi = add_f4(reg_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        const uint2 h0 = f4_to_h4(reg_lo);
        const uint2 h1 = f4_to_h4(reg_hi);
        // Round local registers to match the F16 wire payload so both islands add identical operands.
        reg_lo = h4_to_f4(h0);
        reg_hi = h4_to_f4(h1);
        st_wt_u4(&zc->tx_data[slot][t], make_uint4(h0.x, h0.y, h1.x, h1.y));
      } else {
        if (gp < total_packs) {
#pragma unroll
          for (int p = 0; p < K; ++p) {
            const uint4 raw =
                ld_vol_u4(&peers.base[p]->scatter_data[slot][0][0] + gp);
            reg_lo = add_f4(reg_lo, u4_to_f4(raw));
          }
        }
        st_wt_u4(&zc->tx_data[slot][t], f4_to_u4(reg_lo));
      }
    }
    __syncthreads();
    if (t == 0) {
      st_wt_u32(&zc->tx_bytes[slot],
                static_cast<uint32_t>(stripe_packs * PACK_BYTES));
      __threadfence_system();
      st_wt_u32(&zc->tx_seq[slot], seq);
      while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(16);
#endif
      }
      __threadfence_system();
    }
    __syncthreads();
    if (t < stripe_packs) {
      const uint4 rem_u = ld_cv_u4(&zc->rx_data[slot][t]);
      if constexpr (IN_ELEM == ELEMENT_F16) {
        const float4 rem_lo = h4_to_f4(make_uint2(rem_u.x, rem_u.y));
        const float4 rem_hi = h4_to_f4(make_uint2(rem_u.z, rem_u.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(reg_lo, rem_lo) : add_f4(rem_lo, reg_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(reg_hi, rem_hi) : add_f4(rem_hi, reg_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        st_vol_u4(own_gath + t, make_uint4(h0.x, h0.y, h1.x, h1.y));
      } else {
        const float4 rem_f = u4_to_f4(rem_u);
        const float4 tot =
            (island == 0) ? add_f4(reg_lo, rem_f) : add_f4(rem_f, reg_lo);
        if constexpr (OUT_ELEM == ELEMENT_F16) {
          st_vol_u2(reinterpret_cast<uint2 *>(own_gath) + t, f4_to_h4(tot));
        } else {
          st_vol_u4(own_gath + t, f4_to_u4(tot));
        }
      }
    }
  } else {
    uint4 *tmp_local = own_gath + stripe_packs;
    for (int i = t; i < stripe_packs; i += ZC_1CTA_THREADS) {
      const int gp = base_pack + i;
      if constexpr (IN_ELEM == ELEMENT_F16) {
        float4 slo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 shi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gp < total_packs) {
#pragma unroll
          for (int p = 0; p < K; ++p) {
            const uint4 raw =
                ld_vol_u4(&peers.base[p]->scatter_data[slot][0][0] + gp);
            slo = add_f4(slo, h4_to_f4(make_uint2(raw.x, raw.y)));
            shi = add_f4(shi, h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        const uint2 h0 = f4_to_h4(slo);
        const uint2 h1 = f4_to_h4(shi);
        const uint4 packed = make_uint4(h0.x, h0.y, h1.x, h1.y);
        tmp_local[i] = packed;
        st_wt_u4(&zc->tx_data[slot][i], packed);
      } else {
        float4 sf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gp < total_packs) {
#pragma unroll
          for (int p = 0; p < K; ++p) {
            const uint4 raw =
                ld_vol_u4(&peers.base[p]->scatter_data[slot][0][0] + gp);
            sf = add_f4(sf, u4_to_f4(raw));
          }
        }
        const uint4 packed = f4_to_u4(sf);
        tmp_local[i] = packed;
        st_wt_u4(&zc->tx_data[slot][i], packed);
      }
    }
    __syncthreads();
    if (t == 0) {
      st_wt_u32(&zc->tx_bytes[slot],
                static_cast<uint32_t>(stripe_packs * PACK_BYTES));
      __threadfence_system();
      st_wt_u32(&zc->tx_seq[slot], seq);
      while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(16);
#endif
      }
      __threadfence_system();
    }
    __syncthreads();
    for (int i = t; i < stripe_packs; i += ZC_1CTA_THREADS) {
      const uint4 loc_u = tmp_local[i];
      const uint4 rem_u = ld_cv_u4(&zc->rx_data[slot][i]);
      if constexpr (IN_ELEM == ELEMENT_F16) {
        const float4 loc_lo = h4_to_f4(make_uint2(loc_u.x, loc_u.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc_u.z, loc_u.w));
        const float4 rem_lo = h4_to_f4(make_uint2(rem_u.x, rem_u.y));
        const float4 rem_hi = h4_to_f4(make_uint2(rem_u.z, rem_u.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        st_vol_u4(own_gath + i, make_uint4(h0.x, h0.y, h1.x, h1.y));
      } else {
        const float4 loc_f = u4_to_f4(loc_u);
        const float4 rem_f = u4_to_f4(rem_u);
        const float4 tot =
            (island == 0) ? add_f4(loc_f, rem_f) : add_f4(rem_f, loc_f);
        if constexpr (OUT_ELEM == ELEMENT_F16) {
          st_vol_u2(reinterpret_cast<uint2 *>(own_gath) + i, f4_to_h4(tot));
        } else {
          st_vol_u4(own_gath + i, f4_to_u4(tot));
        }
      }
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][0], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->gather_tag[slot][0]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  for (int i = t; i < total_packs; i += ZC_1CTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      reinterpret_cast<uint2 *>(out)[i] = ld_vol_u2(
          reinterpret_cast<const uint2 *>(&src_peer->gather_data[slot][0][0]) +
          src_idx);
    } else {
      reinterpret_cast<uint4 *>(out)[i] =
          ld_vol_u4(&src_peer->gather_data[slot][0][0] + src_idx);
    }
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(THREADS)
    v100_island_ar_zc_kernel(const uint4 *__restrict__ in, void *__restrict__ out,
                             int total_packs, IslandBases peers,
                             IslandPeerBuffer *own, ZcProxyBridge *zc,
                             int island, int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  constexpr int STRIPE_PACKS = CTA_PACKS / K;
  constexpr bool F16_BOTH =
      (IN_ELEM == ELEMENT_F16 && OUT_ELEM == ELEMENT_F16);
  constexpr int TX_PACKS = F16_BOTH ? STRIPE_PACKS : STRIPE_PACKS;

  const int cta = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  // Single grid-wide sequence avoids CTA desync across mixed M=1 and M=5 CUDA graphs.
  __shared__ uint32_t s_seq;
  if (t == 0) {
    s_seq = next_nonzero_seq(ld_vol_u32(&own->zc_global_seq));
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const uint4 v = global_pack < total_packs ? in[global_pack]
                                              : make_uint4(0u, 0u, 0u, 0u);
    st_vol_u4(&own->scatter_data[slot][cta][t], v);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->scatter_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  float4 local_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 local_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (t < STRIPE_PACKS) {
    const int pack_idx = lane * STRIPE_PACKS + t;
    if constexpr (F16_BOTH) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const uint4 raw =
            ld_vol_u4(&peers.base[p]->scatter_data[slot][cta][pack_idx]);
        local_lo = add_f4(local_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        local_hi = add_f4(local_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
      const uint2 h0 = f4_to_h4(local_lo);
      const uint2 h1 = f4_to_h4(local_hi);
      // Round local registers to match the F16 wire payload so both islands add identical operands.
      local_lo = h4_to_f4(h0);
      local_hi = h4_to_f4(h1);
      st_wt_u4(&zc->tx_data[slot][cta * TX_PACKS + t],
               make_uint4(h0.x, h0.y, h1.x, h1.y));
    } else {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const uint4 raw =
            ld_vol_u4(&peers.base[p]->scatter_data[slot][cta][pack_idx]);
        local_lo = add_f4(local_lo, u4_to_f4(raw));
      }
      st_wt_u4(&zc->tx_data[slot][cta * TX_PACKS + t], f4_to_u4(local_lo));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    const uint32_t done = atomicAdd(&own->zc_cta_done[slot], 1u) + 1u;
    if (done == gridDim.x) {
      own->zc_cta_done[slot] = 0u;
      st_vol_u32(&own->zc_global_seq, seq);
      st_wt_u32(&zc->tx_bytes[slot],
                static_cast<uint32_t>(gridDim.x) *
                    static_cast<uint32_t>(TX_PACKS * PACK_BYTES));
      __threadfence_system();
      st_wt_u32(&zc->tx_seq[slot], seq);
      while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
        spin_pause();
      }
      __threadfence_system();
      st_vol_u32(&own->zc_rx_ready[slot], seq);
    } else {
      while (ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
        spin_pause();
      }
      __threadfence_system();
    }
  }
  __syncthreads();

  if (t < STRIPE_PACKS) {
    const uint4 rem_u = ld_cv_u4(&zc->rx_data[slot][cta * TX_PACKS + t]);
    if constexpr (F16_BOTH) {
      const float4 rem_lo = h4_to_f4(make_uint2(rem_u.x, rem_u.y));
      const float4 rem_hi = h4_to_f4(make_uint2(rem_u.z, rem_u.w));
      const float4 tot_lo =
          (island == 0) ? add_f4(local_lo, rem_lo) : add_f4(rem_lo, local_lo);
      const float4 tot_hi =
          (island == 0) ? add_f4(local_hi, rem_hi) : add_f4(rem_hi, local_hi);
      const uint2 h0 = f4_to_h4(tot_lo);
      const uint2 h1 = f4_to_h4(tot_hi);
      st_vol_u4(&own->gather_data[slot][cta][t],
                make_uint4(h0.x, h0.y, h1.x, h1.y));
    } else {
      const float4 rem_f = u4_to_f4(rem_u);
      const float4 tot =
          (island == 0) ? add_f4(local_lo, rem_f) : add_f4(rem_f, local_lo);
      if constexpr (OUT_ELEM == ELEMENT_F16) {
        st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + t,
                  f4_to_h4(tot));
      } else {
        st_vol_u4(&own->gather_data[slot][cta][t], f4_to_u4(tot));
      }
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->gather_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const int src_lane = t / STRIPE_PACKS;
    const int src_idx = t % STRIPE_PACKS;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      const uint2 narrowed = ld_vol_u2(
          reinterpret_cast<const uint2 *>(src_peer->gather_data[slot][cta]) +
          src_idx);
      if (global_pack < total_packs) {
        reinterpret_cast<uint2 *>(out)[global_pack] = narrowed;
      }
    } else {
      const uint4 full = ld_vol_u4(&src_peer->gather_data[slot][cta][src_idx]);
      if (global_pack < total_packs) {
        reinterpret_cast<uint4 *>(out)[global_pack] = full;
      }
    }
  }
}

template <int K>
__device__ __forceinline__ LargePeerBuffer *select_large_peer(
    const LargeIslandBases &peers, int idx) {
  if constexpr (K == 8) {
    if (idx < 4) {
      return idx < 2 ? (idx == 0 ? peers.base[0] : peers.base[1])
                     : (idx == 2 ? peers.base[2] : peers.base[3]);
    } else {
      return idx < 6 ? (idx == 4 ? peers.base[4] : peers.base[5])
                     : (idx == 6 ? peers.base[6] : peers.base[7]);
    }
  } else if constexpr (K == 4) {
    return idx < 2 ? (idx == 0 ? peers.base[0] : peers.base[1])
                   : (idx == 2 ? peers.base[2] : peers.base[3]);
  } else {
    return idx == 0 ? peers.base[0] : peers.base[1];
  }
}

template <int K, int IN_ELEM>
__global__ void __launch_bounds__(THREADS)
    v100_island_stage1_rs_kernel(const uint4 *__restrict__ in, int total_packs,
                                 IslandBases peers, IslandPeerBuffer *own,
                                 int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  constexpr int STRIPE_PACKS = CTA_PACKS / K;
  constexpr int STRIPE_VECS =
      (IN_ELEM == ELEMENT_F16) ? (STRIPE_PACKS * 2) : STRIPE_PACKS;

  const int cta = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(own->stage_rs_seq[cta]);
    own->stage_rs_seq[cta] = next_seq;
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const uint4 v = global_pack < total_packs ? in[global_pack]
                                              : make_uint4(0u, 0u, 0u, 0u);
    st_vol_u4(&own->scatter_data[slot][cta][t], v);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->stage_rs_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->stage_rs_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  if (t < STRIPE_VECS) {
    const int vec_idx = lane * STRIPE_VECS + t;
    float4 local_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < K; ++p) {
      if constexpr (IN_ELEM == ELEMENT_F16) {
        const uint2 raw = ld_vol_u2(
            reinterpret_cast<const uint2 *>(peers.base[p]->scatter_data[slot][cta]) +
            vec_idx);
        local_sum = add_f4(local_sum, h4_to_f4(raw));
      } else {
        const uint4 raw =
            ld_vol_u4(&peers.base[p]->scatter_data[slot][cta][vec_idx]);
        local_sum = add_f4(local_sum, u4_to_f4(raw));
      }
    }
    own->stage_contig_local[cta * STRIPE_VECS + t] = f4_to_u4(local_sum);
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(THREADS)
    v100_island_stage3_ag_kernel(void *__restrict__ out, int total_packs,
                                 IslandBases peers, IslandPeerBuffer *own,
                                 int island, int num_islands,
                                 int remote_stride_vecs) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  constexpr int STRIPE_PACKS = CTA_PACKS / K;
  constexpr int STRIPE_VECS =
      (IN_ELEM == ELEMENT_F16) ? (STRIPE_PACKS * 2) : STRIPE_PACKS;

  const int cta = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(own->stage_ag_seq[cta]);
    own->stage_ag_seq[cta] = next_seq;
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  if (t < STRIPE_VECS) {
    const float4 local_sum =
        u4_to_f4(own->stage_contig_local[cta * STRIPE_VECS + t]);
    float4 total;
    if (num_islands == 2) {
      const float4 remote_sum =
          u4_to_f4(own->stage_contig_remote[cta * STRIPE_VECS + t]);
      total = (island == 0) ? add_f4(local_sum, remote_sum)
                            : add_f4(remote_sum, local_sum);
    } else {
      int rem_slot = 0;
      total = (island == 0)
                  ? local_sum
                  : u4_to_f4(
                        own->stage_contig_remote[(rem_slot++) * remote_stride_vecs +
                                                 cta * STRIPE_VECS + t]);
      for (int isl = 1; isl < num_islands; ++isl) {
        const float4 v =
            (isl == island)
                ? local_sum
                : u4_to_f4(
                      own->stage_contig_remote[(rem_slot++) * remote_stride_vecs +
                                               cta * STRIPE_VECS + t]);
        total = add_f4(total, v);
      }
    }
    if constexpr (OUT_ELEM == ELEMENT_F16) {
      st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + t,
                f4_to_h4(total));
    } else {
      st_vol_u4(&own->gather_data[slot][cta][t], f4_to_u4(total));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->stage_ag_tag[slot][cta], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->stage_ag_tag[slot][cta]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  if (t < CTA_PACKS) {
    const int global_pack = cta * CTA_PACKS + t;
    const int src_lane = t / STRIPE_PACKS;
    const int src_idx = t % STRIPE_PACKS;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      const uint2 narrowed = ld_vol_u2(
          reinterpret_cast<const uint2 *>(src_peer->gather_data[slot][cta]) +
          src_idx);
      if (global_pack < total_packs) {
        reinterpret_cast<uint2 *>(out)[global_pack] = narrowed;
      }
    } else {
      const uint4 full = ld_vol_u4(&src_peer->gather_data[slot][cta][src_idx]);
      if (global_pack < total_packs) {
        reinterpret_cast<uint4 *>(out)[global_pack] = full;
      }
    }
  }
}

template <int K>
__global__ void __launch_bounds__(THREADS)
    v100_island_large_barrier_kernel(LargeIslandBases peers,
                                     LargePeerBuffer *own, int phase) {
  const int t = static_cast<int>(threadIdx.x);
  __shared__ uint32_t s_seq;
  if (t == 0) {
    __threadfence_system();
    const uint32_t next_seq = next_nonzero_seq(own->seq[phase]);
    own->seq[phase] = next_seq;
    s_seq = next_seq;
    const int slot = static_cast<int>(next_seq & RING_MASK);
    uint32_t *tag_ptr = (phase == 0) ? &own->rs_tag[slot] : &own->ag_tag[slot];
    st_vol_u32(tag_ptr, next_seq);
  }
  __syncthreads();
  if (t < K) {
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & RING_MASK);
    LargePeerBuffer *peer = select_large_peer<K>(peers, t);
    const uint32_t *peer_tag =
        (phase == 0) ? &peer->rs_tag[slot] : &peer->ag_tag[slot];
    while (ld_vol_u32(peer_tag) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
}

__global__ void __launch_bounds__(THREADS)
    v100_island_large_cross_barrier_kernel(LargePeerBuffer *own,
                                           LargePeerBuffer *partner) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint32_t next_seq = next_nonzero_seq(own->cross_seq);
    own->cross_seq = next_seq;
    const int slot = static_cast<int>(next_seq & RING_MASK);
    st_vol_u32(&own->cross_tag[slot], next_seq);
    while (ld_vol_u32(&partner->cross_tag[slot]) != next_seq) {
      spin_pause();
    }
    __threadfence_system();
  }
}

__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_nvlink_exchange_kernel(int stripe_packs, int stripe_off,
                                             LargePeerBuffer *own,
                                             const LargePeerBuffer *partner) {
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < stripe_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    own->stripe_remote[stripe_off + idx] =
        ld_vol_u4(&partner->stripe_local[stripe_off + idx]);
  }
}

template <int IN_ELEM>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_weighted_kernel(int total_packs, int stripe_start,
                                         int stripe_packs,
                                         LargeIslandBases peers,
                                         LargePeerBuffer *own, int lane) {
  constexpr int K = 4;
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < stripe_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    const int global_pack = stripe_start + idx;
    if (global_pack >= total_packs) {
      own->stripe_local[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    if constexpr (IN_ELEM == ELEMENT_F16) {
      float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) & 3;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[global_pack]);
        sum_lo = add_f4(sum_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum_hi = add_f4(sum_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
      const uint2 h0 = f4_to_h4(sum_lo);
      const uint2 h1 = f4_to_h4(sum_hi);
      own->stripe_local[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    } else {
      float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) & 3;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[global_pack]);
        sum = add_f4(sum, u4_to_f4(raw));
      }
      own->stripe_local[idx] = f4_to_u4(sum);
    }
  }
}

template <int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_ag_weighted_kernel(void *__restrict__ out,
                                         int total_packs, CrossWeights cw,
                                         LargeIslandBases peers, int lane) {
  constexpr int K = 4;
  const int bid = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int sl = (lane + bid) & 3;
  const int peer_blocks = gdim >> 2;
  const int peer_bid = bid >> 2;
  const int start = static_cast<int>(
      (static_cast<int64_t>(total_packs) * cw.cum[sl]) / cw.cum[K]);
  const int end = static_cast<int>(
      (static_cast<int64_t>(total_packs) * cw.cum[sl + 1]) / cw.cum[K]);
  const int count = end - start;
  const LargePeerBuffer *src_peer = select_large_peer<4>(peers, sl);
  for (int i = peer_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       i < count; i += peer_blocks * LARGE_THREADS) {
    const int global_pack = start + i;
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      reinterpret_cast<uint2 *>(out)[global_pack] =
          ld_vol_u2(reinterpret_cast<const uint2 *>(src_peer->stripe_local) + i);
    } else {
      reinterpret_cast<uint4 *>(out)[global_pack] =
          ld_vol_u4(&src_peer->stripe_local[i]);
    }
  }
}

template <int K, int IN_ELEM>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_kernel(int total_packs, int stripe_packs,
                                int scatter_off, int stripe_off,
                                LargeIslandBases peers, LargePeerBuffer *own,
                                int lane) {
  const int base_pack = lane * stripe_packs;
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < stripe_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    const int global_pack = base_pack + idx;
    if (global_pack >= total_packs) {
      own->stripe_local[stripe_off + idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    if constexpr (IN_ELEM == ELEMENT_F16) {
      float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw = ld_vol_u4(
            &peers.base[src_p]->scatter_data[scatter_off + global_pack]);
        sum_lo = add_f4(sum_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum_hi = add_f4(sum_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
      const uint2 h0 = f4_to_h4(sum_lo);
      const uint2 h1 = f4_to_h4(sum_hi);
      own->stripe_local[stripe_off + idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    } else {
      float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw = ld_vol_u4(
            &peers.base[src_p]->scatter_data[scatter_off + global_pack]);
        sum = add_f4(sum, u4_to_f4(raw));
      }
      own->stripe_local[stripe_off + idx] = f4_to_u4(sum);
    }
  }
}

__device__ __forceinline__ int scatter_local_rs_idx(int pack_idx,
                                                    int band_row_packs,
                                                    int dst_row_packs,
                                                    int dst_col_off) {
  const int row = pack_idx / band_row_packs;
  const int col = pack_idx - row * band_row_packs;
  return row * dst_row_packs + dst_col_off + col;
}

template <int IN_ELEM, int OUT_ELEM, bool SCATTER = false>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_add_kernel(int stripe_packs, int stripe_off,
                                 LargePeerBuffer *own, int island,
                                 int num_islands, int remote_stride_packs,
                                 uint4 *__restrict__ dst = nullptr,
                                 int band_row_packs = 0,
                                 int dst_row_packs = 0,
                                 int dst_col_off = 0) {
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < stripe_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + idx])
                              : own->stripe_local[stripe_off + idx];
    if constexpr (IN_ELEM == ELEMENT_F16) {
      float4 tot_lo;
      float4 tot_hi;
      if (num_islands == 2) {
        const uint4 rem = SCATTER ? __ldg(&own->stripe_remote[stripe_off + idx])
                                  : own->stripe_remote[stripe_off + idx];
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 rem_lo = h4_to_f4(make_uint2(rem.x, rem.y));
        const float4 rem_hi = h4_to_f4(make_uint2(rem.z, rem.w));
        tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
      } else {
        int rem_slot = 0;
        const uint4 first = (island == 0)
                                ? loc
                                : own->stripe_remote[stripe_off +
                                                     (rem_slot++) *
                                                         remote_stride_packs +
                                                     idx];
        tot_lo = h4_to_f4(make_uint2(first.x, first.y));
        tot_hi = h4_to_f4(make_uint2(first.z, first.w));
        for (int isl = 1; isl < num_islands; ++isl) {
          const uint4 v =
              (isl == island)
                  ? loc
                  : own->stripe_remote[stripe_off +
                                       (rem_slot++) * remote_stride_packs + idx];
          tot_lo = add_f4(tot_lo, h4_to_f4(make_uint2(v.x, v.y)));
          tot_hi = add_f4(tot_hi, h4_to_f4(make_uint2(v.z, v.w)));
        }
      }
      const uint2 h0 = f4_to_h4(tot_lo);
      const uint2 h1 = f4_to_h4(tot_hi);
      const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
      if constexpr (SCATTER) {
        dst[scatter_local_rs_idx(idx, band_row_packs, dst_row_packs,
                                 dst_col_off)] = out_pack;
      } else {
        own->stripe_local[stripe_off + idx] = out_pack;
      }
    } else {
      float4 tot;
      if (num_islands == 2) {
        const uint4 rem = own->stripe_remote[stripe_off + idx];
        const float4 loc_f = u4_to_f4(loc);
        const float4 rem_f = u4_to_f4(rem);
        tot = (island == 0) ? add_f4(loc_f, rem_f) : add_f4(rem_f, loc_f);
      } else {
        int rem_slot = 0;
        const uint4 first = (island == 0)
                                ? loc
                                : own->stripe_remote[stripe_off +
                                                     (rem_slot++) *
                                                         remote_stride_packs +
                                                     idx];
        tot = u4_to_f4(first);
        for (int isl = 1; isl < num_islands; ++isl) {
          const uint4 v =
              (isl == island)
                  ? loc
                  : own->stripe_remote[stripe_off +
                                       (rem_slot++) * remote_stride_packs + idx];
          tot = add_f4(tot, u4_to_f4(v));
        }
      }
      if constexpr (OUT_ELEM == ELEMENT_F16) {
        reinterpret_cast<uint2 *>(own->stripe_local + stripe_off)[idx] =
            f4_to_h4(tot);
      } else {
        own->stripe_local[stripe_off + idx] = f4_to_u4(tot);
      }
    }
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_ag_kernel(void *__restrict__ out, int total_packs,
                                int stripe_packs, int stripe_off, int lane,
                                LargeIslandBases peers) {
  const int n_blocks = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  for (int p = 0; p < K; ++p) {
    const int sl = (lane + p) % K;
    const int start = sl * stripe_packs;
    if (start >= total_packs) {
      continue;
    }
    const int count = min(stripe_packs, total_packs - start);
    const LargePeerBuffer *src_peer = select_large_peer<K>(peers, sl);
    for (int i = bid * LARGE_THREADS + tid; i < count;
         i += n_blocks * LARGE_THREADS) {
      const int global_pack = start + i;
      const int src_idx = stripe_off + i;
      if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
        reinterpret_cast<uint2 *>(out)[global_pack] = ld_vol_u2(
            reinterpret_cast<const uint2 *>(src_peer->stripe_local) + src_idx);
      } else {
        reinterpret_cast<uint4 *>(out)[global_pack] =
            ld_vol_u4(&src_peer->stripe_local[src_idx]);
      }
    }
  }
}

__device__ __forceinline__ int8_t extract_i8(uint32_t word, int byte_idx) {
  return static_cast<int8_t>(
      static_cast<uint8_t>((word >> (byte_idx * 8)) & 0xffu));
}

__device__ __forceinline__ float4 dequant_i8_f4(uint32_t word, float scale) {
  return make_float4(static_cast<float>(extract_i8(word, 0)) * scale,
                     static_cast<float>(extract_i8(word, 1)) * scale,
                     static_cast<float>(extract_i8(word, 2)) * scale,
                     static_cast<float>(extract_i8(word, 3)) * scale);
}

__device__ __forceinline__ uint32_t quant_f4_i8(const float4 &f,
                                                float inv_scale) {
  auto q = [&](float v) -> uint32_t {
    const int qi = min(127, max(-127, __float2int_rn(v * inv_scale)));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  };
  return q(f.x) | (q(f.y) << 8) | (q(f.z) << 16) | (q(f.w) << 24);
}

__device__ __forceinline__ float max_abs_f4(float cur, const float4 &f) {
  cur = fmaxf(cur, fabsf(f.x));
  cur = fmaxf(cur, fabsf(f.y));
  cur = fmaxf(cur, fabsf(f.z));
  return fmaxf(cur, fabsf(f.w));
}

// Round dequantized remote values through fp16 to match stripe_local so all islands stay bit-exact.
__device__ __forceinline__ float4 round_f4_f16(const float4 &v) {
  return h4_to_f4(f4_to_h4(v));
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_int8_kernel(int total_packs, int stripe_packs,
                                     int n_sbs, int scatter_off, int stripe_off,
                                     int q_off, LargeIslandBases peers,
                                     LargePeerBuffer *own, int lane) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;
  const int base_pack = lane * stripe_packs;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;

    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp0]);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp1]);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }

    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    const int q_base = q_off + sb * INT8_SB_OUT_PACKS;
    const uint4 loc_q = make_uint4(
        quant_f4_i8(sum0_lo, inv_scale), quant_f4_i8(sum0_hi, inv_scale),
        quant_f4_i8(sum1_lo, inv_scale), quant_f4_i8(sum1_hi, inv_scale));
    own->stripe_q_local[q_base + g] = loc_q;

    // Store dequantized local stripe so both islands sum identical operands.
    if (p0 < stripe_packs) {
      const uint2 h0 = f4_to_h4(dequant_i8_f4(loc_q.x, scale_f));
      const uint2 h1 = f4_to_h4(dequant_i8_f4(loc_q.y, scale_f));
      own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
    if (p1 < stripe_packs) {
      const uint2 h0 = f4_to_h4(dequant_i8_f4(loc_q.z, scale_f));
      const uint2 h1 = f4_to_h4(dequant_i8_f4(loc_q.w, scale_f));
      own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }

    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      own->stripe_q_local[q_base + INT8_SB_GROUPS] =
          make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                     packed_scales[3]);
    }
  }
}

template <bool SCATTER = false>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_add_int8_kernel(int stripe_packs, int n_sbs,
                                      int stripe_off, LargePeerBuffer *own,
                                      int island, int num_islands,
                                      int remote_stride_packs,
                                      uint4 *__restrict__ dst = nullptr,
                                      int band_row_packs = 0,
                                      int dst_row_packs = 0,
                                      int dst_col_off = 0) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    if (num_islands == 2) {
      const int q_base = stripe_off + sb * INT8_SB_OUT_PACKS;
      const uint4 scales_u4 = own->stripe_remote[q_base + INT8_SB_GROUPS];
      const unsigned short *scales_h16 =
          reinterpret_cast<const unsigned short *>(&scales_u4);
      const float scale = __half2float(__ushort_as_half(scales_h16[g]));
      const uint4 rem_q = own->stripe_remote[q_base + g];

      if (p0 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p0])
                                  : own->stripe_local[stripe_off + p0];
        const float4 rem_lo = round_f4_f16(dequant_i8_f4(rem_q.x, scale));
        const float4 rem_hi = round_f4_f16(dequant_i8_f4(rem_q.y, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p0, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p0] = out_pack;
        }
      }
      if (p1 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p1])
                                  : own->stripe_local[stripe_off + p1];
        const float4 rem_lo = round_f4_f16(dequant_i8_f4(rem_q.z, scale));
        const float4 rem_hi = round_f4_f16(dequant_i8_f4(rem_q.w, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p1, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p1] = out_pack;
        }
      }
    } else {
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int rem_slot = 0;
      for (int isl = 0; isl < num_islands; ++isl) {
        if (isl == island) {
          if (p0 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p0];
            sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
          if (p1 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p1];
            sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
        } else {
          const int q_base =
              stripe_off + (rem_slot++) * remote_stride_packs + sb * INT8_SB_OUT_PACKS;
          const uint4 scales_u4 = own->stripe_remote[q_base + INT8_SB_GROUPS];
          const unsigned short *scales_h16 =
              reinterpret_cast<const unsigned short *>(&scales_u4);
          const float scale = __half2float(__ushort_as_half(scales_h16[g]));
          const uint4 rem_q = own->stripe_remote[q_base + g];
          if (p0 < stripe_packs) {
            sum0_lo = add_f4(sum0_lo, round_f4_f16(dequant_i8_f4(rem_q.x, scale)));
            sum0_hi = add_f4(sum0_hi, round_f4_f16(dequant_i8_f4(rem_q.y, scale)));
          }
          if (p1 < stripe_packs) {
            sum1_lo = add_f4(sum1_lo, round_f4_f16(dequant_i8_f4(rem_q.z, scale)));
            sum1_hi = add_f4(sum1_hi, round_f4_f16(dequant_i8_f4(rem_q.w, scale)));
          }
        }
      }
      if (p0 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum0_lo);
        const uint2 h1 = f4_to_h4(sum0_hi);
        own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
      if (p1 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum1_lo);
        const uint2 h1 = f4_to_h4(sum1_hi);
        own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
    }
  }
}

__device__ __forceinline__ uint32_t quant_bias_u(float v, float inv_scale,
                                                 int max_q) {
  const int qi = min(max_q, max(-max_q, __float2int_rn(v * inv_scale)));
  return static_cast<uint32_t>(qi + max_q);
}

__device__ __forceinline__ float dequant_bias_f(uint32_t u, int max_q,
                                                float scale) {
  return static_cast<float>(static_cast<int>(u) - max_q) * scale;
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_int6_kernel(int total_packs, int stripe_packs,
                                     int n_sbs, int scatter_off, int stripe_off,
                                     int q_off, LargeIslandBases peers,
                                     LargePeerBuffer *own, int lane) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;
  const int base_pack = lane * stripe_packs;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;

    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp0]);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp1]);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }

    if (p0 < stripe_packs) {
      const uint2 h0 = f4_to_h4(sum0_lo);
      const uint2 h1 = f4_to_h4(sum0_hi);
      own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
    if (p1 < stripe_packs) {
      const uint2 h0 = f4_to_h4(sum1_lo);
      const uint2 h1 = f4_to_h4(sum1_hi);
      own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }

    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h = __float2half(max_abs * (1.0f / 31.0f));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    const uint32_t q0 = quant_bias_u(sum0_lo.x, inv_scale, 31);
    const uint32_t q1 = quant_bias_u(sum0_lo.y, inv_scale, 31);
    const uint32_t q2 = quant_bias_u(sum0_lo.z, inv_scale, 31);
    const uint32_t q3 = quant_bias_u(sum0_lo.w, inv_scale, 31);
    const uint32_t q4 = quant_bias_u(sum0_hi.x, inv_scale, 31);
    const uint32_t q5 = quant_bias_u(sum0_hi.y, inv_scale, 31);
    const uint32_t q6 = quant_bias_u(sum0_hi.z, inv_scale, 31);
    const uint32_t q7 = quant_bias_u(sum0_hi.w, inv_scale, 31);
    const uint32_t q8 = quant_bias_u(sum1_lo.x, inv_scale, 31);
    const uint32_t q9 = quant_bias_u(sum1_lo.y, inv_scale, 31);
    const uint32_t q10 = quant_bias_u(sum1_lo.z, inv_scale, 31);
    const uint32_t q11 = quant_bias_u(sum1_lo.w, inv_scale, 31);
    const uint32_t q12 = quant_bias_u(sum1_hi.x, inv_scale, 31);
    const uint32_t q13 = quant_bias_u(sum1_hi.y, inv_scale, 31);
    const uint32_t q14 = quant_bias_u(sum1_hi.z, inv_scale, 31);
    const uint32_t q15 = quant_bias_u(sum1_hi.w, inv_scale, 31);

    const uint32_t w0 = q0 | (q1 << 6) | (q2 << 12) | (q3 << 18) | (q4 << 24) |
                        ((q5 & 0x3u) << 30);
    const uint32_t w1 = (q5 >> 2) | (q6 << 4) | (q7 << 10) | (q8 << 16) |
                        (q9 << 22) | ((q10 & 0xfu) << 28);
    const uint32_t w2 = (q10 >> 4) | (q11 << 2) | (q12 << 8) | (q13 << 14) |
                        (q14 << 20) | (q15 << 26);

    const int q_base = q_off + sb * INT6_SB_OUT_PACKS;
    uint32_t *q_u32 = reinterpret_cast<uint32_t *>(&own->stripe_q_local[q_base]);
    q_u32[g] = w0;
    q_u32[8 + g] = w1;
    q_u32[16 + g] = w2;

    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      own->stripe_q_local[q_base + 6] =
          make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                     packed_scales[3]);
    }
  }
}

template <bool SCATTER = false>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_add_int6_kernel(int stripe_packs, int n_sbs,
                                      int stripe_off, LargePeerBuffer *own,
                                      int island, int num_islands,
                                      int remote_stride_packs,
                                      uint4 *__restrict__ dst = nullptr,
                                      int band_row_packs = 0,
                                      int dst_row_packs = 0,
                                      int dst_col_off = 0) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    if (num_islands == 2) {
      const int q_base = stripe_off + sb * INT6_SB_OUT_PACKS;
      const uint4 scales_u4 = own->stripe_remote[q_base + 6];
      const unsigned short *scales_h16 =
          reinterpret_cast<const unsigned short *>(&scales_u4);
      const float scale = __half2float(__ushort_as_half(scales_h16[g]));

      const uint32_t *q_u32 =
          reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
      const uint32_t w0 = q_u32[g];
      const uint32_t w1 = q_u32[8 + g];
      const uint32_t w2 = q_u32[16 + g];

      if (p0 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p0])
                                  : own->stripe_local[stripe_off + p0];
        const float4 rem_lo = make_float4(
            dequant_bias_f(w0 & 0x3fu, 31, scale),
            dequant_bias_f((w0 >> 6) & 0x3fu, 31, scale),
            dequant_bias_f((w0 >> 12) & 0x3fu, 31, scale),
            dequant_bias_f((w0 >> 18) & 0x3fu, 31, scale));
        const float4 rem_hi = make_float4(
            dequant_bias_f((w0 >> 24) & 0x3fu, 31, scale),
            dequant_bias_f(((w0 >> 30) & 0x3u) | ((w1 & 0xfu) << 2), 31, scale),
            dequant_bias_f((w1 >> 4) & 0x3fu, 31, scale),
            dequant_bias_f((w1 >> 10) & 0x3fu, 31, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p0, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p0] = out_pack;
        }
      }
      if (p1 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p1])
                                  : own->stripe_local[stripe_off + p1];
        const float4 rem_lo = make_float4(
            dequant_bias_f((w1 >> 16) & 0x3fu, 31, scale),
            dequant_bias_f((w1 >> 22) & 0x3fu, 31, scale),
            dequant_bias_f(((w1 >> 28) & 0xfu) | ((w2 & 0x3u) << 4), 31, scale),
            dequant_bias_f((w2 >> 2) & 0x3fu, 31, scale));
        const float4 rem_hi = make_float4(
            dequant_bias_f((w2 >> 8) & 0x3fu, 31, scale),
            dequant_bias_f((w2 >> 14) & 0x3fu, 31, scale),
            dequant_bias_f((w2 >> 20) & 0x3fu, 31, scale),
            dequant_bias_f((w2 >> 26) & 0x3fu, 31, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p1, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p1] = out_pack;
        }
      }
    } else {
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int rem_slot = 0;
      for (int isl = 0; isl < num_islands; ++isl) {
        if (isl == island) {
          if (p0 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p0];
            sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
          if (p1 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p1];
            sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
        } else {
          const int q_base =
              stripe_off + (rem_slot++) * remote_stride_packs + sb * INT6_SB_OUT_PACKS;
          const uint4 scales_u4 = own->stripe_remote[q_base + 6];
          const unsigned short *scales_h16 =
              reinterpret_cast<const unsigned short *>(&scales_u4);
          const float scale = __half2float(__ushort_as_half(scales_h16[g]));
          const uint32_t *q_u32 =
              reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
          const uint32_t w0 = q_u32[g];
          const uint32_t w1 = q_u32[8 + g];
          const uint32_t w2 = q_u32[16 + g];
          if (p0 < stripe_packs) {
            const float4 rem_lo = make_float4(
                dequant_bias_f(w0 & 0x3fu, 31, scale),
                dequant_bias_f((w0 >> 6) & 0x3fu, 31, scale),
                dequant_bias_f((w0 >> 12) & 0x3fu, 31, scale),
                dequant_bias_f((w0 >> 18) & 0x3fu, 31, scale));
            const float4 rem_hi = make_float4(
                dequant_bias_f((w0 >> 24) & 0x3fu, 31, scale),
                dequant_bias_f(((w0 >> 30) & 0x3u) | ((w1 & 0xfu) << 2), 31, scale),
                dequant_bias_f((w1 >> 4) & 0x3fu, 31, scale),
                dequant_bias_f((w1 >> 10) & 0x3fu, 31, scale));
            sum0_lo = add_f4(sum0_lo, rem_lo);
            sum0_hi = add_f4(sum0_hi, rem_hi);
          }
          if (p1 < stripe_packs) {
            const float4 rem_lo = make_float4(
                dequant_bias_f((w1 >> 16) & 0x3fu, 31, scale),
                dequant_bias_f((w1 >> 22) & 0x3fu, 31, scale),
                dequant_bias_f(((w1 >> 28) & 0xfu) | ((w2 & 0x3u) << 4), 31, scale),
                dequant_bias_f((w2 >> 2) & 0x3fu, 31, scale));
            const float4 rem_hi = make_float4(
                dequant_bias_f((w2 >> 8) & 0x3fu, 31, scale),
                dequant_bias_f((w2 >> 14) & 0x3fu, 31, scale),
                dequant_bias_f((w2 >> 20) & 0x3fu, 31, scale),
                dequant_bias_f((w2 >> 26) & 0x3fu, 31, scale));
            sum1_lo = add_f4(sum1_lo, rem_lo);
            sum1_hi = add_f4(sum1_hi, rem_hi);
          }
        }
      }
      if (p0 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum0_lo);
        const uint2 h1 = f4_to_h4(sum0_hi);
        own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
      if (p1 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum1_lo);
        const uint2 h1 = f4_to_h4(sum1_hi);
        own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_int5_kernel(int total_packs, int stripe_packs,
                                     int n_sbs, int scatter_off, int stripe_off,
                                     int q_off, LargeIslandBases peers,
                                     LargePeerBuffer *own, int lane) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;
  const int base_pack = lane * stripe_packs;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;

    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp0]);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp1]);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }

    if (p0 < stripe_packs) {
      const uint2 h0 = f4_to_h4(sum0_lo);
      const uint2 h1 = f4_to_h4(sum0_hi);
      own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
    if (p1 < stripe_packs) {
      const uint2 h0 = f4_to_h4(sum1_lo);
      const uint2 h1 = f4_to_h4(sum1_hi);
      own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }

    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h = __float2half(max_abs * (1.0f / 15.0f));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    const uint32_t q0 = quant_bias_u(sum0_lo.x, inv_scale, 15);
    const uint32_t q1 = quant_bias_u(sum0_lo.y, inv_scale, 15);
    const uint32_t q2 = quant_bias_u(sum0_lo.z, inv_scale, 15);
    const uint32_t q3 = quant_bias_u(sum0_lo.w, inv_scale, 15);
    const uint32_t q4 = quant_bias_u(sum0_hi.x, inv_scale, 15);
    const uint32_t q5 = quant_bias_u(sum0_hi.y, inv_scale, 15);
    const uint32_t q6 = quant_bias_u(sum0_hi.z, inv_scale, 15);
    const uint32_t q7 = quant_bias_u(sum0_hi.w, inv_scale, 15);
    const uint32_t q8 = quant_bias_u(sum1_lo.x, inv_scale, 15);
    const uint32_t q9 = quant_bias_u(sum1_lo.y, inv_scale, 15);
    const uint32_t q10 = quant_bias_u(sum1_lo.z, inv_scale, 15);
    const uint32_t q11 = quant_bias_u(sum1_lo.w, inv_scale, 15);
    const uint32_t q12 = quant_bias_u(sum1_hi.x, inv_scale, 15);
    const uint32_t q13 = quant_bias_u(sum1_hi.y, inv_scale, 15);
    const uint32_t q14 = quant_bias_u(sum1_hi.z, inv_scale, 15);
    const uint32_t q15 = quant_bias_u(sum1_hi.w, inv_scale, 15);

    const uint32_t w0 = q0 | (q1 << 5) | (q2 << 10) | (q3 << 15) | (q4 << 20) |
                        (q5 << 25) | ((q6 & 0x3u) << 30);
    const uint32_t w1 = (q6 >> 2) | (q7 << 3) | (q8 << 8) | (q9 << 13) |
                        (q10 << 18) | (q11 << 23) | ((q12 & 0xfu) << 28);
    const uint32_t w2 =
        (q12 >> 4) | (q13 << 1) | (q14 << 6) | (q15 << 11);

    const int q_base = q_off + sb * INT5_SB_OUT_PACKS;
    uint32_t *q_u32 = reinterpret_cast<uint32_t *>(&own->stripe_q_local[q_base]);
    q_u32[g] = w0;
    q_u32[8 + g] = w1;
    const uint32_t w2_hi = __shfl_xor_sync(sb_mask, w2, 1);
    if ((g & 1) == 0) {
      q_u32[16 + (g >> 1)] = (w2 & 0xffffu) | (w2_hi << 16);
    }

    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      own->stripe_q_local[q_base + 5] =
          make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                     packed_scales[3]);
    }
  }
}

template <bool SCATTER = false>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_add_int5_kernel(int stripe_packs, int n_sbs,
                                      int stripe_off, LargePeerBuffer *own,
                                      int island, int num_islands,
                                      int remote_stride_packs,
                                      uint4 *__restrict__ dst = nullptr,
                                      int band_row_packs = 0,
                                      int dst_row_packs = 0,
                                      int dst_col_off = 0) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    if (num_islands == 2) {
      const int q_base = stripe_off + sb * INT5_SB_OUT_PACKS;
      const uint4 scales_u4 = own->stripe_remote[q_base + 5];
      const unsigned short *scales_h16 =
          reinterpret_cast<const unsigned short *>(&scales_u4);
      const float scale = __half2float(__ushort_as_half(scales_h16[g]));

      const uint32_t *q_u32 =
          reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
      const uint32_t w0 = q_u32[g];
      const uint32_t w1 = q_u32[8 + g];
      const uint32_t w2_pair = q_u32[16 + (g >> 1)];
      const uint32_t w2 = (g & 1) ? (w2_pair >> 16) : (w2_pair & 0xffffu);

      if (p0 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p0])
                                  : own->stripe_local[stripe_off + p0];
        const float4 rem_lo = make_float4(
            dequant_bias_f(w0 & 0x1fu, 15, scale),
            dequant_bias_f((w0 >> 5) & 0x1fu, 15, scale),
            dequant_bias_f((w0 >> 10) & 0x1fu, 15, scale),
            dequant_bias_f((w0 >> 15) & 0x1fu, 15, scale));
        const float4 rem_hi = make_float4(
            dequant_bias_f((w0 >> 20) & 0x1fu, 15, scale),
            dequant_bias_f((w0 >> 25) & 0x1fu, 15, scale),
            dequant_bias_f(((w0 >> 30) & 0x3u) | ((w1 & 0x7u) << 2), 15, scale),
            dequant_bias_f((w1 >> 3) & 0x1fu, 15, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p0, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p0] = out_pack;
        }
      }
      if (p1 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p1])
                                  : own->stripe_local[stripe_off + p1];
        const float4 rem_lo = make_float4(
            dequant_bias_f((w1 >> 8) & 0x1fu, 15, scale),
            dequant_bias_f((w1 >> 13) & 0x1fu, 15, scale),
            dequant_bias_f((w1 >> 18) & 0x1fu, 15, scale),
            dequant_bias_f((w1 >> 23) & 0x1fu, 15, scale));
        const float4 rem_hi = make_float4(
            dequant_bias_f(((w1 >> 28) & 0xfu) | ((w2 & 0x1u) << 4), 15, scale),
            dequant_bias_f((w2 >> 1) & 0x1fu, 15, scale),
            dequant_bias_f((w2 >> 6) & 0x1fu, 15, scale),
            dequant_bias_f((w2 >> 11) & 0x1fu, 15, scale));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p1, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p1] = out_pack;
        }
      }
    } else {
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int rem_slot = 0;
      for (int isl = 0; isl < num_islands; ++isl) {
        if (isl == island) {
          if (p0 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p0];
            sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
          if (p1 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p1];
            sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
        } else {
          const int q_base =
              stripe_off + (rem_slot++) * remote_stride_packs + sb * INT5_SB_OUT_PACKS;
          const uint4 scales_u4 = own->stripe_remote[q_base + 5];
          const unsigned short *scales_h16 =
              reinterpret_cast<const unsigned short *>(&scales_u4);
          const float scale = __half2float(__ushort_as_half(scales_h16[g]));
          const uint32_t *q_u32 =
              reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
          const uint32_t w0 = q_u32[g];
          const uint32_t w1 = q_u32[8 + g];
          const uint32_t w2_pair = q_u32[16 + (g >> 1)];
          const uint32_t w2 = (g & 1) ? (w2_pair >> 16) : (w2_pair & 0xffffu);
          if (p0 < stripe_packs) {
            const float4 rem_lo = make_float4(
                dequant_bias_f(w0 & 0x1fu, 15, scale),
                dequant_bias_f((w0 >> 5) & 0x1fu, 15, scale),
                dequant_bias_f((w0 >> 10) & 0x1fu, 15, scale),
                dequant_bias_f((w0 >> 15) & 0x1fu, 15, scale));
            const float4 rem_hi = make_float4(
                dequant_bias_f((w0 >> 20) & 0x1fu, 15, scale),
                dequant_bias_f((w0 >> 25) & 0x1fu, 15, scale),
                dequant_bias_f(((w0 >> 30) & 0x3u) | ((w1 & 0x7u) << 2), 15, scale),
                dequant_bias_f((w1 >> 3) & 0x1fu, 15, scale));
            sum0_lo = add_f4(sum0_lo, rem_lo);
            sum0_hi = add_f4(sum0_hi, rem_hi);
          }
          if (p1 < stripe_packs) {
            const float4 rem_lo = make_float4(
                dequant_bias_f((w1 >> 8) & 0x1fu, 15, scale),
                dequant_bias_f((w1 >> 13) & 0x1fu, 15, scale),
                dequant_bias_f((w1 >> 18) & 0x1fu, 15, scale),
                dequant_bias_f((w1 >> 23) & 0x1fu, 15, scale));
            const float4 rem_hi = make_float4(
                dequant_bias_f(((w1 >> 28) & 0xfu) | ((w2 & 0x1u) << 4), 15, scale),
                dequant_bias_f((w2 >> 1) & 0x1fu, 15, scale),
                dequant_bias_f((w2 >> 6) & 0x1fu, 15, scale),
                dequant_bias_f((w2 >> 11) & 0x1fu, 15, scale));
            sum1_lo = add_f4(sum1_lo, rem_lo);
            sum1_hi = add_f4(sum1_hi, rem_hi);
          }
        }
      }
      if (p0 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum0_lo);
        const uint2 h1 = f4_to_h4(sum0_hi);
        own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
      if (p1 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum1_lo);
        const uint2 h1 = f4_to_h4(sum1_hi);
        own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_rs_int4_kernel(int total_packs, int stripe_packs,
                                     int n_sbs, int scatter_off, int stripe_off,
                                     int q_off, LargeIslandBases peers,
                                     LargePeerBuffer *own, int lane) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;
  const int base_pack = lane * stripe_packs;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;
    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp0]);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int src_p = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[src_p]->scatter_data[scatter_off + gp1]);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }

    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h =
        __float2half(max_abs * (1.0f / static_cast<float>(INT4_MAX_Q)));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    const uint32_t q0 = quant_bias_u(sum0_lo.x, inv_scale, INT4_MAX_Q);
    const uint32_t q1 = quant_bias_u(sum0_lo.y, inv_scale, INT4_MAX_Q);
    const uint32_t q2 = quant_bias_u(sum0_lo.z, inv_scale, INT4_MAX_Q);
    const uint32_t q3 = quant_bias_u(sum0_lo.w, inv_scale, INT4_MAX_Q);
    const uint32_t q4 = quant_bias_u(sum0_hi.x, inv_scale, INT4_MAX_Q);
    const uint32_t q5 = quant_bias_u(sum0_hi.y, inv_scale, INT4_MAX_Q);
    const uint32_t q6 = quant_bias_u(sum0_hi.z, inv_scale, INT4_MAX_Q);
    const uint32_t q7 = quant_bias_u(sum0_hi.w, inv_scale, INT4_MAX_Q);
    const uint32_t q8 = quant_bias_u(sum1_lo.x, inv_scale, INT4_MAX_Q);
    const uint32_t q9 = quant_bias_u(sum1_lo.y, inv_scale, INT4_MAX_Q);
    const uint32_t q10 = quant_bias_u(sum1_lo.z, inv_scale, INT4_MAX_Q);
    const uint32_t q11 = quant_bias_u(sum1_lo.w, inv_scale, INT4_MAX_Q);
    const uint32_t q12 = quant_bias_u(sum1_hi.x, inv_scale, INT4_MAX_Q);
    const uint32_t q13 = quant_bias_u(sum1_hi.y, inv_scale, INT4_MAX_Q);
    const uint32_t q14 = quant_bias_u(sum1_hi.z, inv_scale, INT4_MAX_Q);
    const uint32_t q15 = quant_bias_u(sum1_hi.w, inv_scale, INT4_MAX_Q);

    // Store dequantized local stripe so both islands sum identical operands.
    if (p0 < stripe_packs) {
      const uint2 h0 = f4_to_h4(make_float4(
          dequant_bias_f(q0, INT4_MAX_Q, scale_f),
          dequant_bias_f(q1, INT4_MAX_Q, scale_f),
          dequant_bias_f(q2, INT4_MAX_Q, scale_f),
          dequant_bias_f(q3, INT4_MAX_Q, scale_f)));
      const uint2 h1 = f4_to_h4(make_float4(
          dequant_bias_f(q4, INT4_MAX_Q, scale_f),
          dequant_bias_f(q5, INT4_MAX_Q, scale_f),
          dequant_bias_f(q6, INT4_MAX_Q, scale_f),
          dequant_bias_f(q7, INT4_MAX_Q, scale_f)));
      own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
    if (p1 < stripe_packs) {
      const uint2 h0 = f4_to_h4(make_float4(
          dequant_bias_f(q8, INT4_MAX_Q, scale_f),
          dequant_bias_f(q9, INT4_MAX_Q, scale_f),
          dequant_bias_f(q10, INT4_MAX_Q, scale_f),
          dequant_bias_f(q11, INT4_MAX_Q, scale_f)));
      const uint2 h1 = f4_to_h4(make_float4(
          dequant_bias_f(q12, INT4_MAX_Q, scale_f),
          dequant_bias_f(q13, INT4_MAX_Q, scale_f),
          dequant_bias_f(q14, INT4_MAX_Q, scale_f),
          dequant_bias_f(q15, INT4_MAX_Q, scale_f)));
      own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }

    const uint32_t w0 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) | (q4 << 16) |
                        (q5 << 20) | (q6 << 24) | (q7 << 28);
    const uint32_t w1 = q8 | (q9 << 4) | (q10 << 8) | (q11 << 12) |
                        (q12 << 16) | (q13 << 20) | (q14 << 24) | (q15 << 28);

    const int q_base = q_off + sb * INT4_SB_OUT_PACKS;
    uint32_t *q_u32 = reinterpret_cast<uint32_t *>(&own->stripe_q_local[q_base]);
    q_u32[g] = w0;
    q_u32[8 + g] = w1;

    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      own->stripe_q_local[q_base + 4] =
          make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                     packed_scales[3]);
    }
  }
}

template <bool SCATTER = false>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_large_add_int4_kernel(int stripe_packs, int n_sbs,
                                      int stripe_off, LargePeerBuffer *own,
                                      int island, int num_islands,
                                      int remote_stride_packs,
                                      uint4 *__restrict__ dst = nullptr,
                                      int band_row_packs = 0,
                                      int dst_row_packs = 0,
                                      int dst_col_off = 0) {
  const int t = static_cast<int>(threadIdx.x);
  const int g = t & (INT8_SB_GROUPS - 1);
  const int sbs_per_cta = LARGE_THREADS / INT8_SB_GROUPS;
  const int sb_stride = static_cast<int>(gridDim.x) * sbs_per_cta;

  for (int sb = static_cast<int>(blockIdx.x) * sbs_per_cta + (t >> 3);
       sb < n_sbs; sb += sb_stride) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    if (num_islands == 2) {
      const int q_base = stripe_off + sb * INT4_SB_OUT_PACKS;
      const uint4 scales_u4 = own->stripe_remote[q_base + 4];
      const unsigned short *scales_h16 =
          reinterpret_cast<const unsigned short *>(&scales_u4);
      const float scale = __half2float(__ushort_as_half(scales_h16[g]));

      const uint32_t *q_u32 =
          reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
      const uint32_t w0 = q_u32[g];
      const uint32_t w1 = q_u32[8 + g];

      if (p0 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p0])
                                  : own->stripe_local[stripe_off + p0];
        const float4 rem_lo = round_f4_f16(make_float4(
            dequant_bias_f(w0 & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 4) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 8) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 12) & 0xfu, INT4_MAX_Q, scale)));
        const float4 rem_hi = round_f4_f16(make_float4(
            dequant_bias_f((w0 >> 16) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 20) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 24) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w0 >> 28) & 0xfu, INT4_MAX_Q, scale)));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p0, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p0] = out_pack;
        }
      }
      if (p1 < stripe_packs) {
        const uint4 loc = SCATTER ? __ldg(&own->stripe_local[stripe_off + p1])
                                  : own->stripe_local[stripe_off + p1];
        const float4 rem_lo = round_f4_f16(make_float4(
            dequant_bias_f(w1 & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 4) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 8) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 12) & 0xfu, INT4_MAX_Q, scale)));
        const float4 rem_hi = round_f4_f16(make_float4(
            dequant_bias_f((w1 >> 16) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 20) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 24) & 0xfu, INT4_MAX_Q, scale),
            dequant_bias_f((w1 >> 28) & 0xfu, INT4_MAX_Q, scale)));
        const float4 loc_lo = h4_to_f4(make_uint2(loc.x, loc.y));
        const float4 loc_hi = h4_to_f4(make_uint2(loc.z, loc.w));
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        const uint4 out_pack = make_uint4(h0.x, h0.y, h1.x, h1.y);
        if constexpr (SCATTER) {
          dst[scatter_local_rs_idx(p1, band_row_packs, dst_row_packs,
                                   dst_col_off)] = out_pack;
        } else {
          own->stripe_local[stripe_off + p1] = out_pack;
        }
      }
    } else {
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int rem_slot = 0;
      for (int isl = 0; isl < num_islands; ++isl) {
        if (isl == island) {
          if (p0 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p0];
            sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
          if (p1 < stripe_packs) {
            const uint4 loc = own->stripe_local[stripe_off + p1];
            sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(loc.x, loc.y)));
            sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(loc.z, loc.w)));
          }
        } else {
          const int q_base = stripe_off + (rem_slot++) * remote_stride_packs +
                             sb * INT4_SB_OUT_PACKS;
          const uint4 scales_u4 = own->stripe_remote[q_base + 4];
          const unsigned short *scales_h16 =
              reinterpret_cast<const unsigned short *>(&scales_u4);
          const float scale = __half2float(__ushort_as_half(scales_h16[g]));
          const uint32_t *q_u32 =
              reinterpret_cast<const uint32_t *>(&own->stripe_remote[q_base]);
          const uint32_t w0 = q_u32[g];
          const uint32_t w1 = q_u32[8 + g];
          if (p0 < stripe_packs) {
            const float4 rem_lo = round_f4_f16(make_float4(
                dequant_bias_f(w0 & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 4) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 8) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 12) & 0xfu, INT4_MAX_Q, scale)));
            const float4 rem_hi = round_f4_f16(make_float4(
                dequant_bias_f((w0 >> 16) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 20) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 24) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w0 >> 28) & 0xfu, INT4_MAX_Q, scale)));
            sum0_lo = add_f4(sum0_lo, rem_lo);
            sum0_hi = add_f4(sum0_hi, rem_hi);
          }
          if (p1 < stripe_packs) {
            const float4 rem_lo = round_f4_f16(make_float4(
                dequant_bias_f(w1 & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 4) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 8) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 12) & 0xfu, INT4_MAX_Q, scale)));
            const float4 rem_hi = round_f4_f16(make_float4(
                dequant_bias_f((w1 >> 16) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 20) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 24) & 0xfu, INT4_MAX_Q, scale),
                dequant_bias_f((w1 >> 28) & 0xfu, INT4_MAX_Q, scale)));
            sum1_lo = add_f4(sum1_lo, rem_lo);
            sum1_hi = add_f4(sum1_hi, rem_hi);
          }
        }
      }
      if (p0 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum0_lo);
        const uint2 h1 = f4_to_h4(sum0_hi);
        own->stripe_local[stripe_off + p0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
      if (p1 < stripe_packs) {
        const uint2 h0 = f4_to_h4(sum1_lo);
        const uint2 h1 = f4_to_h4(sum1_hi);
        own->stripe_local[stripe_off + p1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_2band_repack_rs_kernel(void *__restrict__ out_rows,
                                       int half_rows, int row_packs,
                                       int out_row_start, int out_row_len,
                                       int b0_stripe_packs, int b1_stripe_packs,
                                       int lane, LargeIslandBases peers) {
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int global_row = out_row_start + local_row;
    if (global_row < half_rows) {
      const int gp = global_row * row_packs + col_pack;
      const int sl = gp / b0_stripe_packs;
      const int si = gp % b0_stripe_packs;
      dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
    } else {
      const int gp = (global_row - half_rows) * row_packs + col_pack;
      const int sl = gp / b1_stripe_packs;
      const int si = LARGE_HALF_STRIPE_PACKS + (gp % b1_stripe_packs);
      dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_4band_col_repack_rs_kernel(void *__restrict__ out_rows,
                                           int band_row_packs, int out_row_start,
                                           int out_row_len,
                                           int band_stripe_packs, int lane,
                                           LargeIslandBases peers) {
  const int full_row_packs = 4 * band_row_packs;
  const int total_out_packs = out_row_len * full_row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / full_row_packs;
    const int full_col_pack = idx % full_row_packs;
    const int b = full_col_pack / band_row_packs;
    const int band_col_pack = full_col_pack % band_row_packs;
    const int global_row = out_row_start + local_row;
    const int gp = global_row * band_row_packs + band_col_pack;
    const int sl = gp / band_stripe_packs;
    const int si = b * LARGE_QUARTER_STRIPE_PACKS + (gp % band_stripe_packs);
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_4band_row_repack_rs_kernel(void *__restrict__ out_rows,
                                           int row_packs, int out_row_start,
                                           int out_row_len, int r1, int r2,
                                           int r3, int s0, int s1, int s2,
                                           int s3, int lane,
                                           LargeIslandBases peers) {
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int global_row = out_row_start + local_row;
    int b;
    int band_row;
    int sp;
    if (global_row < r1) {
      b = 0;
      band_row = global_row;
      sp = s0;
    } else if (global_row < r2) {
      b = 1;
      band_row = global_row - r1;
      sp = s1;
    } else if (global_row < r3) {
      b = 2;
      band_row = global_row - r2;
      sp = s2;
    } else {
      b = 3;
      band_row = global_row - r3;
      sp = s3;
    }
    const int gp = band_row * row_packs + col_pack;
    const int sl = gp / sp;
    const int si = b * LARGE_QUARTER_STRIPE_PACKS + (gp % sp);
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_4band_col_flex_local_rs_kernel(
        void *__restrict__ out_rows, int c0, int c1, int c2, int c3, int off0,
        int off1, int off2, int off3, int out_row_len,
        const LargePeerBuffer *__restrict__ own) {
  const int p1 = c0;
  const int p2 = p1 + c1;
  const int p3 = p2 + c2;
  const int full_row_packs = p3 + c3;
  const int total_out_packs = out_row_len * full_row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const uint4 *src_base = own->stripe_local;
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < total_out_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    const int local_row = idx / full_row_packs;
    const int col = idx % full_row_packs;
    int src_idx;
    if (col < p1) {
      src_idx = off0 + local_row * c0 + col;
    } else if (col < p2) {
      src_idx = off1 + local_row * c1 + (col - p1);
    } else if (col < p3) {
      src_idx = off2 + local_row * c2 + (col - p2);
    } else {
      src_idx = off3 + local_row * c3 + (col - p3);
    }
    dst[idx] = __ldg(src_base + src_idx);
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_4band_col_flex_repack_rs_kernel(
        void *__restrict__ out_rows, int c0, int c1, int c2, int c3, int s0,
        int s1, int s2, int s3, int off0, int off1, int off2, int off3,
        int out_row_start, int out_row_len, int lane, LargeIslandBases peers) {
  const int p1 = c0;
  const int p2 = p1 + c1;
  const int p3 = p2 + c2;
  const int full_row_packs = p3 + c3;
  const int total_out_packs = out_row_len * full_row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / full_row_packs;
    const int col = idx % full_row_packs;
    const int global_row = out_row_start + local_row;
    int gp;
    int sp;
    int off;
    if (col < p1) {
      gp = global_row * c0 + col;
      sp = s0;
      off = off0;
    } else if (col < p2) {
      gp = global_row * c1 + (col - p1);
      sp = s1;
      off = off1;
    } else if (col < p3) {
      gp = global_row * c2 + (col - p2);
      sp = s2;
      off = off2;
    } else {
      gp = global_row * c3 + (col - p3);
      sp = s3;
      off = off3;
    }
    const int sl = gp / sp;
    const int si = off + (gp % sp);
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_4band_row_flex_repack_rs_kernel(
        void *__restrict__ out_rows, int row_packs, int out_row_start,
        int out_row_len, int r1, int r2, int r3, int s0, int s1, int s2,
        int s3, int off0, int off1, int off2, int off3, int lane,
        LargeIslandBases peers) {
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int global_row = out_row_start + local_row;
    int band_row;
    int sp;
    int off;
    if (global_row < r1) {
      band_row = global_row;
      sp = s0;
      off = off0;
    } else if (global_row < r2) {
      band_row = global_row - r1;
      sp = s1;
      off = off1;
    } else if (global_row < r3) {
      band_row = global_row - r2;
      sp = s2;
      off = off2;
    } else {
      band_row = global_row - r3;
      sp = s3;
      off = off3;
    }
    const int gp = band_row * row_packs + col_pack;
    const int sl = gp / sp;
    const int si = off + (gp % sp);
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_2half_2col_repack_rs_kernel(void *__restrict__ out_rows,
                                            int half_rows, int row_packs,
                                            int out_row_start, int out_row_len,
                                            int h0_stripe_packs,
                                            int h1_col_stripe_packs, int lane,
                                            LargeIslandBases peers) {
  const int half_col_packs = row_packs / 2;
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int global_row = out_row_start + local_row;
    if (global_row < half_rows) {
      const int gp = global_row * row_packs + col_pack;
      const int sl = gp / h0_stripe_packs;
      const int si = gp % h0_stripe_packs;
      dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
    } else {
      const int h1_row = global_row - half_rows;
      const int col_half = (col_pack >= half_col_packs) ? 1 : 0;
      const int local_col_pack = col_pack - col_half * half_col_packs;
      const int gp = h1_row * half_col_packs + local_col_pack;
      const int sl = gp / h1_col_stripe_packs;
      const int si = (2 + col_half) * LARGE_QUARTER_STRIPE_PACKS +
                     (gp % h1_col_stripe_packs);
      dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_2half_2col_flex_repack_rs_kernel(
        void *__restrict__ out_rows, int half_rows, int row_packs,
        int out_row_start, int out_row_len, int s_h0, int s_h1, int off0,
        int off1, int off2, int off3, int lane, LargeIslandBases peers) {
  const int half_col_packs = row_packs / 2;
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int global_row = out_row_start + local_row;
    const int col_half = (col_pack >= half_col_packs) ? 1 : 0;
    const int local_col_pack = col_pack - col_half * half_col_packs;
    int gp;
    int sp;
    int off;
    if (global_row < half_rows) {
      gp = global_row * half_col_packs + local_col_pack;
      sp = s_h0;
      off = col_half == 0 ? off0 : off1;
    } else {
      gp = (global_row - half_rows) * half_col_packs + local_col_pack;
      sp = s_h1;
      off = col_half == 0 ? off2 : off3;
    }
    const int sl = gp / sp;
    const int si = off + (gp % sp);
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_island_single_repack_rs_kernel(void *__restrict__ out_rows,
                                        int row_packs, int out_row_start,
                                        int out_row_len, int stripe_packs,
                                        int lane, LargeIslandBases peers) {
  const int total_out_packs = out_row_len * row_packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out_rows);
  const int n_blocks = static_cast<int>(gridDim.x);
  const int rot_step = max(1, n_blocks / K);
  const int rot_bid =
      (static_cast<int>(blockIdx.x) + lane * rot_step) % n_blocks;
  for (int idx = rot_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       idx < total_out_packs; idx += n_blocks * LARGE_THREADS) {
    const int local_row = idx / row_packs;
    const int col_pack = idx % row_packs;
    const int gp = (out_row_start + local_row) * row_packs + col_pack;
    const int sl = gp / stripe_packs;
    const int si = gp % stripe_packs;
    dst[idx] = ld_vol_u4(&peers.base[sl]->stripe_local[si]);
  }
}

constexpr int P2P_HC_MAX_HIDDEN = 4096;
constexpr int P2P_HC_HALVES_PER_PACK = 8;
constexpr int P2P_HC_MAX_WARPS = (P2P_HC_MAX_HIDDEN / P2P_HC_HALVES_PER_PACK) / 32;
constexpr int P2P_HC_MAX_STREAMS = 4;

__device__ __forceinline__ float p2p_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <int K>
__global__ void __launch_bounds__(P2P_HC_MAX_HIDDEN / P2P_HC_HALVES_PER_PACK, 2)
    v100_p2p_rs_hc_combine_norm_kernel(const __half *__restrict__ res,
                                       const __half *__restrict__ inject,
                                       __half *__restrict__ res_out,
                                       const float *__restrict__ next_weight,
                                       __half *__restrict__ xn_out,
                                       int row_start, int hc, int hidden,
                                       float eps, LargeIslandBases peers,
                                       int lane) {
  __shared__ float partial_ss[P2P_HC_MAX_STREAMS][P2P_HC_MAX_WARPS];
  const int t_local = static_cast<int>(blockIdx.x);
  const int t_global = row_start + t_local;
  const int tid = static_cast<int>(threadIdx.x);
  const int row_packs = hidden / P2P_HC_HALVES_PER_PACK;
  const int col = tid * P2P_HC_HALVES_PER_PACK;
  const int pack_idx = t_global * row_packs + tid;

  uint4 rv_all[P2P_HC_MAX_STREAMS];
  float w_all[P2P_HC_MAX_STREAMS];
#pragma unroll
  for (int s = 0; s < P2P_HC_MAX_STREAMS; ++s) {
    if (s < hc) {
      const size_t srow = static_cast<size_t>(t_local) * hc + s;
      rv_all[s] = __ldg(reinterpret_cast<const uint4 *>(res + srow * hidden + col));
      const float x_inj =
          __half2float(__ldg(inject + srow)) / static_cast<float>(hc);
      w_all[s] = 2.0f / (1.0f + __expf(-x_inj));
    }
  }

  float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int p = 0; p < K; ++p) {
    const int src_p = (lane + p) % K;
    const uint4 raw = ld_vol_u4(&peers.base[src_p]->scatter_data[pack_idx]);
    sum_lo = add_f4(sum_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
    sum_hi = add_f4(sum_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
  }
  const float b[8] = {
      __half2float(__float2half_rn(sum_lo.x)),
      __half2float(__float2half_rn(sum_lo.y)),
      __half2float(__float2half_rn(sum_lo.z)),
      __half2float(__float2half_rn(sum_lo.w)),
      __half2float(__float2half_rn(sum_hi.x)),
      __half2float(__float2half_rn(sum_hi.y)),
      __half2float(__float2half_rn(sum_hi.z)),
      __half2float(__float2half_rn(sum_hi.w)),
  };

  uint4 ov_all[P2P_HC_MAX_STREAMS];
#pragma unroll
  for (int s = 0; s < P2P_HC_MAX_STREAMS; ++s) {
    if (s < hc) {
      const size_t srow = static_cast<size_t>(t_local) * hc + s;
      const uint4 rv = rv_all[s];
      const float w = w_all[s];
      const __half2 *rh = reinterpret_cast<const __half2 *>(&rv);
      uint4 ov;
      __half2 *oh = reinterpret_cast<__half2 *>(&ov);
      float sq = 0.0f;
#pragma unroll
      for (int j = 0; j < P2P_HC_HALVES_PER_PACK / 2; ++j) {
        const float2 r = __half22float2(rh[j]);
        oh[j] = __floats2half2_rn(fmaf(b[2 * j], w, r.x),
                                  fmaf(b[2 * j + 1], w, r.y));
        const float2 fv = __half22float2(oh[j]);
        sq = fmaf(fv.x, fv.x, sq);
        sq = fmaf(fv.y, fv.y, sq);
      }
      *reinterpret_cast<uint4 *>(res_out + srow * hidden + col) = ov;
      ov_all[s] = ov;
      const float wsum = p2p_warp_sum(sq);
      if ((tid & 31) == 0) {
        partial_ss[s][tid >> 5] = wsum;
      }
    }
  }
  if (next_weight == nullptr || xn_out == nullptr) {
    return;
  }
  __syncthreads();
  const int n_warps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
  for (int s = 0; s < P2P_HC_MAX_STREAMS; ++s) {
    if (s < hc) {
      float total = 0.0f;
      for (int k = 0; k < n_warps; ++k) {
        total += partial_ss[s][k];
      }
      const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
      const float4 *wp = reinterpret_cast<const float4 *>(
          next_weight + static_cast<size_t>(s) * hidden + col);
      const float4 nw0 = __ldg(wp);
      const float4 nw1 = __ldg(wp + 1);
      const float wn[8] = {nw0.x, nw0.y, nw0.z, nw0.w,
                           nw1.x, nw1.y, nw1.z, nw1.w};
      const __half2 *oh = reinterpret_cast<const __half2 *>(&ov_all[s]);
      uint4 xv;
      __half2 *xh = reinterpret_cast<__half2 *>(&xv);
#pragma unroll
      for (int j = 0; j < P2P_HC_HALVES_PER_PACK / 2; ++j) {
        const float2 fv = __half22float2(oh[j]);
        xh[j] = __floats2half2_rn(fv.x * inv * wn[2 * j],
                                  fv.y * inv * wn[2 * j + 1]);
      }
      const size_t srow = static_cast<size_t>(t_local) * hc + s;
      *reinterpret_cast<uint4 *>(xn_out + srow * hidden + col) = xv;
    }
  }
}

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_p2p_rs_pull_sum_kernel(int total_packs, int stripe_packs,
                                LargeIslandBases peers,
                                uint4 *__restrict__ out_stripe, int lane) {
  const int base_pack = lane * stripe_packs;
  for (int idx = static_cast<int>(blockIdx.x) * LARGE_THREADS +
                 static_cast<int>(threadIdx.x);
       idx < stripe_packs;
       idx += static_cast<int>(gridDim.x) * LARGE_THREADS) {
    const int global_pack = base_pack + idx;
    if (global_pack >= total_packs) {
      out_stripe[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < K; ++p) {
      const int src_p = (lane + p) % K;
      const uint4 raw = ld_vol_u4(&peers.base[src_p]->scatter_data[global_pack]);
      sum_lo = add_f4(sum_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
      sum_hi = add_f4(sum_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
    }
    const uint2 h0 = f4_to_h4(sum_lo);
    const uint2 h1 = f4_to_h4(sum_hi);
    out_stripe[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
  }
}

constexpr int P2P_AG_LOCAL_BLOCKS = 32;

template <int K>
__global__ void __launch_bounds__(LARGE_THREADS)
    v100_p2p_ag_rotated_kernel(int stripe_packs, int stripe_off,
                               LargeIslandBases peers,
                               uint4 *__restrict__ full_out, int lane) {
  int sl = 0;
  int peer_blocks = 0;
  int peer_bid = 0;
  const int bid = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  if constexpr (K == 4) {
    if (gdim >= 320 && (gdim - P2P_AG_LOCAL_BLOCKS) % 3 == 0) {
      if (bid < P2P_AG_LOCAL_BLOCKS) {
        sl = lane;
        peer_blocks = P2P_AG_LOCAL_BLOCKS;
        peer_bid = bid;
      } else {
        const int rbid = bid - P2P_AG_LOCAL_BLOCKS;
        sl = (lane + 1 + (rbid % 3)) & 3;
        peer_blocks = (gdim - P2P_AG_LOCAL_BLOCKS) / 3;
        peer_bid = rbid / 3;
      }
    } else {
      sl = (lane + bid) % K;
      peer_blocks = gdim / K;
      peer_bid = bid / K;
    }
  } else {
    sl = (lane + bid) % K;
    peer_blocks = gdim / K;
    peer_bid = bid / K;
  }
  const uint4 *src = select_large_peer<K>(peers, sl)->stripe_local + stripe_off;
  uint4 *dst = full_out + static_cast<size_t>(sl) * stripe_packs;
  for (int i = peer_bid * LARGE_THREADS + static_cast<int>(threadIdx.x);
       i < stripe_packs; i += peer_blocks * LARGE_THREADS) {
    dst[i] = ld_vol_u4(src + i);
  }
}

template <int K>
cudaError_t launch_stage1_for_clique(const uint4 *in, int total_packs, int ctas,
                                     int32_t element, const IslandBases &peers,
                                     IslandPeerBuffer *own, int lane,
                                     cudaStream_t stream) {
  if (element == ELEMENT_F16) {
    v100_island_stage1_rs_kernel<K, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(in, total_packs, peers, own, lane);
  } else if (element == ELEMENT_F32) {
    v100_island_stage1_rs_kernel<K, ELEMENT_F32>
        <<<ctas, THREADS, 0, stream>>>(in, total_packs, peers, own, lane);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_stage3_for_clique(void *out, int total_packs, int ctas,
                                     int32_t element, int32_t out_element,
                                     const IslandBases &peers,
                                     IslandPeerBuffer *own, int island,
                                     int num_islands, int remote_stride_vecs,
                                     cudaStream_t stream) {
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_stage3_ag_kernel<K, ELEMENT_F16, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(out, total_packs, peers, own, island,
                                       num_islands, remote_stride_vecs);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_stage3_ag_kernel<K, ELEMENT_F32, ELEMENT_F32>
        <<<ctas, THREADS, 0, stream>>>(out, total_packs, peers, own, island,
                                       num_islands, remote_stride_vecs);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_stage3_ag_kernel<K, ELEMENT_F32, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(out, total_packs, peers, own, island,
                                       num_islands, remote_stride_vecs);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage1_for_clique(const void *in, int64_t bytes,
                                           int32_t element,
                                           const LargeIslandBases &peers,
                                           LargePeerBuffer *own, int lane,
                                           cudaStream_t stream) {
  const cudaError_t cp =
      cudaMemcpyAsync(own->scatter_data, in, static_cast<size_t>(bytes),
                      cudaMemcpyDeviceToDevice, stream);
  if (cp != cudaSuccess) {
    return cp;
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 0);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = ((total_packs + K - 1) / K);
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (element == ELEMENT_F16) {
    v100_island_large_rs_kernel<K, ELEMENT_F16>
        <<<blocks, LARGE_THREADS, 0, stream>>>(total_packs, stripe_packs, 0, 0,
                                               peers, own, lane);
  } else if (element == ELEMENT_F32) {
    v100_island_large_rs_kernel<K, ELEMENT_F32>
        <<<blocks, LARGE_THREADS, 0, stream>>>(total_packs, stripe_packs, 0, 0,
                                               peers, own, lane);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage3_for_clique(void *out, int64_t bytes,
                                           int32_t element, int32_t out_element,
                                           const LargeIslandBases &peers,
                                           LargePeerBuffer *own, int island,
                                           int lane, int num_islands,
                                           int remote_stride_packs,
                                           cudaStream_t stream) {
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = ((total_packs + K - 1) / K);
  const int add_blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_large_add_kernel<ELEMENT_F16, ELEMENT_F16>
        <<<add_blocks, LARGE_THREADS, 0, stream>>>(
            stripe_packs, 0, own, island, num_islands, remote_stride_packs);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_large_add_kernel<ELEMENT_F32, ELEMENT_F32>
        <<<add_blocks, LARGE_THREADS, 0, stream>>>(
            stripe_packs, 0, own, island, num_islands, remote_stride_packs);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_large_add_kernel<ELEMENT_F32, ELEMENT_F16>
        <<<add_blocks, LARGE_THREADS, 0, stream>>>(
            stripe_packs, 0, own, island, num_islands, remote_stride_packs);
  } else {
    return cudaErrorInvalidValue;
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 1);
  const int ag_blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_large_ag_kernel<K, ELEMENT_F16, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs,
                                                  stripe_packs, 0, lane, peers);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_large_ag_kernel<K, ELEMENT_F32, ELEMENT_F32>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs,
                                                  stripe_packs, 0, lane, peers);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_large_ag_kernel<K, ELEMENT_F32, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs,
                                                  stripe_packs, 0, lane, peers);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_for_clique(const uint4 *in, void *out, int total_packs,
                              int ctas, int32_t element, int32_t out_element,
                              const IslandBases &peers, IslandPeerBuffer *own,
                              HostBridge *bridge, int island, int lane,
                              int num_islands, cudaStream_t stream) {
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_ar_kernel<K, ELEMENT_F16, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own, bridge,
                                       island, lane, num_islands);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_ar_kernel<K, ELEMENT_F32, ELEMENT_F32>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own, bridge,
                                       island, lane, num_islands);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_ar_kernel<K, ELEMENT_F32, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own, bridge,
                                       island, lane, num_islands);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_nvlink_cross_for_clique(
    const uint4 *in, void *out, int total_packs, int ctas, int32_t element,
    int32_t out_element, const IslandBases &peers, IslandPeerBuffer *own,
    IslandPeerBuffer *partner, CrossWeights cw, int island, int lane,
    cudaStream_t stream) {
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_ar_nvlink_cross_kernel<ELEMENT_F16, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                       partner, cw, island, lane);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_ar_nvlink_cross_kernel<ELEMENT_F32, ELEMENT_F32>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                       partner, cw, island, lane);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_ar_nvlink_cross_kernel<ELEMENT_F32, ELEMENT_F16>
        <<<ctas, THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                       partner, cw, island, lane);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_large_nvlink_for_clique(
    const void *in, void *out, int64_t bytes, int32_t element,
    int32_t out_element, const LargeIslandBases &peers, LargePeerBuffer *own,
    LargePeerBuffer *partner, CrossWeights cw, int island, int lane,
    cudaStream_t stream) {
  constexpr int K = 4;
  if ((element != ELEMENT_F16 && element != ELEMENT_F32) ||
      (element == ELEMENT_F16 && out_element != ELEMENT_F16) ||
      (element == ELEMENT_F32 &&
       out_element != ELEMENT_F32 && out_element != ELEMENT_F16)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cp =
      cudaMemcpyAsync(own->scatter_data, in, static_cast<size_t>(bytes),
                      cudaMemcpyDeviceToDevice, stream);
  if (cp != cudaSuccess) {
    return cp;
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 0);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_start = static_cast<int>(
      (static_cast<int64_t>(total_packs) * cw.cum[lane]) / cw.cum[K]);
  const int stripe_end = static_cast<int>(
      (static_cast<int64_t>(total_packs) * cw.cum[lane + 1]) / cw.cum[K]);
  const int stripe_packs = stripe_end - stripe_start;
  if (stripe_packs > LARGE_STRIPE_PACKS) {
    return cudaErrorInvalidValue;
  }
  const int rs_blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (stripe_packs > 0) {
    if (element == ELEMENT_F16) {
      v100_island_large_rs_weighted_kernel<ELEMENT_F16>
          <<<rs_blocks, LARGE_THREADS, 0, stream>>>(
              total_packs, stripe_start, stripe_packs, peers, own, lane);
    } else {
      v100_island_large_rs_weighted_kernel<ELEMENT_F32>
          <<<rs_blocks, LARGE_THREADS, 0, stream>>>(
              total_packs, stripe_start, stripe_packs, peers, own, lane);
    }
  }
  v100_island_large_cross_barrier_kernel<<<1, THREADS, 0, stream>>>(own,
                                                                    partner);
  if (stripe_packs > 0) {
    v100_island_large_nvlink_exchange_kernel<<<rs_blocks, LARGE_THREADS, 0,
                                               stream>>>(stripe_packs, 0, own,
                                                         partner);
  }
  v100_island_large_cross_barrier_kernel<<<1, THREADS, 0, stream>>>(own,
                                                                    partner);
  if (stripe_packs > 0) {
    if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
      v100_island_large_add_kernel<ELEMENT_F16, ELEMENT_F16>
          <<<rs_blocks, LARGE_THREADS, 0, stream>>>(stripe_packs, 0, own,
                                                    island, 2, 0);
    } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
      v100_island_large_add_kernel<ELEMENT_F32, ELEMENT_F32>
          <<<rs_blocks, LARGE_THREADS, 0, stream>>>(stripe_packs, 0, own,
                                                    island, 2, 0);
    } else {
      v100_island_large_add_kernel<ELEMENT_F32, ELEMENT_F16>
          <<<rs_blocks, LARGE_THREADS, 0, stream>>>(stripe_packs, 0, own,
                                                    island, 2, 0);
    }
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 1);
  const int ag_per_peer = min(
      LARGE_MAX_BLOCKS / K,
      max(1, (((total_packs + K - 1) / K) + LARGE_THREADS - 1) / LARGE_THREADS));
  const int ag_blocks = ag_per_peer * K;
  if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_large_ag_weighted_kernel<ELEMENT_F16, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, cw, peers,
                                                  lane);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_large_ag_weighted_kernel<ELEMENT_F32, ELEMENT_F32>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, cw, peers,
                                                  lane);
  } else {
    v100_island_large_ag_weighted_kernel<ELEMENT_F32, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, cw, peers,
                                                  lane);
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage1_int8_for_clique(const void *in, int64_t bytes,
                                                const LargeIslandBases &peers,
                                                LargePeerBuffer *own, int lane,
                                                cudaStream_t stream) {
  const cudaError_t cp =
      cudaMemcpyAsync(own->scatter_data, in, static_cast<size_t>(bytes),
                      cudaMemcpyDeviceToDevice, stream);
  if (cp != cudaSuccess) {
    return cp;
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 0);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + K - 1) / K;
  const int n_sbs =
      (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
  const int blocks = min(
      LARGE_MAX_BLOCKS,
      max(1, (n_sbs * INT8_SB_GROUPS + LARGE_THREADS - 1) / LARGE_THREADS));
  v100_island_large_rs_int8_kernel<K><<<blocks, LARGE_THREADS, 0, stream>>>(
      total_packs, stripe_packs, n_sbs, 0, 0, 0, peers, own, lane);
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage3_int8_for_clique(
    void *out, int64_t bytes, const LargeIslandBases &peers,
    LargePeerBuffer *own, int island, int lane, int num_islands,
    int remote_stride_packs, cudaStream_t stream) {
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + K - 1) / K;
  const int n_sbs =
      (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
  const int add_blocks = min(
      LARGE_MAX_BLOCKS,
      max(1, (n_sbs * INT8_SB_GROUPS + LARGE_THREADS - 1) / LARGE_THREADS));
  v100_island_large_add_int8_kernel<false><<<add_blocks, LARGE_THREADS, 0, stream>>>(
      stripe_packs, n_sbs, 0, own, island, num_islands, remote_stride_packs);
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 1);
  const int ag_blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  v100_island_large_ag_kernel<K, ELEMENT_F16, ELEMENT_F16>
      <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, stripe_packs,
                                                0, lane, peers);
  return cudaGetLastError();
}

template <int K>
__global__ void __launch_bounds__(ZC_1CTA_THREADS)
    v100_island_ar_zc_1cta_i8_kernel(const uint4 *__restrict__ in,
                                     uint4 *__restrict__ out, int total_packs,
                                     IslandBases peers, IslandPeerBuffer *own,
                                     ZcProxyBridge *zc, int island, int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    const uint32_t next_seq = next_nonzero_seq(ld_vol_u32(&own->zc_global_seq));
    st_vol_u32(&own->zc_global_seq, next_seq);
    s_seq = next_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  uint4 *own_scat = &own->scatter_data[slot][0][0];
  for (int i = t; i < total_packs; i += ZC_1CTA_THREADS) {
    st_vol_u4(own_scat + i, in[i]);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][0], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->scatter_tag[slot][0]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  const int stripe_packs = (total_packs + K - 1) / K;
  const int base_pack = lane * stripe_packs;
  const int n_sbs = (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
  uint4 *own_gath = &own->gather_data[slot][0][0];

  const int sb = t >> 3;
  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int p0 = sb * INT8_SB_IN_PACKS + g;
  const int p1 = p0 + INT8_SB_GROUPS;
  uint4 loc_q = make_uint4(0u, 0u, 0u, 0u);
  float loc_scale = 0.0f;

  if (sb < n_sbs) {
    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;
    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int sp = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp0);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int sp = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp1);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    loc_scale = scale_f;
    loc_q = make_uint4(quant_f4_i8(sum0_lo, inv_scale),
                       quant_f4_i8(sum0_hi, inv_scale),
                       quant_f4_i8(sum1_lo, inv_scale),
                       quant_f4_i8(sum1_hi, inv_scale));
    // SoA layout keeps INT8 payload 128-byte aligned and packs scales contiguously at the tail.
    st_wt_u4(&zc->tx_data[slot][sb * INT8_SB_GROUPS + g], loc_q);
    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      st_wt_u4(&zc->tx_data[slot][n_sbs * INT8_SB_GROUPS + sb],
               make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                          packed_scales[3]));
    }
  }
  __syncthreads();
  if (t == 0) {
    st_wt_u32(&zc->tx_bytes[slot],
              static_cast<uint32_t>(n_sbs * INT8_SB_OUT_PACKS * PACK_BYTES));
    __threadfence_system();
    st_wt_u32(&zc->tx_seq[slot], seq);
    while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(16);
#endif
    }
    __threadfence_system();
  }
  __syncthreads();
  const uint4 scales_u4 =
      (sb < n_sbs && g == 0) ? ld_cv_u4(&zc->rx_data[slot][n_sbs * INT8_SB_GROUPS + sb])
                             : make_uint4(0u, 0u, 0u, 0u);
  const uint32_t sx = __shfl_sync(0xffffffffu, scales_u4.x, warp_base);
  const uint32_t sy = __shfl_sync(0xffffffffu, scales_u4.y, warp_base);
  const uint32_t sz = __shfl_sync(0xffffffffu, scales_u4.z, warp_base);
  const uint32_t sw = __shfl_sync(0xffffffffu, scales_u4.w, warp_base);
  if (sb < n_sbs) {
    const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
    const unsigned short s_h16 =
        static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
    const float scale = __half2float(__ushort_as_half(s_h16));
    const uint4 rem_q = ld_cv_u4(&zc->rx_data[slot][sb * INT8_SB_GROUPS + g]);
    // Sum symmetrically dequantized operands so both islands stay bit-exact.
    if (p0 < stripe_packs) {
      const float4 loc_lo = dequant_i8_f4(loc_q.x, loc_scale);
      const float4 loc_hi = dequant_i8_f4(loc_q.y, loc_scale);
      const float4 rem_lo = dequant_i8_f4(rem_q.x, scale);
      const float4 rem_hi = dequant_i8_f4(rem_q.y, scale);
      const float4 tot_lo =
          (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
      const float4 tot_hi =
          (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
      const uint2 h0 = f4_to_h4(tot_lo);
      const uint2 h1 = f4_to_h4(tot_hi);
      st_vol_u4(own_gath + p0, make_uint4(h0.x, h0.y, h1.x, h1.y));
    }
    if (p1 < stripe_packs) {
      const float4 loc_lo = dequant_i8_f4(loc_q.z, loc_scale);
      const float4 loc_hi = dequant_i8_f4(loc_q.w, loc_scale);
      const float4 rem_lo = dequant_i8_f4(rem_q.z, scale);
      const float4 rem_hi = dequant_i8_f4(rem_q.w, scale);
      const float4 tot_lo =
          (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
      const float4 tot_hi =
          (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
      const uint2 h0 = f4_to_h4(tot_lo);
      const uint2 h1 = f4_to_h4(tot_hi);
      st_vol_u4(own_gath + p1, make_uint4(h0.x, h0.y, h1.x, h1.y));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][0], seq);
  }
  if (t < K) {
    IslandPeerBuffer *peer = select_peer<K>(peers, t);
    while (ld_vol_u32(&peer->gather_tag[slot][0]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();
  for (int i = t; i < total_packs; i += ZC_1CTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    out[i] = ld_vol_u4(&src_peer->gather_data[slot][0][0] + src_idx);
  }
}

template <int K>
__global__ void __launch_bounds__(ZC_MCTA_THREADS)
    v100_island_ar_zc_mcta_i8_kernel(const uint4 *__restrict__ in,
                                     uint4 *__restrict__ out, int total_packs,
                                     IslandBases peers, IslandPeerBuffer *own,
                                     ZcProxyBridge *zc, int island, int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  static_assert(K * ZC_MCTA_BLOCKS <= ZC_MCTA_THREADS,
                "1-warp barrier requires K*G <= threads");
  constexpr int G = ZC_MCTA_BLOCKS;
  const int b = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    s_seq = next_nonzero_seq(ld_vol_u32(&own->zc_global_seq));
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  uint4 *own_scat = &own->scatter_data[slot][0][0];
  const int sc_per_cta = (total_packs + G - 1) / G;
  const int sc_start = b * sc_per_cta;
  const int sc_end = min(total_packs, sc_start + sc_per_cta);
  for (int i = sc_start + t; i < sc_end; i += ZC_MCTA_THREADS) {
    st_vol_u4(own_scat + i, in[i]);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][b], seq);
  }
  if (t < K * G) {
    const int p = t / G;
    const int g_idx = t % G;
    IslandPeerBuffer *peer = select_peer<K>(peers, p);
    while (ld_vol_u32(&peer->scatter_tag[slot][g_idx]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  const int stripe_packs = (total_packs + K - 1) / K;
  const int base_pack = lane * stripe_packs;
  const int n_sbs = (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
  const uint32_t tx_bytes =
      static_cast<uint32_t>(n_sbs * INT8_SB_OUT_PACKS * PACK_BYTES);
  uint4 *own_gath = &own->gather_data[slot][0][0];

  const int g = t & (INT8_SB_GROUPS - 1);
  const int warp_base = (t & 31) & ~(INT8_SB_GROUPS - 1);
  const uint32_t sb_mask = 0xffu << warp_base;
  const int sbs_per_cta = ZC_MCTA_THREADS / INT8_SB_GROUPS;
  const int sb_stride = G * sbs_per_cta;

  uint4 loc_q[ZC_MCTA_MAX_ITERS];
  float loc_s[ZC_MCTA_MAX_ITERS];
  int iter = 0;
  for (int sb = b * sbs_per_cta + (t >> 3); sb < n_sbs;
       sb += sb_stride, ++iter) {
    const int p0 = sb * INT8_SB_IN_PACKS + g;
    const int p1 = p0 + INT8_SB_GROUPS;
    const int gp0 = base_pack + p0;
    const int gp1 = base_pack + p1;
    float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p0 < stripe_packs && gp0 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int sp = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp0);
        sum0_lo = add_f4(sum0_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum0_hi = add_f4(sum0_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }
    if (p1 < stripe_packs && gp1 < total_packs) {
#pragma unroll
      for (int p = 0; p < K; ++p) {
        const int sp = (lane + p) % K;
        const uint4 raw =
            ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp1);
        sum1_lo = add_f4(sum1_lo, h4_to_f4(make_uint2(raw.x, raw.y)));
        sum1_hi = add_f4(sum1_hi, h4_to_f4(make_uint2(raw.z, raw.w)));
      }
    }

    float max_abs = 0.0f;
    max_abs = max_abs_f4(max_abs, sum0_lo);
    max_abs = max_abs_f4(max_abs, sum0_hi);
    max_abs = max_abs_f4(max_abs, sum1_lo);
    max_abs = max_abs_f4(max_abs, sum1_hi);
    const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
    const float scale_f = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    const uint4 q_pack = make_uint4(quant_f4_i8(sum0_lo, inv_scale),
                                    quant_f4_i8(sum0_hi, inv_scale),
                                    quant_f4_i8(sum1_lo, inv_scale),
                                    quant_f4_i8(sum1_hi, inv_scale));
    loc_q[iter] = q_pack;
    loc_s[iter] = scale_f;
    st_wt_u4(&zc->tx_data[slot][sb * INT8_SB_GROUPS + g], q_pack);
    const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
    uint32_t packed_scales[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = __shfl_sync(sb_mask, s_bits, warp_base + w * 2);
      const uint32_t hi =
          __shfl_sync(sb_mask, s_bits, warp_base + w * 2 + 1);
      packed_scales[w] = lo | (hi << 16);
    }
    if (g == 0) {
      st_wt_u4(&zc->tx_data[slot][n_sbs * INT8_SB_GROUPS + sb],
               make_uint4(packed_scales[0], packed_scales[1], packed_scales[2],
                          packed_scales[3]));
    }
  }

  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->stage_rs_tag[slot][b], seq);
  }
  if (b == 0) {
    if (t < G) {
      while (ld_vol_u32(&own->stage_rs_tag[slot][t]) != seq) {
        spin_pause();
      }
    }
    __syncthreads();
    if (t == 0) {
      st_vol_u32(&own->zc_global_seq, seq);
      st_wt_u32(&zc->tx_bytes[slot], tx_bytes);
      __threadfence_system();
      st_wt_u32(&zc->tx_seq[slot], seq);
      while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
        spin_pause();
      }
      __threadfence_system();
      st_vol_u32(&own->zc_rx_ready[slot], seq);
    }
  } else if (t == 0) {
    while (ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
      spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  const int rx_iters = (n_sbs + sb_stride - 1) / sb_stride;
  for (int it = 0; it < rx_iters; ++it) {
    const int sb = b * sbs_per_cta + (t >> 3) + it * sb_stride;
    const uint4 scales_u4 =
        (sb < n_sbs && g == 0)
            ? ld_cv_u4(&zc->rx_data[slot][n_sbs * INT8_SB_GROUPS + sb])
            : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t sx = __shfl_sync(0xffffffffu, scales_u4.x, warp_base);
    const uint32_t sy = __shfl_sync(0xffffffffu, scales_u4.y, warp_base);
    const uint32_t sz = __shfl_sync(0xffffffffu, scales_u4.z, warp_base);
    const uint32_t sw = __shfl_sync(0xffffffffu, scales_u4.w, warp_base);
    if (sb < n_sbs) {
      const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
      const unsigned short s_h16 =
          static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
      const float scale = __half2float(__ushort_as_half(s_h16));
      const uint4 rem_q = ld_cv_u4(&zc->rx_data[slot][sb * INT8_SB_GROUPS + g]);
      const uint4 lq = loc_q[it];
      const float ls = loc_s[it];
      const int p0 = sb * INT8_SB_IN_PACKS + g;
      const int p1 = p0 + INT8_SB_GROUPS;
      if (p0 < stripe_packs) {
        const float4 loc_lo = dequant_i8_f4(lq.x, ls);
        const float4 loc_hi = dequant_i8_f4(lq.y, ls);
        const float4 rem_lo = dequant_i8_f4(rem_q.x, scale);
        const float4 rem_hi = dequant_i8_f4(rem_q.y, scale);
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        st_vol_u4(own_gath + p0, make_uint4(h0.x, h0.y, h1.x, h1.y));
      }
      if (p1 < stripe_packs) {
        const float4 loc_lo = dequant_i8_f4(lq.z, ls);
        const float4 loc_hi = dequant_i8_f4(lq.w, ls);
        const float4 rem_lo = dequant_i8_f4(rem_q.z, scale);
        const float4 rem_hi = dequant_i8_f4(rem_q.w, scale);
        const float4 tot_lo =
            (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
        const float4 tot_hi =
            (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
        const uint2 h0 = f4_to_h4(tot_lo);
        const uint2 h1 = f4_to_h4(tot_hi);
        st_vol_u4(own_gath + p1, make_uint4(h0.x, h0.y, h1.x, h1.y));
      }
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][b], seq);
  }
  if (t < K * G) {
    const int p = t / G;
    const int g_idx = t % G;
    IslandPeerBuffer *peer = select_peer<K>(peers, p);
    while (ld_vol_u32(&peer->gather_tag[slot][g_idx]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  for (int i = sc_start + t; i < sc_end; i += ZC_MCTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    out[i] = ld_vol_u4(&src_peer->gather_data[slot][0][0] + src_idx);
  }
}

template <int K, int IN_ELEM, int OUT_ELEM>
__global__ void __launch_bounds__(ZC_MCTA_THREADS)
    v100_island_ar_zc_mcta_kernel(const uint4 *__restrict__ in,
                                  void *__restrict__ out, int total_packs,
                                  IslandBases peers, IslandPeerBuffer *own,
                                  ZcProxyBridge *zc, int island, int lane) {
  static_assert(K == 2 || K == 4, "clique size must be 2 or 4");
  constexpr int G = ZC_MCTA_BLOCKS;
  const int b = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_seq;
  if (t == 0) {
    s_seq = next_nonzero_seq(ld_vol_u32(&own->zc_global_seq));
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & RING_MASK);

  uint4 *own_scat = &own->scatter_data[slot][0][0];
  const int sc_per_cta = (total_packs + G - 1) / G;
  const int sc_start = b * sc_per_cta;
  const int sc_end = min(total_packs, sc_start + sc_per_cta);
  for (int i = sc_start + t; i < sc_end; i += ZC_MCTA_THREADS) {
    st_vol_u4(own_scat + i, in[i]);
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->scatter_tag[slot][b], seq);
  }
  if (t < K * G) {
    const int p = t / G;
    const int g_idx = t % G;
    IslandPeerBuffer *peer = select_peer<K>(peers, p);
    while (ld_vol_u32(&peer->scatter_tag[slot][g_idx]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  const int stripe_packs = (total_packs + K - 1) / K;
  const int base_pack = lane * stripe_packs;
  uint4 *own_gath = &own->gather_data[slot][0][0];
  uint4 *tmp_local = own->stage_contig_local;
  const int st_per_cta = (stripe_packs + G - 1) / G;
  const int st_start = b * st_per_cta;
  const int st_end = min(stripe_packs, st_start + st_per_cta);

  for (int i = st_start + t; i < st_end; i += ZC_MCTA_THREADS) {
    const int gp = base_pack + i;
    if constexpr (IN_ELEM == ELEMENT_F16) {
      float4 slo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 shi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gp < total_packs) {
#pragma unroll
        for (int p = 0; p < K; ++p) {
          const int sp = (lane + p) % K;
          const uint4 raw =
              ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp);
          slo = add_f4(slo, h4_to_f4(make_uint2(raw.x, raw.y)));
          shi = add_f4(shi, h4_to_f4(make_uint2(raw.z, raw.w)));
        }
      }
      const uint2 h0 = f4_to_h4(slo);
      const uint2 h1 = f4_to_h4(shi);
      const uint4 packed = make_uint4(h0.x, h0.y, h1.x, h1.y);
      tmp_local[i] = packed;
      st_wt_u4(&zc->tx_data[slot][i], packed);
    } else {
      float4 sf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gp < total_packs) {
#pragma unroll
        for (int p = 0; p < K; ++p) {
          const int sp = (lane + p) % K;
          const uint4 raw =
              ld_vol_u4(&peers.base[sp]->scatter_data[slot][0][0] + gp);
          sf = add_f4(sf, u4_to_f4(raw));
        }
      }
      const uint4 packed = f4_to_u4(sf);
      tmp_local[i] = packed;
      st_wt_u4(&zc->tx_data[slot][i], packed);
    }
  }

  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->stage_rs_tag[slot][b], seq);
  }
  if (b == 0) {
    if (t < G) {
      while (ld_vol_u32(&own->stage_rs_tag[slot][t]) != seq) {
        spin_pause();
      }
    }
    __syncthreads();
    if (t == 0) {
      st_vol_u32(&own->zc_global_seq, seq);
      st_wt_u32(&zc->tx_bytes[slot],
                static_cast<uint32_t>(stripe_packs * PACK_BYTES));
      __threadfence_system();
      st_wt_u32(&zc->tx_seq[slot], seq);
      while (ld_cv_u32(&zc->rx_seq[slot]) != seq) {
        spin_pause();
      }
      __threadfence_system();
      st_vol_u32(&own->zc_rx_ready[slot], seq);
    }
  } else if (t == 0) {
    while (ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
      spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  for (int i = st_start + t; i < st_end; i += ZC_MCTA_THREADS) {
    const uint4 loc_u = tmp_local[i];
    const uint4 rem_u = ld_cv_u4(&zc->rx_data[slot][i]);
    if constexpr (IN_ELEM == ELEMENT_F16) {
      const float4 loc_lo = h4_to_f4(make_uint2(loc_u.x, loc_u.y));
      const float4 loc_hi = h4_to_f4(make_uint2(loc_u.z, loc_u.w));
      const float4 rem_lo = h4_to_f4(make_uint2(rem_u.x, rem_u.y));
      const float4 rem_hi = h4_to_f4(make_uint2(rem_u.z, rem_u.w));
      const float4 tot_lo =
          (island == 0) ? add_f4(loc_lo, rem_lo) : add_f4(rem_lo, loc_lo);
      const float4 tot_hi =
          (island == 0) ? add_f4(loc_hi, rem_hi) : add_f4(rem_hi, loc_hi);
      const uint2 h0 = f4_to_h4(tot_lo);
      const uint2 h1 = f4_to_h4(tot_hi);
      st_vol_u4(own_gath + i, make_uint4(h0.x, h0.y, h1.x, h1.y));
    } else {
      const float4 loc_f = u4_to_f4(loc_u);
      const float4 rem_f = u4_to_f4(rem_u);
      const float4 tot =
          (island == 0) ? add_f4(loc_f, rem_f) : add_f4(rem_f, loc_f);
      if constexpr (OUT_ELEM == ELEMENT_F16) {
        st_vol_u2(reinterpret_cast<uint2 *>(own_gath) + i, f4_to_h4(tot));
      } else {
        st_vol_u4(own_gath + i, f4_to_u4(tot));
      }
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
    st_vol_u32(&own->gather_tag[slot][b], seq);
  }
  if (t < K * G) {
    const int p = t / G;
    const int g_idx = t % G;
    IslandPeerBuffer *peer = select_peer<K>(peers, p);
    while (ld_vol_u32(&peer->gather_tag[slot][g_idx]) != seq) {
      spin_pause();
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence_system();
  }
  __syncthreads();

  for (int i = sc_start + t; i < sc_end; i += ZC_MCTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    IslandPeerBuffer *src_peer = select_peer<K>(peers, src_lane);
    if constexpr (IN_ELEM == ELEMENT_F32 && OUT_ELEM == ELEMENT_F16) {
      reinterpret_cast<uint2 *>(out)[i] = ld_vol_u2(
          reinterpret_cast<const uint2 *>(&src_peer->gather_data[slot][0][0]) +
          src_idx);
    } else {
      reinterpret_cast<uint4 *>(out)[i] =
          ld_vol_u4(&src_peer->gather_data[slot][0][0] + src_idx);
    }
  }
}

template <int K>
cudaError_t launch_zc_for_clique(const uint4 *in, void *out, int total_packs,
                                 int ctas, int32_t element, int32_t out_element,
                                 int32_t use_int8, const IslandBases &peers,
                                 IslandPeerBuffer *own, ZcProxyBridge *zc,
                                 int island, int lane, cudaStream_t stream) {
  (void)ctas;
  const int64_t bytes = static_cast<int64_t>(total_packs) * PACK_BYTES;
  const int64_t max_1cta_bytes =
      (K == 4) ? ZC_1CTA_MAX_BYTES : (ZC_1CTA_MAX_BYTES / 2);
  const bool f16_i8 =
      (use_int8 != 0 && element == ELEMENT_F16 && out_element == ELEMENT_F16);
  const int stripe_packs = (total_packs + K - 1) / K;
  const int n_sbs = (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
  if (bytes <= max_1cta_bytes) {
    if (f16_i8 && n_sbs <= ZC_1CTA_THREADS / INT8_SB_GROUPS) {
      v100_island_ar_zc_1cta_i8_kernel<K><<<1, ZC_1CTA_THREADS, 0, stream>>>(
          in, reinterpret_cast<uint4 *>(out), total_packs, peers, own, zc,
          island, lane);
    } else if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
      v100_island_ar_zc_1cta_kernel<K, ELEMENT_F16, ELEMENT_F16>
          <<<1, ZC_1CTA_THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                              zc, island, lane);
    } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
      v100_island_ar_zc_1cta_kernel<K, ELEMENT_F32, ELEMENT_F32>
          <<<1, ZC_1CTA_THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                              zc, island, lane);
    } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
      v100_island_ar_zc_1cta_kernel<K, ELEMENT_F32, ELEMENT_F16>
          <<<1, ZC_1CTA_THREADS, 0, stream>>>(in, out, total_packs, peers, own,
                                              zc, island, lane);
    } else {
      return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
  }
  constexpr int MCTA_SB_CAP =
      ZC_MCTA_BLOCKS * (ZC_MCTA_THREADS / INT8_SB_GROUPS) * ZC_MCTA_MAX_ITERS;
  if (f16_i8 && n_sbs <= MCTA_SB_CAP) {
    v100_island_ar_zc_mcta_i8_kernel<K>
        <<<ZC_MCTA_BLOCKS, ZC_MCTA_THREADS, 0, stream>>>(
            in, reinterpret_cast<uint4 *>(out), total_packs, peers, own, zc,
            island, lane);
  } else if (element == ELEMENT_F16 && out_element == ELEMENT_F16) {
    v100_island_ar_zc_mcta_kernel<K, ELEMENT_F16, ELEMENT_F16>
        <<<ZC_MCTA_BLOCKS, ZC_MCTA_THREADS, 0, stream>>>(
            in, out, total_packs, peers, own, zc, island, lane);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F32) {
    v100_island_ar_zc_mcta_kernel<K, ELEMENT_F32, ELEMENT_F32>
        <<<ZC_MCTA_BLOCKS, ZC_MCTA_THREADS, 0, stream>>>(
            in, out, total_packs, peers, own, zc, island, lane);
  } else if (element == ELEMENT_F32 && out_element == ELEMENT_F16) {
    v100_island_ar_zc_mcta_kernel<K, ELEMENT_F32, ELEMENT_F16>
        <<<ZC_MCTA_BLOCKS, ZC_MCTA_THREADS, 0, stream>>>(
            in, out, total_packs, peers, own, zc, island, lane);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage1_slot_for_clique(
    const void *in, int64_t bytes, int scatter_off, int stripe_off, int q_off,
    int32_t use_int8, const LargeIslandBases &peers, LargePeerBuffer *own,
    int lane, cudaStream_t stream) {
  if (in != static_cast<const void *>(own->scatter_data + scatter_off)) {
    const cudaError_t cp = cudaMemcpyAsync(own->scatter_data + scatter_off, in,
                                           static_cast<size_t>(bytes),
                                           cudaMemcpyDeviceToDevice, stream);
    if (cp != cudaSuccess) {
      return cp;
    }
  }
  v100_island_large_barrier_kernel<K><<<1, THREADS, 0, stream>>>(peers, own, 0);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + K - 1) / K;
  if (use_int8 != COMPRESS_NONE) {
    const int n_sbs =
        (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
    const int blocks = min(
        LARGE_MAX_BLOCKS,
        max(1, (n_sbs * INT8_SB_GROUPS + LARGE_THREADS - 1) / LARGE_THREADS));
    if (use_int8 == COMPRESS_INT4) {
      v100_island_large_rs_int4_kernel<K><<<blocks, LARGE_THREADS, 0, stream>>>(
          total_packs, stripe_packs, n_sbs, scatter_off, stripe_off, q_off,
          peers, own, lane);
    } else if (use_int8 == COMPRESS_INT5) {
      v100_island_large_rs_int5_kernel<K><<<blocks, LARGE_THREADS, 0, stream>>>(
          total_packs, stripe_packs, n_sbs, scatter_off, stripe_off, q_off,
          peers, own, lane);
    } else if (use_int8 == COMPRESS_INT6) {
      v100_island_large_rs_int6_kernel<K><<<blocks, LARGE_THREADS, 0, stream>>>(
          total_packs, stripe_packs, n_sbs, scatter_off, stripe_off, q_off,
          peers, own, lane);
    } else {
      v100_island_large_rs_int8_kernel<K><<<blocks, LARGE_THREADS, 0, stream>>>(
          total_packs, stripe_packs, n_sbs, scatter_off, stripe_off, q_off,
          peers, own, lane);
    }
  } else {
    const int blocks =
        min(LARGE_MAX_BLOCKS,
            max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
    v100_island_large_rs_kernel<K, ELEMENT_F16>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            total_packs, stripe_packs, scatter_off, stripe_off, peers, own,
            lane);
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_stage1_band_for_clique(
    const void *in, int64_t bytes, int32_t band_slot, int32_t use_int8,
    const LargeIslandBases &peers, LargePeerBuffer *own, int lane,
    cudaStream_t stream) {
  return launch_large_stage1_slot_for_clique<K>(
      in, bytes, band_slot * LARGE_HALF_SCATTER_PACKS,
      band_slot * LARGE_HALF_STRIPE_PACKS,
      band_slot * LARGE_HALF_STRIPE_Q_PACKS, use_int8, peers, own, lane,
      stream);
}

template <int K>
cudaError_t launch_large_add_slot_for_clique(
    int64_t bytes, int stripe_off, int32_t use_int8, LargePeerBuffer *own,
    int32_t island, int32_t num_islands, int32_t remote_stride_packs,
    cudaStream_t stream) {
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + K - 1) / K;
  if (use_int8 != COMPRESS_NONE) {
    const int n_sbs =
        (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
    const int blocks = min(
        LARGE_MAX_BLOCKS,
        max(1, (n_sbs * INT8_SB_GROUPS + LARGE_THREADS - 1) / LARGE_THREADS));
    if (use_int8 == COMPRESS_INT4) {
      v100_island_large_add_int4_kernel<false><<<blocks, LARGE_THREADS, 0, stream>>>(
          stripe_packs, n_sbs, stripe_off, own, island, num_islands,
          remote_stride_packs);
    } else if (use_int8 == COMPRESS_INT5) {
      v100_island_large_add_int5_kernel<false><<<blocks, LARGE_THREADS, 0, stream>>>(
          stripe_packs, n_sbs, stripe_off, own, island, num_islands,
          remote_stride_packs);
    } else if (use_int8 == COMPRESS_INT6) {
      v100_island_large_add_int6_kernel<false><<<blocks, LARGE_THREADS, 0, stream>>>(
          stripe_packs, n_sbs, stripe_off, own, island, num_islands,
          remote_stride_packs);
    } else {
      v100_island_large_add_int8_kernel<false><<<blocks, LARGE_THREADS, 0, stream>>>(
          stripe_packs, n_sbs, stripe_off, own, island, num_islands,
          remote_stride_packs);
    }
  } else {
    const int blocks =
        min(LARGE_MAX_BLOCKS,
            max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
    v100_island_large_add_kernel<ELEMENT_F16, ELEMENT_F16>
        <<<blocks, LARGE_THREADS, 0, stream>>>(stripe_packs, stripe_off, own,
                                               island, num_islands,
                                               remote_stride_packs);
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_add_slot_scatter_for_clique(
    void *dst, int64_t bytes, int stripe_off, int band_row_packs,
    int dst_row_packs, int dst_col_off, int32_t use_int8, LargePeerBuffer *own,
    int32_t island, cudaStream_t stream) {
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + K - 1) / K;
  uint4 *dst_u4 = reinterpret_cast<uint4 *>(dst);
  if (use_int8 != COMPRESS_NONE) {
    const int n_sbs =
        (stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS;
    const int blocks = min(
        LARGE_MAX_BLOCKS,
        max(1, (n_sbs * INT8_SB_GROUPS + LARGE_THREADS - 1) / LARGE_THREADS));
    if (use_int8 == COMPRESS_INT4) {
      v100_island_large_add_int4_kernel<true>
          <<<blocks, LARGE_THREADS, 0, stream>>>(
              stripe_packs, n_sbs, stripe_off, own, island, 2, 0, dst_u4,
              band_row_packs, dst_row_packs, dst_col_off);
    } else if (use_int8 == COMPRESS_INT5) {
      v100_island_large_add_int5_kernel<true>
          <<<blocks, LARGE_THREADS, 0, stream>>>(
              stripe_packs, n_sbs, stripe_off, own, island, 2, 0, dst_u4,
              band_row_packs, dst_row_packs, dst_col_off);
    } else if (use_int8 == COMPRESS_INT6) {
      v100_island_large_add_int6_kernel<true>
          <<<blocks, LARGE_THREADS, 0, stream>>>(
              stripe_packs, n_sbs, stripe_off, own, island, 2, 0, dst_u4,
              band_row_packs, dst_row_packs, dst_col_off);
    } else {
      v100_island_large_add_int8_kernel<true>
          <<<blocks, LARGE_THREADS, 0, stream>>>(
              stripe_packs, n_sbs, stripe_off, own, island, 2, 0, dst_u4,
              band_row_packs, dst_row_packs, dst_col_off);
    }
  } else {
    const int blocks =
        min(LARGE_MAX_BLOCKS,
            max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
    v100_island_large_add_kernel<ELEMENT_F16, ELEMENT_F16, true>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            stripe_packs, stripe_off, own, island, 2, 0, dst_u4, band_row_packs,
            dst_row_packs, dst_col_off);
  }
  return cudaGetLastError();
}

template <int K>
cudaError_t launch_large_add_band_for_clique(
    int64_t bytes, int32_t band_slot, int32_t use_int8, LargePeerBuffer *own,
    int32_t island, int32_t num_islands, int32_t remote_stride_packs,
    cudaStream_t stream) {
  return launch_large_add_slot_for_clique<K>(
      bytes, band_slot * LARGE_HALF_STRIPE_PACKS, use_int8, own, island,
      num_islands, remote_stride_packs, stream);
}

bool parse_cross_weights(const int32_t *cum_weights, CrossWeights *out) {
  if (cum_weights == nullptr) {
    for (int i = 0; i <= 4; ++i) {
      out->cum[i] = i;
    }
    return true;
  }
  if (cum_weights[0] != 0 || cum_weights[4] <= 0) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    const int32_t w = cum_weights[i + 1] - cum_weights[i];
    if (w <= 0 || w * 2 > cum_weights[4]) {
      return false;
    }
  }
  for (int i = 0; i <= 4; ++i) {
    out->cum[i] = cum_weights[i];
  }
  return true;
}

}  // namespace

extern "C" int32_t mistralrs_v100_island_ar_max_bytes() { return MAX_BYTES; }

extern "C" int32_t mistralrs_v100_island_ar_large_max_bytes() {
  return LARGE_MAX_BYTES;
}

extern "C" int32_t mistralrs_v100_island_ar_large_chunk_bytes() {
  return LARGE_CHUNK_BYTES;
}

extern "C" size_t mistralrs_v100_island_ar_bridge_bytes() {
  return sizeof(HostBridge);
}

extern "C" size_t mistralrs_v100_island_ar_bridge_header_bytes() {
  return offsetof(HostBridge, data);
}

extern "C" size_t mistralrs_v100_island_ar_zc_bridge_bytes() {
  return sizeof(ZcProxyBridge);
}

extern "C" void mistralrs_v100_island_ar_zc_bridge_ptrs(
    void *host_bridge, uint32_t **tx_seq, uint32_t **tx_bytes,
    uint32_t **rx_seq, uint8_t **tx_data, uint8_t **rx_data,
    size_t *slot_stride) {
  ZcProxyBridge *zc = reinterpret_cast<ZcProxyBridge *>(host_bridge);
  *tx_seq = zc->tx_seq;
  *tx_bytes = zc->tx_bytes;
  *rx_seq = zc->rx_seq;
  *tx_data = reinterpret_cast<uint8_t *>(zc->tx_data);
  *rx_data = reinterpret_cast<uint8_t *>(zc->rx_data);
  *slot_stride = static_cast<size_t>(ZC_PROXY_SLOT_BYTES);
}

extern "C" void mistralrs_v100_island_ar_stage_ptrs(void *own_buf,
                                                    uint64_t *local_out,
                                                    uint64_t *remote_out) {
  IslandPeerBuffer *own = reinterpret_cast<IslandPeerBuffer *>(own_buf);
  *local_out = reinterpret_cast<uint64_t>(own->stage_contig_local);
  *remote_out = reinterpret_cast<uint64_t>(own->stage_contig_remote);
}

extern "C" void mistralrs_v100_island_ar_large_ptrs(void *own_large_buf,
                                                    uint64_t *local_out,
                                                    uint64_t *remote_out) {
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_buf);
  *local_out = reinterpret_cast<uint64_t>(own->stripe_local);
  *remote_out = reinterpret_cast<uint64_t>(own->stripe_remote);
}

extern "C" void mistralrs_v100_island_ar_large_q_ptrs(void *own_large_buf,
                                                      uint64_t *q_local_out) {
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_buf);
  *q_local_out = reinterpret_cast<uint64_t>(own->stripe_q_local);
}

extern "C" void mistralrs_v100_island_ar_large_scatter_ptr(
    void *own_large_buf, uint64_t *scatter_out) {
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_buf);
  *scatter_out = reinterpret_cast<uint64_t>(own->scatter_data);
}

extern "C" int32_t mistralrs_v100_island_ar_large_alloc(void **buffer) {
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, sizeof(LargePeerBuffer));
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  err = cudaMemset(ptr, 0, sizeof(LargePeerBuffer));
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  *buffer = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_large_alloc_ipc(void **buffer,
                                                            void *handle) {
  void *ptr = nullptr;
  const int32_t status = mistralrs_v100_island_ar_large_alloc(&ptr);
  if (status != 0) {
    return status;
  }
  const cudaError_t err =
      cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t *>(handle), ptr);
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  *buffer = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_stage1_launch(
    const void *input, int64_t bytes, int32_t element,
    const uint64_t *island_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (bytes <= 0 || bytes > MAX_BYTES || bytes % PACK_BYTES != 0 || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  IslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (island_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<IslandPeerBuffer *>(island_bases[i]);
  }
  IslandPeerBuffer *own = peers.base[lane];
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int ctas = (total_packs + CTA_PACKS - 1) / CTA_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_stage1_for_clique<4>(
        reinterpret_cast<const uint4 *>(input), total_packs, ctas, element,
        peers, own, lane, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_stage1_for_clique<2>(
        reinterpret_cast<const uint4 *>(input), total_packs, ctas, element,
        peers, own, lane, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_stage3_launch(
    void *out, int64_t bytes, int32_t element, int32_t out_element,
    const uint64_t *island_bases, int32_t island, int32_t lane,
    int32_t clique_size, int32_t num_islands, int32_t remote_stride_vecs,
    cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  if (bytes <= 0 || bytes > MAX_BYTES || bytes % PACK_BYTES != 0 ||
      num_islands < 2 || num_islands > MAX_ISLANDS || island < 0 ||
      island >= num_islands || lane < 0 || lane >= clique_size ||
      (num_islands > 2 && remote_stride_vecs < 0) ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  IslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (island_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<IslandPeerBuffer *>(island_bases[i]);
  }
  IslandPeerBuffer *own = peers.base[lane];
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int ctas = (total_packs + CTA_PACKS - 1) / CTA_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_stage3_for_clique<4>(
        out, total_packs, ctas, element, out_element, peers, own, island,
        num_islands, remote_stride_vecs, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_stage3_for_clique<2>(
        out, total_packs, ctas, element, out_element, peers, own, island,
        num_islands, remote_stride_vecs, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage1_launch(
    const void *input, int64_t bytes, int32_t element,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage1_for_clique<4>(
        input, bytes, element, peers, own, lane, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage1_for_clique<2>(
        input, bytes, element, peers, own, lane, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage3_launch(
    void *out, int64_t bytes, int32_t element, int32_t out_element,
    const uint64_t *large_bases, int32_t island, int32_t lane,
    int32_t clique_size, int32_t num_islands, int32_t remote_stride_packs,
    cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      num_islands < 2 || num_islands > MAX_ISLANDS || island < 0 ||
      island >= num_islands || lane < 0 || lane >= clique_size ||
      (num_islands > 2 && remote_stride_packs < 0) ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage3_for_clique<4>(
        out, bytes, element, out_element, peers, own, island, lane, num_islands,
        remote_stride_packs, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage3_for_clique<2>(
        out, bytes, element, out_element, peers, own, island, lane, num_islands,
        remote_stride_packs, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage1_int8_launch(
    const void *input, int64_t bytes, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(
        launch_large_stage1_int8_for_clique<4>(input, bytes, peers, own, lane,
                                               stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(
        launch_large_stage1_int8_for_clique<2>(input, bytes, peers, own, lane,
                                               stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage3_int8_launch(
    void *out, int64_t bytes, const uint64_t *large_bases, int32_t island,
    int32_t lane, int32_t clique_size, int32_t num_islands,
    int32_t remote_stride_packs, cudaStream_t stream) {
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      num_islands < 2 || num_islands > MAX_ISLANDS || island < 0 ||
      island >= num_islands || lane < 0 || lane >= clique_size ||
      (num_islands > 2 && remote_stride_packs < 0) ||
      reinterpret_cast<uintptr_t>(out) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage3_int8_for_clique<4>(
        out, bytes, peers, own, island, lane, num_islands, remote_stride_packs,
        stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage3_int8_for_clique<2>(
        out, bytes, peers, own, island, lane, num_islands, remote_stride_packs,
        stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_handle_bytes() {
  return static_cast<int32_t>(sizeof(cudaIpcMemHandle_t));
}

extern "C" int32_t mistralrs_v100_query_peer_link(int32_t device, int32_t peer,
                                                  int32_t *can_access,
                                                  int32_t *native_atomic,
                                                  int32_t *perf_rank) {
  if (can_access == nullptr || native_atomic == nullptr ||
      perf_rank == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  *can_access = 0;
  *native_atomic = 0;
  *perf_rank = 255;
  int access = 0;
  cudaError_t err = cudaDeviceCanAccessPeer(&access, device, peer);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return static_cast<int32_t>(err);
  }
  *can_access = (access != 0) ? 1 : 0;
  if (access == 0) {
    return 0;
  }
  int atomic = 0;
  err = cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported,
                                  device, peer);
  if (err == cudaSuccess) {
    *native_atomic = (atomic != 0) ? 1 : 0;
  } else {
    cudaGetLastError();
  }
  int rank = 255;
  err = cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, device,
                                  peer);
  if (err == cudaSuccess) {
    *perf_rank = rank;
  } else {
    cudaGetLastError();
  }
  return 0;
}

extern "C" int32_t mistralrs_v100_device_pci_bus_id(int32_t device, char *buf,
                                                    int32_t len) {
  if (buf == nullptr || len <= 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  buf[0] = '\0';
  const cudaError_t err = cudaDeviceGetPCIBusId(buf, len, device);
  if (err != cudaSuccess) {
    cudaGetLastError();
  }
  return static_cast<int32_t>(err);
}

extern "C" int32_t mistralrs_v100_island_ar_can_access_peer(
    int32_t device, int32_t peer, int32_t allow_pcie_p2p, int32_t *can) {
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
  if (allow_pcie_p2p != 0) {
    *can = 1;
    return 0;
  }
  int native_atomic = 0;
  err = cudaDeviceGetP2PAttribute(&native_atomic,
                                  cudaDevP2PAttrNativeAtomicSupported, device,
                                  peer);
  if (err != cudaSuccess) {
    cudaGetLastError();
  }
  *can = (err == cudaSuccess && native_atomic != 0) ? 1 : 0;
  return static_cast<int32_t>(err);
}

extern "C" int32_t mistralrs_v100_island_ar_alloc(void **buffer) {
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, sizeof(IslandPeerBuffer));
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  err = cudaMemset(ptr, 0, sizeof(IslandPeerBuffer));
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  *buffer = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_alloc_ipc(void **buffer,
                                                      void *handle) {
  void *ptr = nullptr;
  const int32_t status = mistralrs_v100_island_ar_alloc(&ptr);
  if (status != 0) {
    return status;
  }
  const cudaError_t err =
      cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t *>(handle), ptr);
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return static_cast<int32_t>(err);
  }
  *buffer = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_open_ipc(const void *handle,
                                                     void **buffer) {
  const cudaError_t err = cudaIpcOpenMemHandle(
      buffer, *reinterpret_cast<const cudaIpcMemHandle_t *>(handle),
      cudaIpcMemLazyEnablePeerAccess);
  if (err != cudaSuccess) {
    cudaGetLastError();
  }
  return static_cast<int32_t>(err);
}

extern "C" int32_t mistralrs_v100_island_ar_close_ipc(void *buffer) {
  return static_cast<int32_t>(cudaIpcCloseMemHandle(buffer));
}

extern "C" int32_t mistralrs_v100_island_ar_free(void *buffer) {
  return static_cast<int32_t>(cudaFree(buffer));
}

extern "C" int32_t mistralrs_v100_island_ar_host_alloc(void **host_ptr,
                                                       uint64_t *dev_ptr_out,
                                                       size_t bytes,
                                                       int32_t devicemap) {
  unsigned int flags = cudaHostAllocPortable;
  if (devicemap != 0) {
    flags |= cudaHostAllocMapped;
  }
  void *ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&ptr, bytes, flags);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  cudaMemset(ptr, 0, bytes);
  if (dev_ptr_out != nullptr) {
    if (devicemap != 0) {
      void *dptr = nullptr;
      err = cudaHostGetDevicePointer(&dptr, ptr, 0);
      if (err != cudaSuccess) {
        cudaFreeHost(ptr);
        return static_cast<int32_t>(err);
      }
      *dev_ptr_out = reinterpret_cast<uint64_t>(dptr);
    } else {
      *dev_ptr_out = 0;
    }
  }
  *host_ptr = ptr;
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_host_dev_ptr(void *host_ptr,
                                                         uint64_t *dev_ptr_out) {
  void *dptr = nullptr;
  cudaError_t err = cudaHostGetDevicePointer(&dptr, host_ptr, 0);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  *dev_ptr_out = reinterpret_cast<uint64_t>(dptr);
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_host_free(void *host_ptr) {
  if (host_ptr == nullptr) {
    return 0;
  }
  return static_cast<int32_t>(cudaFreeHost(host_ptr));
}

extern "C" int32_t mistralrs_v100_island_ar_event_create(void **ev_out) {
  cudaEvent_t ev = nullptr;
  cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  *ev_out = reinterpret_cast<void *>(ev);
  return 0;
}

extern "C" int32_t mistralrs_v100_island_ar_event_destroy(void *ev_raw) {
  if (ev_raw == nullptr) {
    return 0;
  }
  return static_cast<int32_t>(
      cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev_raw)));
}

extern "C" int32_t mistralrs_v100_island_ar_dma_exchange(
    uint64_t src_dev, uint64_t dst_dev, void *tx_pinned, void *rx_pinned,
    size_t bytes, void *ev_raw, cudaHostFn_t host_fn, void *user_data,
    int32_t use_host_func, int32_t *cb_enqueued, cudaStream_t stream) {
  if (cb_enqueued != nullptr) {
    *cb_enqueued = 0;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(stream, &cap);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  err = cudaMemcpyAsync(tx_pinned, reinterpret_cast<const void *>(src_dev),
                        bytes, cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    return static_cast<int32_t>(err);
  }
  if (cap == cudaStreamCaptureStatusNone && use_host_func == 0) {
    cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(ev_raw);
    err = cudaEventRecord(ev, stream);
    if (err != cudaSuccess) {
      return static_cast<int32_t>(err);
    }
    err = cudaEventSynchronize(ev);
    if (err != cudaSuccess) {
      return static_cast<int32_t>(err);
    }
    host_fn(user_data);
  } else {
    err = cudaLaunchHostFunc(stream, host_fn, user_data);
    if (err != cudaSuccess) {
      return static_cast<int32_t>(err);
    }
    if (cb_enqueued != nullptr) {
      *cb_enqueued = 1;
    }
  }
  err = cudaMemcpyAsync(reinterpret_cast<void *>(dst_dev), rx_pinned, bytes,
                        cudaMemcpyHostToDevice, stream);
  return static_cast<int32_t>(err);
}

extern "C" int32_t mistralrs_v100_island_ar_launch(
    const void *input, void *out, int64_t bytes, int32_t element,
    int32_t out_element, const uint64_t *island_bases, uint64_t bridge_dev_ptr,
    int32_t island, int32_t lane, int32_t clique_size, int32_t num_islands,
    cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  if (bytes <= 0 || bytes > MAX_BYTES || bytes % PACK_BYTES != 0 ||
      num_islands < 2 || num_islands > MAX_ISLANDS || island < 0 ||
      island >= num_islands || lane < 0 || lane >= clique_size ||
      bridge_dev_ptr == 0 ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  IslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (island_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<IslandPeerBuffer *>(island_bases[i]);
  }
  IslandPeerBuffer *own = peers.base[lane];
  HostBridge *bridge = reinterpret_cast<HostBridge *>(bridge_dev_ptr);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int ctas = (total_packs + CTA_PACKS - 1) / CTA_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_for_clique<4>(
        reinterpret_cast<const uint4 *>(input), out, total_packs, ctas, element,
        out_element, peers, own, bridge, island, lane, num_islands, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_for_clique<2>(
        reinterpret_cast<const uint4 *>(input), out, total_packs, ctas, element,
        out_element, peers, own, bridge, island, lane, num_islands, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_nvlink_cross_launch(
    const void *input, void *out, int64_t bytes, int32_t element,
    int32_t out_element, const uint64_t *island_bases, uint64_t partner_base,
    const int32_t *cross_cum_weights, int32_t island, int32_t lane,
    cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  CrossWeights cw = {};
  if (bytes <= 0 || bytes > MAX_BYTES || bytes % PACK_BYTES != 0 ||
      island < 0 || island >= NUM_ISLANDS || lane < 0 || lane >= MAX_CLIQUE ||
      partner_base == 0 || !parse_cross_weights(cross_cum_weights, &cw) ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  IslandBases peers = {};
  for (int i = 0; i < MAX_CLIQUE; ++i) {
    if (island_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<IslandPeerBuffer *>(island_bases[i]);
  }
  IslandPeerBuffer *own = peers.base[lane];
  IslandPeerBuffer *partner = reinterpret_cast<IslandPeerBuffer *>(partner_base);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int ctas = (total_packs + CTA_PACKS - 1) / CTA_PACKS;
  return static_cast<int32_t>(launch_nvlink_cross_for_clique(
      reinterpret_cast<const uint4 *>(input), out, total_packs, ctas, element,
      out_element, peers, own, partner, cw, island, lane, stream));
}

extern "C" int32_t mistralrs_v100_island_ar_large_nvlink_launch(
    const void *input, void *out, int64_t bytes, int32_t element,
    int32_t out_element, const uint64_t *large_bases,
    uint64_t partner_large_base, const int32_t *cross_cum_weights,
    int32_t island, int32_t lane, cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  CrossWeights cw = {};
  if (input == nullptr || out == nullptr || bytes <= 0 ||
      bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 || island < 0 ||
      island >= NUM_ISLANDS || lane < 0 || lane >= MAX_CLIQUE ||
      partner_large_base == 0 || !parse_cross_weights(cross_cum_weights, &cw) ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  LargePeerBuffer *partner =
      reinterpret_cast<LargePeerBuffer *>(partner_large_base);
  return static_cast<int32_t>(launch_large_nvlink_for_clique(
      input, out, bytes, element, out_element, peers, own, partner, cw, island,
      lane, stream));
}

extern "C" int32_t mistralrs_v100_island_ar_large_nvlink_exchange_launch(
    int64_t stripe_bytes, int64_t stripe_off_bytes, uint64_t own_large_base,
    uint64_t partner_large_base, cudaStream_t stream) {
  if (stripe_bytes <= 0 || stripe_off_bytes < 0 ||
      stripe_bytes % PACK_BYTES != 0 || stripe_off_bytes % PACK_BYTES != 0 ||
      own_large_base == 0 || partner_large_base == 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int64_t stripe_packs_i64 = stripe_bytes / PACK_BYTES;
  const int64_t stripe_off_i64 = stripe_off_bytes / PACK_BYTES;
  if (stripe_off_i64 + stripe_packs_i64 > LARGE_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int stripe_packs = static_cast<int>(stripe_packs_i64);
  const int stripe_off = static_cast<int>(stripe_off_i64);
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_base);
  LargePeerBuffer *partner =
      reinterpret_cast<LargePeerBuffer *>(partner_large_base);
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  v100_island_large_cross_barrier_kernel<<<1, THREADS, 0, stream>>>(own,
                                                                    partner);
  v100_island_large_nvlink_exchange_kernel<<<blocks, LARGE_THREADS, 0,
                                             stream>>>(stripe_packs, stripe_off,
                                                       own, partner);
  v100_island_large_cross_barrier_kernel<<<1, THREADS, 0, stream>>>(own,
                                                                    partner);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_zc_launch(
    const void *input, void *out, int64_t bytes, int32_t element,
    int32_t out_element, int32_t use_int8, const uint64_t *island_bases,
    uint64_t zc_dev_ptr, int32_t island, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const uintptr_t out_align =
      (element == ELEMENT_F32 && out_element == ELEMENT_F16) ? sizeof(uint2)
                                                             : PACK_BYTES;
  if (bytes <= 0 || bytes > MAX_BYTES || bytes % PACK_BYTES != 0 ||
      island < 0 || island >= NUM_ISLANDS || lane < 0 || lane >= clique_size ||
      zc_dev_ptr == 0 ||
      reinterpret_cast<uintptr_t>(input) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out) % out_align != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  IslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (island_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<IslandPeerBuffer *>(island_bases[i]);
  }
  IslandPeerBuffer *own = peers.base[lane];
  ZcProxyBridge *zc = reinterpret_cast<ZcProxyBridge *>(zc_dev_ptr);
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int ctas = (total_packs + CTA_PACKS - 1) / CTA_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_zc_for_clique<4>(
        reinterpret_cast<const uint4 *>(input), out, total_packs, ctas, element,
        out_element, use_int8, peers, own, zc, island, lane, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_zc_for_clique<2>(
        reinterpret_cast<const uint4 *>(input), out, total_packs, ctas, element,
        out_element, use_int8, peers, own, zc, island, lane, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" void mistralrs_v100_island_ar_large_band_ptrs(
    void *own_large_buf, int32_t band_slot, uint64_t *local_out,
    uint64_t *remote_out, uint64_t *q_local_out) {
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_buf);
  const int slot = (band_slot != 0) ? 1 : 0;
  *local_out = reinterpret_cast<uint64_t>(
      own->stripe_local + slot * LARGE_HALF_STRIPE_PACKS);
  *remote_out = reinterpret_cast<uint64_t>(
      own->stripe_remote + slot * LARGE_HALF_STRIPE_PACKS);
  *q_local_out = reinterpret_cast<uint64_t>(
      own->stripe_q_local + slot * LARGE_HALF_STRIPE_Q_PACKS);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage1_band_launch(
    const void *in, int64_t bytes, int32_t band_slot, int32_t use_int8,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t slot_cap =
      (band_slot == 0)
          ? static_cast<int64_t>(LARGE_CHUNK_BYTES)
          : static_cast<int64_t>(LARGE_HALF_SCATTER_PACKS) * PACK_BYTES;
  if (bytes <= 0 || bytes > slot_cap || bytes % PACK_BYTES != 0 ||
      band_slot < 0 || band_slot > 1 || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage1_band_for_clique<4>(
        in, bytes, band_slot, use_int8, peers, own, lane, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage1_band_for_clique<2>(
        in, bytes, band_slot, use_int8, peers, own, lane, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_add_band_launch(
    int64_t bytes, int32_t band_slot, int32_t use_int8,
    const uint64_t *large_bases, int32_t island, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  const int64_t slot_cap =
      (band_slot == 0)
          ? static_cast<int64_t>(LARGE_CHUNK_BYTES)
          : static_cast<int64_t>(LARGE_HALF_SCATTER_PACKS) * PACK_BYTES;
  if (bytes <= 0 || bytes > slot_cap || bytes % PACK_BYTES != 0 ||
      band_slot < 0 || band_slot > 1 || island < 0 || island >= NUM_ISLANDS ||
      lane < 0 || lane >= clique_size) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargePeerBuffer *own =
      reinterpret_cast<LargePeerBuffer *>(large_bases[lane]);
  if (own == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_add_band_for_clique<4>(
        bytes, band_slot, use_int8, own, island, 2, 0, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_add_band_for_clique<2>(
        bytes, band_slot, use_int8, own, island, 2, 0, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_ag_band_launch(
    void *out, int64_t bytes, int32_t band_slot, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  const int64_t slot_cap =
      (band_slot == 0)
          ? static_cast<int64_t>(LARGE_CHUNK_BYTES)
          : static_cast<int64_t>(LARGE_HALF_SCATTER_PACKS) * PACK_BYTES;
  if (out == nullptr || bytes <= 0 || bytes > slot_cap ||
      bytes % PACK_BYTES != 0 || band_slot < 0 || band_slot > 1 || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + clique_size - 1) / clique_size;
  const int stripe_off = band_slot * LARGE_HALF_STRIPE_PACKS;
  const int ag_blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_large_ag_kernel<4, ELEMENT_F16, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, stripe_packs,
                                                  stripe_off, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_large_ag_kernel<2, ELEMENT_F16, ELEMENT_F16>
        <<<ag_blocks, LARGE_THREADS, 0, stream>>>(out, total_packs, stripe_packs,
                                                  stripe_off, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_2band_repack_rs_launch(
    void *out_rows, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    int32_t out_row_start, int32_t out_row_len, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  if (out_rows == nullptr || total_rows <= 0 || half_rows <= 0 ||
      half_rows >= total_rows || row_packs <= 0 || out_row_start < 0 ||
      out_row_len <= 0 || out_row_start + out_row_len > total_rows ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int b0_stripe_packs = (half_rows * row_packs + clique_size - 1) / clique_size;
  const int b1_stripe_packs =
      ((total_rows - half_rows) * row_packs + clique_size - 1) / clique_size;
  if (b0_stripe_packs > LARGE_HALF_STRIPE_PACKS ||
      b1_stripe_packs > LARGE_HALF_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2band_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, half_rows, row_packs,
                                               out_row_start, out_row_len,
                                               b0_stripe_packs, b1_stripe_packs,
                                               lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2band_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, half_rows, row_packs,
                                               out_row_start, out_row_len,
                                               b0_stripe_packs, b1_stripe_packs,
                                               lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_single_repack_rs_launch(
    void *out_rows, int32_t total_rows, int32_t row_packs,
    int32_t out_row_start, int32_t out_row_len, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  if (out_rows == nullptr || total_rows <= 0 || row_packs <= 0 ||
      out_row_start < 0 || out_row_len <= 0 ||
      out_row_start + out_row_len > total_rows || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int stripe_packs = (total_rows * row_packs + clique_size - 1) / clique_size;
  if (stripe_packs > LARGE_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_single_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, row_packs,
                                               out_row_start, out_row_len,
                                               stripe_packs, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_single_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, row_packs,
                                               out_row_start, out_row_len,
                                               stripe_packs, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_2band_ag_launch(
    void *out_full, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_2band_repack_rs_launch(
      out_full, total_rows, half_rows, row_packs, 0, total_rows, large_bases,
      lane, clique_size, stream);
}

extern "C" void mistralrs_v100_island_ar_large_4band_ptrs(
    void *own_large_buf, int32_t band_slot, uint64_t *local_out,
    uint64_t *remote_out, uint64_t *q_local_out) {
  LargePeerBuffer *own = reinterpret_cast<LargePeerBuffer *>(own_large_buf);
  const int slot = band_slot & 3;
  *local_out = reinterpret_cast<uint64_t>(
      own->stripe_local + slot * LARGE_QUARTER_STRIPE_PACKS);
  *remote_out = reinterpret_cast<uint64_t>(
      own->stripe_remote + slot * LARGE_QUARTER_STRIPE_PACKS);
  *q_local_out = reinterpret_cast<uint64_t>(
      own->stripe_q_local + slot * LARGE_QUARTER_STRIPE_Q_PACKS);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage1_4band_launch(
    const void *in, int64_t bytes, int32_t band_slot, int32_t use_int8,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t slot_cap =
      static_cast<int64_t>(LARGE_QUARTER_SCATTER_PACKS) * PACK_BYTES;
  if (bytes <= 0 || bytes > slot_cap || bytes % PACK_BYTES != 0 ||
      band_slot < 0 || band_slot > 3 || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int scatter_off = band_slot * LARGE_QUARTER_SCATTER_PACKS;
  const int stripe_off = band_slot * LARGE_QUARTER_STRIPE_PACKS;
  const int q_off = band_slot * LARGE_QUARTER_STRIPE_Q_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage1_slot_for_clique<4>(
        in, bytes, scatter_off, stripe_off, q_off, use_int8, peers, own, lane,
        stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage1_slot_for_clique<2>(
        in, bytes, scatter_off, stripe_off, q_off, use_int8, peers, own, lane,
        stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_add_4band_launch(
    int64_t bytes, int32_t band_slot, int32_t use_int8,
    const uint64_t *large_bases, int32_t island, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  const int64_t slot_cap =
      static_cast<int64_t>(LARGE_QUARTER_SCATTER_PACKS) * PACK_BYTES;
  if (bytes <= 0 || bytes > slot_cap || bytes % PACK_BYTES != 0 ||
      band_slot < 0 || band_slot > 3 || island < 0 || island >= NUM_ISLANDS ||
      lane < 0 || lane >= clique_size) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargePeerBuffer *own =
      reinterpret_cast<LargePeerBuffer *>(large_bases[lane]);
  if (own == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int stripe_off = band_slot * LARGE_QUARTER_STRIPE_PACKS;
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_add_slot_for_clique<4>(
        bytes, stripe_off, use_int8, own, island, 2, 0, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_add_slot_for_clique<2>(
        bytes, stripe_off, use_int8, own, island, 2, 0, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_col_repack_rs_launch(
    void *out_rows, int32_t total_rows, int32_t band_row_packs,
    int32_t out_row_start, int32_t out_row_len, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  if (out_rows == nullptr || total_rows <= 0 || band_row_packs <= 0 ||
      out_row_start < 0 || out_row_len <= 0 ||
      out_row_start + out_row_len > total_rows || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int band_stripe_packs =
      (total_rows * band_row_packs + clique_size - 1) / clique_size;
  if (band_stripe_packs > LARGE_QUARTER_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_out_packs = out_row_len * 4 * band_row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_col_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, band_row_packs,
                                               out_row_start, out_row_len,
                                               band_stripe_packs, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_col_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, band_row_packs,
                                               out_row_start, out_row_len,
                                               band_stripe_packs, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_col_ag_launch(
    void *out_full, int32_t total_rows, int32_t band_row_packs,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_4band_col_repack_rs_launch(
      out_full, total_rows, band_row_packs, 0, total_rows, large_bases, lane,
      clique_size, stream);
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_row_repack_rs_launch(
    void *out_rows, int32_t b0_rows, int32_t b1_rows, int32_t b2_rows,
    int32_t b3_rows, int32_t row_packs, int32_t out_row_start,
    int32_t out_row_len, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  const int total_rows = b0_rows + b1_rows + b2_rows + b3_rows;
  if (out_rows == nullptr || b0_rows <= 0 || b1_rows <= 0 || b2_rows <= 0 ||
      b3_rows <= 0 || row_packs <= 0 || out_row_start < 0 ||
      out_row_len <= 0 || out_row_start + out_row_len > total_rows ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int s0 = (b0_rows * row_packs + clique_size - 1) / clique_size;
  const int s1 = (b1_rows * row_packs + clique_size - 1) / clique_size;
  const int s2 = (b2_rows * row_packs + clique_size - 1) / clique_size;
  const int s3 = (b3_rows * row_packs + clique_size - 1) / clique_size;
  if (s0 > LARGE_QUARTER_STRIPE_PACKS || s1 > LARGE_QUARTER_STRIPE_PACKS ||
      s2 > LARGE_QUARTER_STRIPE_PACKS || s3 > LARGE_QUARTER_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int r1 = b0_rows;
  const int r2 = r1 + b1_rows;
  const int r3 = r2 + b2_rows;
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_row_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, row_packs, out_row_start, out_row_len, r1, r2, r3, s0, s1,
            s2, s3, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_row_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, row_packs, out_row_start, out_row_len, r1, r2, r3, s0, s1,
            s2, s3, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_row_ag_launch(
    void *out_full, int32_t b0_rows, int32_t b1_rows, int32_t b2_rows,
    int32_t b3_rows, int32_t row_packs, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_4band_row_repack_rs_launch(
      out_full, b0_rows, b1_rows, b2_rows, b3_rows, row_packs, 0,
      b0_rows + b1_rows + b2_rows + b3_rows, large_bases, lane, clique_size,
      stream);
}

extern "C" int32_t mistralrs_v100_island_ar_large_stage1_flex_launch(
    const void *in, int64_t bytes, int32_t scatter_off, int32_t stripe_off,
    int32_t q_off, int32_t use_int8, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      scatter_off < 0 || stripe_off < 0 || q_off < 0 || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + clique_size - 1) / clique_size;
  const int q_packs =
      ((stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
      INT8_SB_OUT_PACKS;
  if (scatter_off + total_packs > LARGE_SCATTER_PACKS ||
      stripe_off + stripe_packs > LARGE_STRIPE_PACKS ||
      (use_int8 != 0 && (stripe_off + q_packs > LARGE_STRIPE_PACKS ||
                         q_off + q_packs > LARGE_STRIPE_Q_PACKS))) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_stage1_slot_for_clique<4>(
        in, bytes, scatter_off, stripe_off, q_off, use_int8, peers, own, lane,
        stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_stage1_slot_for_clique<2>(
        in, bytes, scatter_off, stripe_off, q_off, use_int8, peers, own, lane,
        stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_add_flex_launch(
    int64_t bytes, int32_t stripe_off, int32_t use_int8,
    const uint64_t *large_bases, int32_t island, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  if (bytes <= 0 || bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 ||
      stripe_off < 0 || island < 0 || island >= NUM_ISLANDS || lane < 0 ||
      lane >= clique_size) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  const int stripe_packs = (total_packs + clique_size - 1) / clique_size;
  const int q_packs =
      ((stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
      INT8_SB_OUT_PACKS;
  if (stripe_off + stripe_packs > LARGE_STRIPE_PACKS ||
      (use_int8 != 0 && stripe_off + q_packs > LARGE_STRIPE_PACKS)) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargePeerBuffer *own =
      reinterpret_cast<LargePeerBuffer *>(large_bases[lane]);
  if (own == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_add_slot_for_clique<4>(
        bytes, stripe_off, use_int8, own, island, 2, 0, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_add_slot_for_clique<2>(
        bytes, stripe_off, use_int8, own, island, 2, 0, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_add_flex_scatter_launch(
    void *dst, int64_t bytes, int32_t stripe_off, int32_t band_row_packs,
    int32_t dst_row_packs, int32_t dst_col_off, int32_t use_int8,
    const uint64_t *large_bases, int32_t island, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  if (dst == nullptr || large_bases == nullptr || bytes <= 0 ||
      bytes > LARGE_CHUNK_BYTES || bytes % PACK_BYTES != 0 || stripe_off < 0 || band_row_packs <= 0 ||
      dst_row_packs < band_row_packs || dst_col_off < 0 ||
      dst_col_off + band_row_packs > dst_row_packs || island < 0 ||
      island >= NUM_ISLANDS || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(dst) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_packs = static_cast<int>(bytes / PACK_BYTES);
  if (total_packs % (clique_size * band_row_packs) != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int stripe_packs = total_packs / clique_size;
  const int q_packs =
      ((stripe_packs + INT8_SB_IN_PACKS - 1) / INT8_SB_IN_PACKS) *
      INT8_SB_OUT_PACKS;
  if (stripe_off + stripe_packs > LARGE_STRIPE_PACKS ||
      (use_int8 != 0 && stripe_off + q_packs > LARGE_STRIPE_PACKS)) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargePeerBuffer *own =
      reinterpret_cast<LargePeerBuffer *>(large_bases[lane]);
  if (own == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (clique_size == 4) {
    return static_cast<int32_t>(launch_large_add_slot_scatter_for_clique<4>(
        dst, bytes, stripe_off, band_row_packs, dst_row_packs, dst_col_off,
        use_int8, own, island, stream));
  }
  if (clique_size == 2) {
    return static_cast<int32_t>(launch_large_add_slot_scatter_for_clique<2>(
        dst, bytes, stripe_off, band_row_packs, dst_row_packs, dst_col_off,
        use_int8, own, island, stream));
  }
  return static_cast<int32_t>(cudaErrorInvalidValue);
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_col_flex_repack_rs_launch(
    void *out_rows, int32_t total_rows, const int32_t *band_row_packs,
    const int32_t *stripe_offs, int32_t out_row_start, int32_t out_row_len,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (out_rows == nullptr || band_row_packs == nullptr ||
      stripe_offs == nullptr || total_rows <= 0 || out_row_start < 0 ||
      out_row_len <= 0 || out_row_start + out_row_len > total_rows ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int c0 = band_row_packs[0];
  const int c1 = band_row_packs[1];
  const int c2 = band_row_packs[2];
  const int c3 = band_row_packs[3];
  const int off0 = stripe_offs[0];
  const int off1 = stripe_offs[1];
  const int off2 = stripe_offs[2];
  const int off3 = stripe_offs[3];
  if (c0 <= 0 || c1 <= 0 || c2 <= 0 || c3 <= 0 || off0 < 0 || off1 < 0 ||
      off2 < 0 || off3 < 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int s0 = (total_rows * c0 + clique_size - 1) / clique_size;
  const int s1 = (total_rows * c1 + clique_size - 1) / clique_size;
  const int s2 = (total_rows * c2 + clique_size - 1) / clique_size;
  const int s3 = (total_rows * c3 + clique_size - 1) / clique_size;
  if (off0 + s0 > LARGE_STRIPE_PACKS || off1 + s1 > LARGE_STRIPE_PACKS ||
      off2 + s2 > LARGE_STRIPE_PACKS || off3 + s3 > LARGE_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int full_row_packs = c0 + c1 + c2 + c3;
  const int total_out_packs = out_row_len * full_row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  // When every band's lane stripe aligns to this rank's exact row slice, all reads stay local.
  const bool local_only = (total_rows % clique_size == 0) &&
                          (out_row_len == total_rows / clique_size) &&
                          (out_row_start == lane * out_row_len);
  if (local_only) {
    v100_island_4band_col_flex_local_rs_kernel
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, c0, c1, c2, c3, off0, off1, off2, off3, out_row_len, own);
    return static_cast<int32_t>(cudaGetLastError());
  }
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_col_flex_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, c0, c1, c2, c3, s0, s1, s2, s3, off0, off1, off2, off3,
            out_row_start, out_row_len, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_col_flex_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, c0, c1, c2, c3, s0, s1, s2, s3, off0, off1, off2, off3,
            out_row_start, out_row_len, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_col_flex_ag_launch(
    void *out_full, int32_t total_rows, const int32_t *band_row_packs,
    const int32_t *stripe_offs, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_4band_col_flex_repack_rs_launch(
      out_full, total_rows, band_row_packs, stripe_offs, 0, total_rows,
      large_bases, lane, clique_size, stream);
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_row_flex_repack_rs_launch(
    void *out_rows, const int32_t *band_rows, const int32_t *stripe_offs,
    int32_t row_packs, int32_t out_row_start, int32_t out_row_len,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (out_rows == nullptr || band_rows == nullptr || stripe_offs == nullptr ||
      row_packs <= 0 || out_row_start < 0 || out_row_len <= 0 || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int b0 = band_rows[0];
  const int b1 = band_rows[1];
  const int b2 = band_rows[2];
  const int b3 = band_rows[3];
  const int off0 = stripe_offs[0];
  const int off1 = stripe_offs[1];
  const int off2 = stripe_offs[2];
  const int off3 = stripe_offs[3];
  const int total_rows = b0 + b1 + b2 + b3;
  if (b0 <= 0 || b1 <= 0 || b2 <= 0 || b3 <= 0 || off0 < 0 || off1 < 0 ||
      off2 < 0 || off3 < 0 || out_row_start + out_row_len > total_rows) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int s0 = (b0 * row_packs + clique_size - 1) / clique_size;
  const int s1 = (b1 * row_packs + clique_size - 1) / clique_size;
  const int s2 = (b2 * row_packs + clique_size - 1) / clique_size;
  const int s3 = (b3 * row_packs + clique_size - 1) / clique_size;
  if (off0 + s0 > LARGE_STRIPE_PACKS || off1 + s1 > LARGE_STRIPE_PACKS ||
      off2 + s2 > LARGE_STRIPE_PACKS || off3 + s3 > LARGE_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int r1 = b0;
  const int r2 = r1 + b1;
  const int r3 = r2 + b2;
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_row_flex_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, row_packs, out_row_start, out_row_len, r1, r2, r3, s0, s1,
            s2, s3, off0, off1, off2, off3, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_4band_row_flex_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, row_packs, out_row_start, out_row_len, r1, r2, r3, s0, s1,
            s2, s3, off0, off1, off2, off3, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_4band_row_flex_ag_launch(
    void *out_full, const int32_t *band_rows, const int32_t *stripe_offs,
    int32_t row_packs, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  if (band_rows == nullptr) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_rows =
      band_rows[0] + band_rows[1] + band_rows[2] + band_rows[3];
  return mistralrs_v100_island_ar_large_4band_row_flex_repack_rs_launch(
      out_full, band_rows, stripe_offs, row_packs, 0, total_rows, large_bases,
      lane, clique_size, stream);
}

extern "C" int32_t mistralrs_v100_island_ar_large_2half_2col_repack_rs_launch(
    void *out_rows, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    int32_t out_row_start, int32_t out_row_len, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  if (out_rows == nullptr || total_rows <= 0 || half_rows <= 0 ||
      half_rows >= total_rows || row_packs <= 0 || (row_packs & 1) != 0 ||
      out_row_start < 0 || out_row_len <= 0 ||
      out_row_start + out_row_len > total_rows || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int h0_stripe_packs =
      (half_rows * row_packs + clique_size - 1) / clique_size;
  const int h1_col_stripe_packs =
      ((total_rows - half_rows) * (row_packs / 2) + clique_size - 1) /
      clique_size;
  if (h0_stripe_packs > LARGE_HALF_STRIPE_PACKS ||
      h1_col_stripe_packs > LARGE_QUARTER_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2half_2col_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, half_rows, row_packs,
                                               out_row_start, out_row_len,
                                               h0_stripe_packs,
                                               h1_col_stripe_packs, lane,
                                               peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2half_2col_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(out_rows, half_rows, row_packs,
                                               out_row_start, out_row_len,
                                               h0_stripe_packs,
                                               h1_col_stripe_packs, lane,
                                               peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_2half_2col_ag_launch(
    void *out_full, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_2half_2col_repack_rs_launch(
      out_full, total_rows, half_rows, row_packs, 0, total_rows, large_bases,
      lane, clique_size, stream);
}

extern "C" int32_t mistralrs_v100_island_ar_large_2half_2col_flex_repack_rs_launch(
    void *out_rows, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    const int32_t *stripe_offs, int32_t out_row_start, int32_t out_row_len,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (out_rows == nullptr || stripe_offs == nullptr || total_rows <= 0 ||
      half_rows <= 0 || half_rows >= total_rows || row_packs <= 0 ||
      (row_packs & 1) != 0 || out_row_start < 0 || out_row_len <= 0 ||
      out_row_start + out_row_len > total_rows || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_rows) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int off0 = stripe_offs[0];
  const int off1 = stripe_offs[1];
  const int off2 = stripe_offs[2];
  const int off3 = stripe_offs[3];
  if (off0 < 0 || off1 < 0 || off2 < 0 || off3 < 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int half_col_packs = row_packs / 2;
  const int s_h0 = (half_rows * half_col_packs + clique_size - 1) / clique_size;
  const int s_h1 =
      ((total_rows - half_rows) * half_col_packs + clique_size - 1) /
      clique_size;
  if (off0 + s_h0 > LARGE_STRIPE_PACKS || off1 + s_h0 > LARGE_STRIPE_PACKS ||
      off2 + s_h1 > LARGE_STRIPE_PACKS || off3 + s_h1 > LARGE_STRIPE_PACKS) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_CLIQUE; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int total_out_packs = out_row_len * row_packs;
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (total_out_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2half_2col_flex_repack_rs_kernel<4>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, half_rows, row_packs, out_row_start, out_row_len, s_h0,
            s_h1, off0, off1, off2, off3, lane, peers);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_island_2half_2col_flex_repack_rs_kernel<2>
        <<<blocks, LARGE_THREADS, 0, stream>>>(
            out_rows, half_rows, row_packs, out_row_start, out_row_len, s_h0,
            s_h1, off0, off1, off2, off3, lane, peers);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_island_ar_large_2half_2col_flex_ag_launch(
    void *out_full, int32_t total_rows, int32_t half_rows, int32_t row_packs,
    const int32_t *stripe_offs, const uint64_t *large_bases, int32_t lane,
    int32_t clique_size, cudaStream_t stream) {
  return mistralrs_v100_island_ar_large_2half_2col_flex_repack_rs_launch(
      out_full, total_rows, half_rows, row_packs, stripe_offs, 0, total_rows,
      large_bases, lane, clique_size, stream);
}

extern "C" int32_t mistralrs_v100_p2p_rs_f16_launch(
    const void *in, void *out_stripe, int64_t total_bytes,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  if (in == nullptr || out_stripe == nullptr || total_bytes <= 0 ||
      total_bytes > LARGE_CHUNK_BYTES ||
      total_bytes % (static_cast<int64_t>(clique_size) * PACK_BYTES) != 0 ||
      lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out_stripe) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_LARGE_PEERS; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int total_packs = static_cast<int>(total_bytes / PACK_BYTES);
  const int stripe_packs = total_packs / clique_size;
  if (in != static_cast<const void *>(own->scatter_data)) {
    const cudaError_t cp = cudaMemcpyAsync(
        own->scatter_data, in, static_cast<size_t>(total_bytes),
        cudaMemcpyDeviceToDevice, stream);
    if (cp != cudaSuccess) {
      return static_cast<int32_t>(cp);
    }
  }
  const int blocks =
      min(LARGE_MAX_BLOCKS,
          max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  if (clique_size == 8) {
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_pull_sum_kernel<8><<<blocks, LARGE_THREADS, 0, stream>>>(
        total_packs, stripe_packs, peers,
        reinterpret_cast<uint4 *>(out_stripe), lane);
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_pull_sum_kernel<4><<<blocks, LARGE_THREADS, 0, stream>>>(
        total_packs, stripe_packs, peers,
        reinterpret_cast<uint4 *>(out_stripe), lane);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_pull_sum_kernel<2><<<blocks, LARGE_THREADS, 0, stream>>>(
        total_packs, stripe_packs, peers,
        reinterpret_cast<uint4 *>(out_stripe), lane);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_p2p_ag_f16_launch(
    const void *in_stripe, void *out_full, int64_t local_bytes,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t max_local =
      static_cast<int64_t>(LARGE_STRIPE_PACKS) * PACK_BYTES;
  if (in_stripe == nullptr || out_full == nullptr || large_bases == nullptr ||
      local_bytes <= 0 || local_bytes > max_local ||
      local_bytes * clique_size > LARGE_CHUNK_BYTES ||
      local_bytes % PACK_BYTES != 0 || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in_stripe) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out_full) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_LARGE_PEERS; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const size_t nbytes = static_cast<size_t>(local_bytes);
  const int stripe_packs = static_cast<int>(local_bytes / PACK_BYTES);
  if (in_stripe != static_cast<const void *>(own->stripe_local)) {
    const cudaError_t cp = cudaMemcpyAsync(own->stripe_local, in_stripe, nbytes,
                                           cudaMemcpyDeviceToDevice, stream);
    if (cp != cudaSuccess) {
      return static_cast<int32_t>(cp);
    }
  }
  const int per_peer = min(
      LARGE_MAX_BLOCKS / clique_size,
      max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  const int ag_blocks = per_peer * clique_size;
  if (clique_size == 8) {
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<8><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<4><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<2><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_p2p_ag_f16_in_place_launch(
    void *out_full, int64_t local_bytes, const uint64_t *large_bases,
    int32_t lane, int32_t clique_size, cudaStream_t stream) {
  const int64_t max_local =
      static_cast<int64_t>(LARGE_STRIPE_PACKS) * PACK_BYTES;
  if (out_full == nullptr || large_bases == nullptr || local_bytes <= 0 ||
      local_bytes > max_local || local_bytes * clique_size > LARGE_CHUNK_BYTES ||
      local_bytes % PACK_BYTES != 0 || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_full) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_LARGE_PEERS; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int stripe_packs = static_cast<int>(local_bytes / PACK_BYTES);
  const int per_peer = min(
      LARGE_MAX_BLOCKS / clique_size,
      max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  const int ag_blocks = per_peer * clique_size;
  if (clique_size == 8) {
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<8><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<4><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<2><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, 0, peers, reinterpret_cast<uint4 *>(out_full), lane);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

// Alternating 16 MiB halves of stripe_local eliminate the post-AG exit barrier.
extern "C" int32_t mistralrs_v100_p2p_ag_f16_in_place_slot_launch(
    void *out_full, int64_t local_bytes, int32_t slot,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t max_local =
      static_cast<int64_t>(LARGE_HALF_STRIPE_PACKS) * PACK_BYTES;
  if (out_full == nullptr || large_bases == nullptr || local_bytes <= 0 ||
      local_bytes > max_local || local_bytes * clique_size > LARGE_CHUNK_BYTES ||
      local_bytes % PACK_BYTES != 0 || (slot != 0 && slot != 1) || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(out_full) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_LARGE_PEERS; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  const int stripe_packs = static_cast<int>(local_bytes / PACK_BYTES);
  const int stripe_off = slot * LARGE_HALF_STRIPE_PACKS;
  const int per_peer = min(
      LARGE_MAX_BLOCKS / clique_size,
      max(1, (stripe_packs + LARGE_THREADS - 1) / LARGE_THREADS));
  const int ag_blocks = per_peer * clique_size;
  if (clique_size == 8) {
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<8><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, stripe_off, peers, reinterpret_cast<uint4 *>(out_full),
        lane);
  } else if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<4><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, stripe_off, peers, reinterpret_cast<uint4 *>(out_full),
        lane);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 1);
    v100_p2p_ag_rotated_kernel<2><<<ag_blocks, LARGE_THREADS, 0, stream>>>(
        stripe_packs, stripe_off, peers, reinterpret_cast<uint4 *>(out_full),
        lane);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_p2p_ag_f16_slot_launch(
    const void *in_stripe, void *out_full, int64_t local_bytes, int32_t slot,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t max_local =
      static_cast<int64_t>(LARGE_HALF_STRIPE_PACKS) * PACK_BYTES;
  if (in_stripe == nullptr || out_full == nullptr || large_bases == nullptr ||
      local_bytes <= 0 || local_bytes > max_local ||
      local_bytes * clique_size > LARGE_CHUNK_BYTES ||
      local_bytes % PACK_BYTES != 0 || (slot != 0 && slot != 1) || lane < 0 ||
      lane >= clique_size ||
      reinterpret_cast<uintptr_t>(in_stripe) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(out_full) % PACK_BYTES != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (large_bases[lane] == 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargePeerBuffer *own =
      reinterpret_cast<LargePeerBuffer *>(large_bases[lane]);
  const int stripe_off = slot * LARGE_HALF_STRIPE_PACKS;
  uint4 *dst_slot = own->stripe_local + stripe_off;
  if (in_stripe != static_cast<const void *>(dst_slot)) {
    const cudaError_t cp =
        cudaMemcpyAsync(dst_slot, in_stripe, static_cast<size_t>(local_bytes),
                        cudaMemcpyDeviceToDevice, stream);
    if (cp != cudaSuccess) {
      return static_cast<int32_t>(cp);
    }
  }
  return mistralrs_v100_p2p_ag_f16_in_place_slot_launch(
      out_full, local_bytes, slot, large_bases, lane, clique_size, stream);
}

extern "C" int32_t mistralrs_v100_p2p_rs_hc_combine_norm_f16_launch(
    const void *partial_out, const void *res, const void *inject, void *res_out,
    const float *next_weight, void *xn_out, int32_t total_tokens,
    int32_t row_start, int32_t row_len, int32_t hc, int32_t hidden, float eps,
    const uint64_t *large_bases, int32_t lane, int32_t clique_size,
    cudaStream_t stream) {
  const int64_t total_bytes =
      static_cast<int64_t>(total_tokens) * hidden * sizeof(__half);
  if (partial_out == nullptr || res == nullptr || inject == nullptr ||
      res_out == nullptr || total_tokens <= 0 || row_start < 0 ||
      row_len <= 0 || row_start + row_len > total_tokens || hc < 1 ||
      hc > P2P_HC_MAX_STREAMS || hidden <= 0 || hidden > P2P_HC_MAX_HIDDEN ||
      hidden % (32 * P2P_HC_HALVES_PER_PACK) != 0 ||
      total_bytes > LARGE_CHUNK_BYTES || lane < 0 || lane >= clique_size ||
      reinterpret_cast<uintptr_t>(partial_out) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(res) % PACK_BYTES != 0 ||
      reinterpret_cast<uintptr_t>(res_out) % PACK_BYTES != 0 ||
      (next_weight != nullptr &&
       (xn_out == nullptr ||
        reinterpret_cast<uintptr_t>(next_weight) % PACK_BYTES != 0 ||
        reinterpret_cast<uintptr_t>(xn_out) % PACK_BYTES != 0))) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  LargeIslandBases peers = {};
  for (int i = 0; i < clique_size && i < MAX_LARGE_PEERS; ++i) {
    if (large_bases[i] == 0) {
      return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    peers.base[i] = reinterpret_cast<LargePeerBuffer *>(large_bases[i]);
  }
  LargePeerBuffer *own = peers.base[lane];
  if (partial_out != static_cast<const void *>(own->scatter_data)) {
    const cudaError_t cp = cudaMemcpyAsync(
        own->scatter_data, partial_out, static_cast<size_t>(total_bytes),
        cudaMemcpyDeviceToDevice, stream);
    if (cp != cudaSuccess) {
      return static_cast<int32_t>(cp);
    }
  }
  const int threads = hidden / P2P_HC_HALVES_PER_PACK;
  if (clique_size == 8) {
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_hc_combine_norm_kernel<8><<<row_len, threads, 0, stream>>>(
        static_cast<const __half *>(res), static_cast<const __half *>(inject),
        static_cast<__half *>(res_out), next_weight, static_cast<__half *>(xn_out),
        row_start, hc, hidden, eps, peers, lane);
    v100_island_large_barrier_kernel<8><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else if (clique_size == 4) {
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_hc_combine_norm_kernel<4><<<row_len, threads, 0, stream>>>(
        static_cast<const __half *>(res), static_cast<const __half *>(inject),
        static_cast<__half *>(res_out), next_weight, static_cast<__half *>(xn_out),
        row_start, hc, hidden, eps, peers, lane);
    v100_island_large_barrier_kernel<4><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else if (clique_size == 2) {
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 0);
    v100_p2p_rs_hc_combine_norm_kernel<2><<<row_len, threads, 0, stream>>>(
        static_cast<const __half *>(res), static_cast<const __half *>(inject),
        static_cast<__half *>(res_out), next_weight, static_cast<__half *>(xn_out),
        row_start, hc, hidden, eps, peers, lane);
    v100_island_large_barrier_kernel<2><<<1, THREADS, 0, stream>>>(peers, own, 0);
  } else {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}
