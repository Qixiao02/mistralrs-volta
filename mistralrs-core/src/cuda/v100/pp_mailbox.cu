// Cross-process mailbox between pipeline stages: the sender writes a payload into the receiver's device memory and
// then publishes a sequence number; the receiver spins on that number and copies the payload out. Mirrors
// `MailboxHeader` and `MailboxLayout` in `pipeline_parallel/handoff.rs`.
// The Rust side is `v100/pp_mailbox.rs`.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace pp {

constexpr int kHeaderBytes = 128;
constexpr int kStatusBytes = 64;
constexpr int kMaxFields = 4;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 64;
constexpr int kUnitsPerThread = 4;
constexpr uint32_t kPollSleepNs = 100;

enum StatusCode : uint32_t { kOk = 0, kTimeout = 1, kAhead = 2, kRowsMismatch = 3, kFieldsMismatch = 4 };

struct Header {
  uint64_t seq;
  uint32_t rows;
  uint32_t fields;
  uint64_t bytes;
};

struct Status {
  uint32_t code;
  uint32_t rows;
  uint64_t observed_seq;
  uint64_t waited_ns;
};

static_assert(sizeof(Header) <= kHeaderBytes, "header must fit its slot header");
static_assert(sizeof(Status) <= kStatusBytes, "status must fit its slot status");

// Pointers and 16-byte unit offsets of up to NF fields; indexed only with unrolled constants.
template <int NF>
struct Fields {
  const void* ptr[NF];
  uint32_t unit_begin[NF];
};

__device__ __forceinline__ uint64_t global_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t load_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_release_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

template <int NF>
__device__ __forceinline__ void field_of(const Fields<NF>& fields, uint32_t unit, const void*& base, uint32_t& local) {
  base = fields.ptr[0];
  local = unit - fields.unit_begin[0];
#pragma unroll
  for (int f = 1; f < NF; ++f) {
    if (unit >= fields.unit_begin[f]) {
      base = fields.ptr[f];
      local = unit - fields.unit_begin[f];
    }
  }
}

// Copies the fields into the remote payload, then the last block to finish publishes the header.
template <int NF>
__global__ void __launch_bounds__(kThreads)
    send_kernel(Fields<NF> src, uint32_t total_units, uint4* remote_payload, Header* remote_header,
                uint32_t* done, uint64_t seq, uint32_t rows, uint64_t bytes) {
  for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < total_units; u += gridDim.x * blockDim.x) {
    const void* base;
    uint32_t local;
    field_of<NF>(src, u, base, local);
    remote_payload[u] = __ldg(reinterpret_cast<const uint4*>(base) + local);
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(done, 1u) == gridDim.x - 1) {
    *done = 0;
    remote_header->rows = rows;
    remote_header->fields = NF;
    remote_header->bytes = bytes;
    __threadfence_system();
    store_release_sys(&remote_header->seq, seq);
  }
}

// Publishes a header after a copy engine already moved the payload on this stream.
__global__ void post_kernel(Header* remote_header, uint64_t seq, uint32_t rows, uint32_t fields, uint64_t bytes) {
  remote_header->rows = rows;
  remote_header->fields = fields;
  remote_header->bytes = bytes;
  __threadfence_system();
  store_release_sys(&remote_header->seq, seq);
}

__global__ void wait_header_kernel(Header* header, uint64_t expected_seq, uint32_t rows, uint32_t expected_fields,
                                   uint64_t timeout_ns, Status* status) {
  const uint64_t begin = global_timer_ns();
  uint64_t seq;
  uint32_t code = kOk;
  for (;;) {
    seq = load_acquire_sys(&header->seq);
    if (seq == expected_seq) break;
    if (seq > expected_seq) {
      code = kAhead;
      break;
    }
    if (global_timer_ns() - begin > timeout_ns) {
      code = kTimeout;
      break;
    }
    __nanosleep(kPollSleepNs);
  }
  const uint32_t seen_rows = *reinterpret_cast<volatile uint32_t*>(&header->rows);
  const uint32_t seen_fields = *reinterpret_cast<volatile uint32_t*>(&header->fields);
  if (code == kOk && seen_rows != rows) code = kRowsMismatch;
  if (code == kOk && seen_fields != expected_fields) code = kFieldsMismatch;
  status->code = code;
  status->rows = seen_rows;
  status->observed_seq = seq;
  status->waited_ns = global_timer_ns() - begin;
  __threadfence();
}

// Waits for `expected_seq` in the local header, then copies the payload out to the field tensors.
template <int NF>
__global__ void __launch_bounds__(kThreads)
    recv_kernel(Fields<NF> dst, uint32_t total_units, const uint4* payload, Header* header, uint64_t expected_seq,
                uint32_t rows, uint64_t timeout_ns, Status* status) {
  __shared__ uint32_t verdict;
  if (threadIdx.x == 0) {
    const uint64_t begin = global_timer_ns();
    uint64_t seq;
    uint32_t code = kOk;
    for (;;) {
      seq = load_acquire_sys(&header->seq);
      if (seq == expected_seq) break;
      if (seq > expected_seq) {
        code = kAhead;
        break;
      }
      if (global_timer_ns() - begin > timeout_ns) {
        code = kTimeout;
        break;
      }
      __nanosleep(kPollSleepNs);
    }
    const uint32_t seen_rows = *reinterpret_cast<volatile uint32_t*>(&header->rows);
    const uint32_t seen_fields = *reinterpret_cast<volatile uint32_t*>(&header->fields);
    if (code == kOk && seen_rows != rows) code = kRowsMismatch;
    if (code == kOk && seen_fields != NF) code = kFieldsMismatch;
    verdict = code;
    if (blockIdx.x == 0) {
      status->code = code;
      status->rows = seen_rows;
      status->observed_seq = seq;
      status->waited_ns = global_timer_ns() - begin;
    }
  }
  __syncthreads();
  if (verdict != kOk) return;
  __threadfence();
  for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < total_units; u += gridDim.x * blockDim.x) {
    const void* base;
    uint32_t local;
    field_of<NF>(dst, u, base, local);
    reinterpret_cast<uint4*>(const_cast<void*>(base))[local] = __ldcg(payload + u);
  }
}

inline int blocks_for(uint32_t total_units) {
  const uint32_t per_block = kThreads * kUnitsPerThread;
  const uint32_t blocks = (total_units + per_block - 1) / per_block;
  return static_cast<int>(blocks == 0 ? 1 : (blocks > kMaxBlocks ? kMaxBlocks : blocks));
}

}  // namespace pp

namespace {

constexpr uint32_t kUnitBytes = 16;

template <int NF>
cudaError_t launch_send(const void* const* src, const uint32_t* bytes, uint4* remote_payload,
                        pp::Header* remote_header, uint32_t* done, uint64_t seq, uint32_t rows,
                        uint64_t total_bytes, cudaStream_t stream) {
  pp::Fields<NF> fields;
  uint32_t begin = 0;
  for (int f = 0; f < NF; ++f) {
    fields.ptr[f] = src[f];
    fields.unit_begin[f] = begin;
    begin += bytes[f] / kUnitBytes;
  }
  pp::send_kernel<NF><<<pp::blocks_for(begin), pp::kThreads, 0, stream>>>(
      fields, begin, remote_payload, remote_header, done, seq, rows, total_bytes);
  return cudaGetLastError();
}

template <int NF>
cudaError_t launch_recv(void* const* dst, const uint32_t* bytes, const uint4* payload, pp::Header* header,
                        uint64_t expected_seq, uint32_t rows, uint64_t timeout_ns, pp::Status* status,
                        cudaStream_t stream) {
  pp::Fields<NF> fields;
  uint32_t begin = 0;
  for (int f = 0; f < NF; ++f) {
    fields.ptr[f] = dst[f];
    fields.unit_begin[f] = begin;
    begin += bytes[f] / kUnitBytes;
  }
  pp::recv_kernel<NF><<<pp::blocks_for(begin), pp::kThreads, 0, stream>>>(
      fields, begin, payload, header, expected_seq, rows, timeout_ns, status);
  return cudaGetLastError();
}

uint64_t total_bytes_of(const uint32_t* bytes, int nfields) {
  uint64_t total = 0;
  for (int f = 0; f < nfields; ++f) total += bytes[f];
  return total;
}

constexpr int kStreams = 4;
constexpr int kHidden = 4096;
constexpr int kStreamFloats = kStreams * kHidden;
constexpr int kStreamWords = kHidden / 2;
constexpr int kPackedStreamWords = kStreams * kStreamWords;
constexpr int kScaleWords = kStreams;
constexpr int kBaseRowWords = kPackedStreamWords + kScaleWords;
constexpr int kTapRowWords = kHidden / 2;
constexpr int kMaxTaps = 4;
constexpr int kCodecThreads = 256;
constexpr int kCodecWarps = kCodecThreads / 32;
constexpr int kItemsPerThread = (kHidden / 4) / kCodecThreads;
constexpr int kExpOffset = 14;
constexpr int kMinPow2Exp = -126;
constexpr int kMaxPow2Exp = 126;

struct TapInPtrs {
  const __half* ptr[kMaxTaps];
};

struct TapOutPtrs {
  __half* ptr[kMaxTaps];
};

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
  }
  return v;
}

// Exact power-of-two scale shifts only the IEEE-754 exponent, keeping zero mantissa error prior to FP16 rounding.
__device__ __forceinline__ void compute_pow2_scale(float max_abs, float& scale, float& inv_scale) {
  if (max_abs > 0.0f && isfinite(max_abs)) {
    int exp = ilogbf(max_abs) - kExpOffset;
    exp = exp < kMinPow2Exp ? kMinPow2Exp : (exp > kMaxPow2Exp ? kMaxPow2Exp : exp);
    scale = ldexpf(1.0f, exp);
    inv_scale = ldexpf(1.0f, -exp);
  } else {
    scale = 1.0f;
    inv_scale = 1.0f;
  }
}

__global__ void __launch_bounds__(kCodecThreads)
    glm5_pp_pack_scaled_f16(const float* __restrict__ streams_f32, TapInPtrs taps_in, uint32_t* __restrict__ packed_out,
                            int total_rows, int row_start, int front_taps) {
  const int out_r = static_cast<int>(blockIdx.x);
  const int src_r = row_start + out_r;
  const int plane = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row_words = static_cast<size_t>(kBaseRowWords + front_taps * kTapRowWords);
  uint32_t* row_out = packed_out + static_cast<size_t>(out_r) * row_words;

  if (plane < kStreams) {
    const int s = plane;
    uint2* stream_out = reinterpret_cast<uint2*>(row_out + s * kStreamWords);
    if (src_r >= total_rows) {
      const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
      for (int k = 0; k < kItemsPerThread; ++k) {
        stream_out[tid + k * kCodecThreads] = zero2;
      }
      if (tid == 0) {
        reinterpret_cast<float*>(row_out + kPackedStreamWords)[s] = 1.0f;
      }
      return;
    }

    const float4* stream_in =
        reinterpret_cast<const float4*>(streams_f32 + (static_cast<size_t>(src_r) * kStreams + s) * kHidden);
    float4 vals[kItemsPerThread];
    float local_max = 0.0f;
#pragma unroll
    for (int k = 0; k < kItemsPerThread; ++k) {
      const float4 v = __ldg(stream_in + tid + k * kCodecThreads);
      vals[k] = v;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }

    __shared__ float warp_max[kCodecWarps];
    __shared__ float s_inv_scale;
    const float wmax = warp_reduce_max(local_max);
    if ((tid & 31) == 0) {
      warp_max[tid >> 5] = wmax;
    }
    __syncthreads();
    if (tid < 32) {
      float bmax = (tid < kCodecWarps) ? warp_max[tid] : 0.0f;
      bmax = warp_reduce_max(bmax);
      if (tid == 0) {
        float scale, inv_scale;
        compute_pow2_scale(bmax, scale, inv_scale);
        s_inv_scale = inv_scale;
        reinterpret_cast<float*>(row_out + kPackedStreamWords)[s] = scale;
      }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
#pragma unroll
    for (int k = 0; k < kItemsPerThread; ++k) {
      const float4 v = vals[k];
      const __half2 h0 = __floats2half2_rn(v.x * inv_scale, v.y * inv_scale);
      const __half2 h1 = __floats2half2_rn(v.z * inv_scale, v.w * inv_scale);
      uint2 packed;
      memcpy(&packed.x, &h0, sizeof(uint32_t));
      memcpy(&packed.y, &h1, sizeof(uint32_t));
      stream_out[tid + k * kCodecThreads] = packed;
    }
  } else {
    const int t = plane - kStreams;
    uint4* tap_out = reinterpret_cast<uint4*>(row_out + kBaseRowWords + t * kTapRowWords);
    const __half* tap_base = taps_in.ptr[t];
    if (src_r < total_rows && tap_base != nullptr) {
      const uint4* tap_in = reinterpret_cast<const uint4*>(tap_base + static_cast<size_t>(src_r) * kHidden);
      tap_out[tid] = __ldg(tap_in + tid);
      tap_out[tid + kCodecThreads] = __ldg(tap_in + tid + kCodecThreads);
    } else {
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      tap_out[tid] = zero4;
      tap_out[tid + kCodecThreads] = zero4;
    }
  }
}

__global__ void __launch_bounds__(kCodecThreads)
    glm5_pp_unpack_scaled_f16(const uint32_t* __restrict__ packed_in, float* __restrict__ streams_out,
                              TapOutPtrs taps_out, int front_taps) {
  const int row = static_cast<int>(blockIdx.x);
  const int plane = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row_words = static_cast<size_t>(kBaseRowWords + front_taps * kTapRowWords);
  const uint32_t* row_in = packed_in + static_cast<size_t>(row) * row_words;

  if (plane < kStreams) {
    const int s = plane;
    const float scale = __ldg(reinterpret_cast<const float*>(row_in + kPackedStreamWords) + s);
    const uint2* stream_in = reinterpret_cast<const uint2*>(row_in + s * kStreamWords);
    float4* stream_out =
        reinterpret_cast<float4*>(streams_out + (static_cast<size_t>(row) * kStreams + s) * kHidden);
#pragma unroll
    for (int k = 0; k < kItemsPerThread; ++k) {
      const uint2 packed = __ldg(stream_in + tid + k * kCodecThreads);
      __half2 h0, h1;
      memcpy(&h0, &packed.x, sizeof(uint32_t));
      memcpy(&h1, &packed.y, sizeof(uint32_t));
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      stream_out[tid + k * kCodecThreads] =
          make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
    }
  } else {
    const int t = plane - kStreams;
    __half* tap_base = taps_out.ptr[t];
    if (tap_base != nullptr) {
      const uint4* tap_in = reinterpret_cast<const uint4*>(row_in + kBaseRowWords + t * kTapRowWords);
      uint4* tap_out = reinterpret_cast<uint4*>(tap_base + static_cast<size_t>(row) * kHidden);
      tap_out[tid] = __ldg(tap_in + tid);
      tap_out[tid + kCodecThreads] = __ldg(tap_in + tid + kCodecThreads);
    }
  }
}

__global__ void __launch_bounds__(kCodecThreads)
    glm5_pp_unpack_f32_tapped(const float* __restrict__ packed_in, float* __restrict__ streams_out,
                              TapOutPtrs taps_out, int front_taps) {
  const int row = static_cast<int>(blockIdx.x);
  const int plane = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row_floats = static_cast<size_t>(kStreamFloats + front_taps * kHidden);
  const float* row_in = packed_in + static_cast<size_t>(row) * row_floats;

  if (plane < kStreams) {
    const int s = plane;
    const float4* stream_in = reinterpret_cast<const float4*>(row_in + s * kHidden);
    float4* stream_out =
        reinterpret_cast<float4*>(streams_out + (static_cast<size_t>(row) * kStreams + s) * kHidden);
#pragma unroll
    for (int k = 0; k < kItemsPerThread; ++k) {
      stream_out[tid + k * kCodecThreads] = __ldg(stream_in + tid + k * kCodecThreads);
    }
  } else {
    const int t = plane - kStreams;
    __half* tap_base = taps_out.ptr[t];
    if (tap_base != nullptr) {
      const float4* tap_in = reinterpret_cast<const float4*>(row_in + kStreamFloats + t * kHidden);
      uint2* tap_out = reinterpret_cast<uint2*>(tap_base + static_cast<size_t>(row) * kHidden);
#pragma unroll
      for (int k = 0; k < kItemsPerThread; ++k) {
        const float4 v = __ldg(tap_in + tid + k * kCodecThreads);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 packed;
        memcpy(&packed.x, &h0, sizeof(uint32_t));
        memcpy(&packed.y, &h1, sizeof(uint32_t));
        tap_out[tid + k * kCodecThreads] = packed;
      }
    }
  }
}

}  // namespace

extern "C" {

struct Glm5PpPackDesc {
  const float* streams_f32;
  const void* tap_in[4];
  uint32_t* packed_out;
  int32_t total_rows;
  int32_t row_start;
  int32_t out_rows;
  int32_t front_taps;
};

struct Glm5PpUnpackDesc {
  const uint32_t* packed_in;
  float* streams_out;
  void* tap_out[4];
  int32_t rows;
  int32_t front_taps;
  int32_t emit_taps;
  int32_t pad;
};

struct PpSlotWaitDesc {
  void* local_slot;
  void* status;
  uint64_t expected_seq;
  uint64_t timeout_ns;
  uint32_t rows;
  uint32_t fields;
};

int mistralrs_v100_pp_handle_bytes() { return static_cast<int>(sizeof(cudaIpcMemHandle_t)); }

int mistralrs_v100_pp_header_bytes() { return pp::kHeaderBytes; }

int mistralrs_v100_pp_max_fields() { return pp::kMaxFields; }

int mistralrs_v100_pp_can_access_peer(int device, int peer, int* can) {
  return static_cast<int>(cudaDeviceCanAccessPeer(can, device, peer));
}

// Zeroed device memory that another process can open through `handle`.
int mistralrs_v100_pp_alloc(uint64_t bytes, void** buffer, void* handle) {
  cudaError_t err = cudaMalloc(buffer, bytes);
  if (err != cudaSuccess) return static_cast<int>(err);
  if ((err = cudaMemset(*buffer, 0, bytes)) != cudaSuccess ||
      (err = cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle), *buffer)) != cudaSuccess) {
    cudaFree(*buffer);
    *buffer = nullptr;
  }
  return static_cast<int>(err);
}

int mistralrs_v100_pp_alloc_local(uint64_t bytes, void** buffer) {
  cudaError_t err = cudaMalloc(buffer, bytes);
  if (err != cudaSuccess) return static_cast<int>(err);
  err = cudaMemset(*buffer, 0, bytes);
  if (err != cudaSuccess) {
    cudaFree(*buffer);
    *buffer = nullptr;
  }
  return static_cast<int>(err);
}

int mistralrs_v100_pp_free(void* buffer) { return static_cast<int>(cudaFree(buffer)); }

int mistralrs_v100_pp_open(const void* handle, void** buffer) {
  cudaIpcMemHandle_t h;
  memcpy(&h, handle, sizeof(h));
  return static_cast<int>(cudaIpcOpenMemHandle(buffer, h, cudaIpcMemLazyEnablePeerAccess));
}

int mistralrs_v100_pp_close(void* buffer) { return static_cast<int>(cudaIpcCloseMemHandle(buffer)); }

// Copies `nfields` tensors into the remote slot with one kernel, then publishes `seq`.
int mistralrs_v100_pp_send(const void* const* src, const uint32_t* bytes, int nfields, void* remote_slot,
                           uint32_t* done, uint64_t seq, uint32_t rows, cudaStream_t stream) {
  auto* header = static_cast<pp::Header*>(remote_slot);
  auto* payload = reinterpret_cast<uint4*>(static_cast<char*>(remote_slot) + pp::kHeaderBytes);
  const uint64_t total = total_bytes_of(bytes, nfields);
  switch (nfields) {
    case 1: return launch_send<1>(src, bytes, payload, header, done, seq, rows, total, stream);
    case 2: return launch_send<2>(src, bytes, payload, header, done, seq, rows, total, stream);
    case 3: return launch_send<3>(src, bytes, payload, header, done, seq, rows, total, stream);
    case 4: return launch_send<4>(src, bytes, payload, header, done, seq, rows, total, stream);
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

// Same protocol with the copy engine moving the payload, for transports where it beats SM stores.
int mistralrs_v100_pp_send_dma(const void* const* src, const uint32_t* bytes, int nfields, void* remote_slot,
                               uint64_t seq, uint32_t rows, cudaStream_t stream) {
  if (nfields < 1 || nfields > pp::kMaxFields) return static_cast<int>(cudaErrorInvalidValue);
  char* payload = static_cast<char*>(remote_slot) + pp::kHeaderBytes;
  uint64_t offset = 0;
  for (int f = 0; f < nfields; ++f) {
    cudaError_t err = cudaMemcpyAsync(payload + offset, src[f], bytes[f], cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    offset += bytes[f];
  }
  pp::post_kernel<<<1, 1, 0, stream>>>(static_cast<pp::Header*>(remote_slot), seq, rows,
                                       static_cast<uint32_t>(nfields), offset);
  return static_cast<int>(cudaGetLastError());
}

// Waits on the local slot for `expected_seq` and fills the field tensors; failures land in `status`.
int mistralrs_v100_pp_recv(void* const* dst, const uint32_t* bytes, int nfields, void* local_slot, void* status,
                           uint64_t expected_seq, uint32_t rows, uint64_t timeout_ns, cudaStream_t stream) {
  auto* header = static_cast<pp::Header*>(local_slot);
  auto* payload = reinterpret_cast<const uint4*>(static_cast<char*>(local_slot) + pp::kHeaderBytes);
  auto* st = static_cast<pp::Status*>(status);
  switch (nfields) {
    case 1: return launch_recv<1>(dst, bytes, payload, header, expected_seq, rows, timeout_ns, st, stream);
    case 2: return launch_recv<2>(dst, bytes, payload, header, expected_seq, rows, timeout_ns, st, stream);
    case 3: return launch_recv<3>(dst, bytes, payload, header, expected_seq, rows, timeout_ns, st, stream);
    case 4: return launch_recv<4>(dst, bytes, payload, header, expected_seq, rows, timeout_ns, st, stream);
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

// Blocks until the stream reaches the status read, then reports what the wait kernel saw.
int mistralrs_v100_pp_read_status(const void* status, cudaStream_t stream, uint32_t* code, uint32_t* rows,
                                  uint64_t* observed_seq, uint64_t* waited_ns) {
  pp::Status host;
  cudaError_t err = cudaMemcpyAsync(&host, status, sizeof(host), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return static_cast<int>(err);
  *code = host.code;
  *rows = host.rows;
  *observed_seq = host.observed_seq;
  *waited_ns = host.waited_ns;
  return 0;
}

int mistralrs_v100_pp_post_header(void* remote_slot, uint64_t seq, uint32_t rows, uint32_t fields, uint64_t bytes,
                                  cudaStream_t stream) {
  pp::post_kernel<<<1, 1, 0, stream>>>(static_cast<pp::Header*>(remote_slot), seq, rows, fields, bytes);
  return static_cast<int>(cudaGetLastError());
}

int mistralrs_v100_pp_wait_slot(const PpSlotWaitDesc* desc, cudaStream_t stream) {
  if (desc == nullptr) return static_cast<int>(cudaErrorInvalidValue);
  pp::wait_header_kernel<<<1, 1, 0, stream>>>(static_cast<pp::Header*>(desc->local_slot), desc->expected_seq,
                                              desc->rows, desc->fields, desc->timeout_ns,
                                              static_cast<pp::Status*>(desc->status));
  return static_cast<int>(cudaGetLastError());
}

int mistralrs_v100_glm5_pp_pack_scaled_f16(const Glm5PpPackDesc* desc, cudaStream_t stream) {
  if (desc == nullptr || desc->front_taps < 0 || desc->front_taps > kMaxTaps || desc->out_rows < 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (desc->out_rows == 0) return 0;
  TapInPtrs taps_in{};
  for (int t = 0; t < desc->front_taps; ++t) {
    taps_in.ptr[t] = static_cast<const __half*>(desc->tap_in[t]);
  }
  const dim3 grid(static_cast<unsigned int>(desc->out_rows), static_cast<unsigned int>(kStreams + desc->front_taps));
  glm5_pp_pack_scaled_f16<<<grid, kCodecThreads, 0, stream>>>(
      desc->streams_f32, taps_in, desc->packed_out, desc->total_rows, desc->row_start, desc->front_taps);
  return static_cast<int>(cudaGetLastError());
}

int mistralrs_v100_glm5_pp_unpack_scaled_f16(const Glm5PpUnpackDesc* desc, cudaStream_t stream) {
  if (desc == nullptr || desc->front_taps < 0 || desc->front_taps > kMaxTaps || desc->rows < 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (desc->rows == 0) return 0;
  TapOutPtrs taps_out{};
  const int planes = kStreams + (desc->emit_taps != 0 ? desc->front_taps : 0);
  if (desc->emit_taps != 0) {
    for (int t = 0; t < desc->front_taps; ++t) {
      taps_out.ptr[t] = static_cast<__half*>(desc->tap_out[t]);
    }
  }
  const dim3 grid(static_cast<unsigned int>(desc->rows), static_cast<unsigned int>(planes));
  glm5_pp_unpack_scaled_f16<<<grid, kCodecThreads, 0, stream>>>(
      desc->packed_in, desc->streams_out, taps_out, desc->front_taps);
  return static_cast<int>(cudaGetLastError());
}

int mistralrs_v100_glm5_pp_unpack_f32_tapped(const Glm5PpUnpackDesc* desc, cudaStream_t stream) {
  if (desc == nullptr || desc->front_taps < 0 || desc->front_taps > kMaxTaps || desc->rows < 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (desc->rows == 0) return 0;
  TapOutPtrs taps_out{};
  const int planes = kStreams + (desc->emit_taps != 0 ? desc->front_taps : 0);
  if (desc->emit_taps != 0) {
    for (int t = 0; t < desc->front_taps; ++t) {
      taps_out.ptr[t] = static_cast<__half*>(desc->tap_out[t]);
    }
  }
  const dim3 grid(static_cast<unsigned int>(desc->rows), static_cast<unsigned int>(planes));
  glm5_pp_unpack_f32_tapped<<<grid, kCodecThreads, 0, stream>>>(
      reinterpret_cast<const float*>(desc->packed_in), desc->streams_out, taps_out, desc->front_taps);
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
