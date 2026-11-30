// Loud-failure stubs for compute capability < 8.0 builds.
//
// The real flashinfer_decode.cu needs sm80 (cp.async, m16n8k16 MMA) and its template
// instantiation takes tens of minutes on Volta, so build.rs excludes it below sm80 and
// compiles this file instead. The paged attention backend policy never selects
// FlashInfer there, so these stubs should never run; they abort loudly if that
// invariant is ever broken rather than returning silently wrong results.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

namespace {
[[noreturn]] void mistralrs_flashinfer_unavailable(const char *fn) {
  std::fprintf(stderr,
               "[mistralrs] %s requires compute capability >= 8.0 and is not "
               "available in this build.\n",
               fn);
  std::abort();
}
} // namespace

extern "C" void reshape_and_cache_flashinfer(
    void *, void *, void *, void *, int64_t *, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, float, float, uint32_t, uint32_t, cudaStream_t) {
  mistralrs_flashinfer_unavailable("reshape_and_cache_flashinfer");
}

extern "C" int32_t flashinfer_decode(
    void *, void *, void *, const int32_t *, const int32_t *, const int32_t *,
    const int32_t *, const int32_t *, const int32_t *, const int32_t *,
    const bool *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, float, int32_t, float, float, float,
    uint32_t, uint32_t, cudaStream_t) {
  mistralrs_flashinfer_unavailable("flashinfer_decode");
}

extern "C" void gather_kv_cache_flashinfer(
    void *, void *, void *, void *, const int32_t *, const int32_t *, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, float,
    float, cudaStream_t) {
  mistralrs_flashinfer_unavailable("gather_kv_cache_flashinfer");
}
