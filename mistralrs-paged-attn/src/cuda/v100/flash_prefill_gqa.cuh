// Both operand stride variants of the GQA prefill kernel, selected at launch time by
// MISTRALRS_V100_FLASH_PREFILL_GQA_PAD (16 default, 8 fallback). The implementation header is
// namespace-parameterized so both copies live in one translation unit.
#pragma once

#include <cstdint>
#include <cstdlib>

#define MISTRALRS_GQA_NS gqa_pad16
#define GQA_KV_PAD 16
#include "flash_prefill_gqa_impl.cuh"
#undef GQA_KV_PAD
#undef MISTRALRS_GQA_NS

#define MISTRALRS_GQA_NS gqa_pad8
#define GQA_KV_PAD 8
#include "flash_prefill_gqa_impl.cuh"
#undef GQA_KV_PAD
#undef MISTRALRS_GQA_NS

#define MISTRALRS_GQA_NS gqa_stage_pad16
#define GQA_KV_PAD 16
#define MISTRALRS_GQA_F16_STAGE 1
#include "flash_prefill_gqa_impl.cuh"
#undef MISTRALRS_GQA_F16_STAGE
#undef GQA_KV_PAD
#undef MISTRALRS_GQA_NS

#if !defined(MISTRALRS_GQA_HOST_EMUL) && !defined(MISTRALRS_GQA_PROBE)
namespace mistralrs_v100 {
namespace gqa {

constexpr int HEAD_DIM = gqa_pad16::HEAD_DIM;
constexpr int GQA_V1_VERSION = gqa_pad16::GQA_V1_VERSION;

inline bool use_pad16() {
  static const bool enabled = [] {
    const char *value = std::getenv("MISTRALRS_V100_FLASH_PREFILL_GQA_PAD");
    return value == nullptr || value[0] != '8';
  }();
  return enabled;
}

inline cudaError_t launch_flash_prefill_gqa_int8(
    const struct MistralrsV100FlashPrefillParams &p, cudaStream_t stream) {
  return use_pad16() ? gqa_pad16::launch_flash_prefill_gqa_int8(p, stream)
                     : gqa_pad8::launch_flash_prefill_gqa_int8(p, stream);
}

inline cudaError_t probe_flash_prefill_gqa_int8(int32_t *out) {
  return use_pad16() ? gqa_pad16::probe_flash_prefill_gqa_int8(out)
                     : gqa_pad8::probe_flash_prefill_gqa_int8(out);
}

}  // namespace gqa
}  // namespace mistralrs_v100
#endif
