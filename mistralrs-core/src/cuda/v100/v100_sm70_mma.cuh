#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace v100_sm70 {

constexpr int SM70_WARP = 32;
constexpr int SM70_MMA_M = 8;
constexpr int SM70_MMA_N = 32;
constexpr int SM70_MMA_K = 4;
constexpr int SM70_SMEM_IDX17_STRIDE = 17;
constexpr int SM70_FP16_EXP_SHIFT = 10;
constexpr unsigned int SM70_E2M1_SIGN_MASK = 0x80008000u;
constexpr unsigned int SM70_E2M1_EXP_MANT_MASK = 0x0e000e00u;

__device__ __forceinline__ void mma_m8n8k4_rc(float c[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_m8n8k4_rr(float c[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_m8n8k4_cr(float c[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

#define V100_SM70_MMA_884_RC(C, A0, A1, B0, B1) ::v100_sm70::mma_m8n8k4_rc((C), (A0), (A1), (B0), (B1))
#define V100_SM70_MMA_884_RR(C, A0, A1, B0, B1) ::v100_sm70::mma_m8n8k4_rr((C), (A0), (A1), (B0), (B1))
#define V100_SM70_MMA_884_CR(C, A0, A1, B0, B1) ::v100_sm70::mma_m8n8k4_cr((C), (A0), (A1), (B0), (B1))

__host__ __device__ __forceinline__ constexpr int smem_stage_vec4s(int rows) {
  return (rows >> 2) * SM70_SMEM_IDX17_STRIDE;
}

// Permutes 16B uint4 slots with stride 17 per 4 rows so both STS.128 and m8n8k4 LDS.128 are conflict-free.
__device__ __forceinline__ int smem_idx17(int row, int slot4) {
  return (row >> 2) * SM70_SMEM_IDX17_STRIDE + (row & 3) * 4 + (slot4 ^ (row & 2) ^ ((row >> 3) & 1));
}

__device__ __forceinline__ int mma884_a_row(int lane) {
  return (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int mma884_b_col(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int mma884_c_row(int lane, int i) {
  return (lane & 1) + 2 * ((i >> 1) & 1) + 4 * ((lane >> 4) & 1);
}

__device__ __forceinline__ int mma884_c_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ int mma884_scale_slot(int i) {
  return (i & 1) | ((i >> 2) << 1);
}

__device__ __forceinline__ __half mxfp4_e8m0_half(unsigned int sc) {
  return __ushort_as_half(static_cast<unsigned short>(sc << SM70_FP16_EXP_SHIFT));
}

__device__ __forceinline__ __half2 mxfp4_e8m0_half2(unsigned int sc) {
  const __half s = mxfp4_e8m0_half(sc);
  return __halves2half2(s, s);
}

// Shifts 8 E2M1 nibbles into IEEE f16 at 2^-14 and multiplies by the pre-biased f16 block scale.
__device__ __forceinline__ void decode_e2m1x8_half2(unsigned int w, __half2 scale, __half2 out[4]) {
  const unsigned int v[4] = {
      ((w << 12) & SM70_E2M1_SIGN_MASK) | ((w << 9) & SM70_E2M1_EXP_MANT_MASK),
      ((w << 8) & SM70_E2M1_SIGN_MASK) | ((w << 5) & SM70_E2M1_EXP_MANT_MASK),
      ((w << 4) & SM70_E2M1_SIGN_MASK) | ((w << 1) & SM70_E2M1_EXP_MANT_MASK),
      (w & SM70_E2M1_SIGN_MASK) | ((w >> 3) & SM70_E2M1_EXP_MANT_MASK),
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2 raw;
    memcpy(&raw, &v[i], sizeof(raw));
    out[i] = __hmul2(raw, scale);
  }
}

__device__ __forceinline__ void decode_e2m1x16_half2(const uint2 &w, __half2 scale, __half2 out[8]) {
  decode_e2m1x8_half2(w.x, scale, out);
  decode_e2m1x8_half2(w.y, scale, out + 4);
}

__device__ __forceinline__ void mma_mxfp4_group16_rc(float c[8], const uint2 &w, __half2 scale, const uint4 &a01,
                                                     const uint4 &a23) {
  __half2 d[8];
  decode_e2m1x16_half2(w, scale, d);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(d);
  mma_m8n8k4_rc(c, a01.x, a01.y, b[0], b[1]);
  mma_m8n8k4_rc(c, a01.z, a01.w, b[2], b[3]);
  mma_m8n8k4_rc(c, a23.x, a23.y, b[4], b[5]);
  mma_m8n8k4_rc(c, a23.z, a23.w, b[6], b[7]);
}

__device__ __forceinline__ void st_global_cs_v4_f32(float *addr, float x, float y, float z, float w) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "f"(x), "f"(y), "f"(z), "f"(w)
               : "memory");
}

__device__ __forceinline__ void st_global_cs_v4_f32(float *addr, float4 v) {
  st_global_cs_v4_f32(addr, v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ void st_global_cs_zero_v4_f32(float *addr) {
  st_global_cs_v4_f32(addr, 0.0f, 0.0f, 0.0f, 0.0f);
}

}  // namespace v100_sm70
