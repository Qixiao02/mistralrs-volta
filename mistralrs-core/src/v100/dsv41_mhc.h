// C ABI of the DeepSeek-V4.1 mHC, router and Engram kernels (src/cuda/v100/dsv41_mhc.cu); the Rust side is
// src/v100/dsv41_mhc.rs. This header lives outside src/cuda on purpose: build.rs hashes every header under src/cuda
// into all kernels' compile flags. For the same reason build.rs does not watch this file: touch dsv41_mhc.cu after changing it.
#ifndef MISTRALRS_V100_DSV41_MHC_H
#define MISTRALRS_V100_DSV41_MHC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { DSV41_HC_FULL = 0, DSV41_HC_MIX_ONLY = 1, DSV41_HC_FINAL = 2 };
enum { DSV41_OUT_F16 = 0, DSV41_OUT_F32 = 1 };
enum { DSV41_PRE_STATE = 0, DSV41_PRE_IDENTITY = 1, DSV41_PRE_ACTIVATED = 2 };
enum { DSV41_TAIL_AUTO = 0, DSV41_TAIL_LAST_BLOCK = 1, DSV41_TAIL_BARRIER = 2 };

typedef struct DsV41HcBoundaryParams {
  const float *h_prev;       // [T,4,hidden] residual before the update
  float *h_new;              // [T,4,hidden] after the update, may equal h_prev; null for MIX_ONLY
  const void *out;           // [T,hidden] f16 or f32 (out_dtype); activated [T,4] pre for MIX_ONLY + PRE_ACTIVATED
  float *state;              // [T,24] mix state: read as the previous boundary's, written (FULL, MIX_ONLY) as this one's
  void *x;                   // [T,hidden] f16
  const float *hc_fn;        // [24,4*hidden]; unused by FINAL
  const float *hc_scale;     // [3]; unused by FINAL
  const float *hc_base;      // [24]; unused by FINAL
  const float *norm_weight;  // [hidden]
  float *partials;           // workspace, sizes from mistralrs_v100_dsv41_hc_workspace
  unsigned int *counters;    // workspace, zeroed once, one counter per tile that only counts up
  float *x_raw;              // workspace
  int32_t tokens, hidden, mode, out_dtype, pre_source, sinkhorn_iters, tail_policy;
  float norm_eps, hc_eps;
  unsigned int *trace;       // optional diagnostics, 12 words per block (cycles since entry); null to disable
} DsV41HcBoundaryParams;

// hidden must be a multiple of 64 and at most 5120.
int32_t mistralrs_v100_dsv41_hc_supported(int32_t tokens, int32_t hidden);
void mistralrs_v100_dsv41_hc_workspace(int32_t tokens, int32_t hidden, size_t *partials_floats, size_t *counters,
                                       size_t *x_raw_floats);
int32_t mistralrs_v100_dsv41_hc_boundary(const DsV41HcBoundaryParams *p, int64_t stream);
int32_t mistralrs_v100_dsv41_hc_update(const float *h_prev, float *h_new, const void *out, int32_t out_dtype,
                                       const float *state, int32_t tokens, int32_t hidden, float hc_eps,
                                       int32_t sinkhorn_iters, int64_t stream);
// coef [T,24] = pre | post | comb
int32_t mistralrs_v100_dsv41_hc_state_split(const float *state, float *coef, int32_t tokens, float hc_eps,
                                            int32_t sinkhorn_iters, int64_t stream);

int32_t mistralrs_v100_dsv41_route_selection_scores(const float *logits, const float *bias, float *scores,
                                                    int32_t tokens, int64_t stream);
int32_t mistralrs_v100_dsv41_route_top6(const float *logits, const float *bias, const float *bias_vl,
                                        const uint8_t *image_mask, uint32_t *ids, float *weights, int32_t tokens,
                                        float route_scale, float weight_eps, int64_t stream);

int32_t mistralrs_v100_dsv41_engram_ids4_chunk(const uint32_t *tokens, const uint32_t *carry, int32_t tokens_n,
                                               uint32_t *ids4, int64_t stream);
int32_t mistralrs_v100_dsv41_engram_ids4_step(const uint32_t *cur, uint32_t *hist, int32_t sequences, uint32_t *ids4,
                                              int64_t stream);
int32_t mistralrs_v100_dsv41_engram_hash(const uint32_t *ids4, const uint32_t *token_map, int32_t vocab,
                                         const int64_t *primes, const int64_t *offsets, const int64_t *multipliers,
                                         int32_t layers, uint32_t pad_token_id, int32_t tokens, int64_t *rows,
                                         int64_t stream);
int32_t mistralrs_v100_dsv41_engram_gate(float *h, const void *kv, int32_t kv_dtype, const float *weight,
                                         const uint8_t *token_mask, int32_t tokens, int32_t hidden, float eps,
                                         int64_t stream);

// 2-band (2 x hidden/2, e.g. 2 x 2560 for H=5120) split/stitch for DualIslandStreamComm overlap.
typedef struct Dsv41Split2BandArgs {
  const float *src;
  void *band0;
  void *band1;
  int32_t rows;
  int32_t hidden;
  float scale;
} Dsv41Split2BandArgs;

typedef struct Dsv41Stitch2BandArgs {
  const void *band0;
  const void *band1;
  float *dst;
  int32_t rows;
  int32_t hidden;
} Dsv41Stitch2BandArgs;

typedef struct DsV41IslandGatherPeers {
  uint64_t packets[8];
  uint64_t wide[8];
  uint64_t counters;
  uint64_t globals;
  int32_t rank;
  int32_t world;
  int32_t slot_elems;
  int32_t wide_elems;
  int32_t max_ctas;
  int32_t max_globals;
} DsV41IslandGatherPeers;

int32_t mistralrs_v100_dsv41_split_2band_f32_to_f16(const Dsv41Split2BandArgs *a, int64_t stream);
int32_t mistralrs_v100_dsv41_stitch_2band_f16_to_f32(const Dsv41Stitch2BandArgs *a, int64_t stream);
int32_t mistralrs_v100_dsv41_hc_boundary_island_gather(const DsV41HcBoundaryParams *p,
                                                       const DsV41IslandGatherPeers *peers, int64_t stream);

#ifdef __cplusplus
}
#endif

#endif
