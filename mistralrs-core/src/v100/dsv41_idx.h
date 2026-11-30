// C ABI of the DeepSeek-V4.1 compressor, indexer and top-k kernels (dsv41_idx.cu). Pointers are device pointers unless marked
// host; f16 buffers are uint16_t.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  DSV41_KV_DIM = 512,
  DSV41_PACKED_KV_DIM = DSV41_KV_DIM / 2 + DSV41_KV_DIM / 16,
  DSV41_ROPE_DIM = 64,
  DSV41_ROPE_PAIRS = DSV41_ROPE_DIM / 2,
  DSV41_WINDOW = 128,
  DSV41_INDEX_HEADS = 32,
  DSV41_INDEX_DIM = 128,
  DSV41_PACKED_INDEX_DIM = 80,
  DSV41_CAND_BLOCK = 8,
  DSV41_CAND_BLOCKS = 2048,
  DSV41_TOPK = 512,
  DSV41_MAX_TOPK = 2048,
};

// Dtype of a projection (GEMV) output a finish kernel reads.
enum { DSV41_F16 = 0, DSV41_F32 = 1 };

// Token t sits at absolute position pos[t] of the sequence in cache slot slot[t]. A decode batch is one token per slot; a
// prefill chunk is consecutive positions of one slot. Both arrays are int32 [tokens] on the device.

// attn_kv rows -> RMSNorm(attn_kv_a_norm) -> RoPE on the last 64 channels -> FP8 round trip -> window ring row pos % 128.
typedef struct {
  const void *x;         // [T,512] f16 or f32
  const float *norm_w;   // [512]
  const float *rope;     // [max_pos,32,2] f32 (cos, sin) of this layer's rotary angles
  const int32_t *pos;
  const int32_t *slot;
  uint16_t *ring;        // [slots,128,512] f16
  uint16_t *kv_out;      // [T,512] f16 rounded values, or NULL
  int32_t tokens;
  int32_t x_dtype;
  float eps;
} Dsv41WindowFinish;
int32_t mistralrs_v100_dsv41_window_finish(const Dsv41WindowFinish *a, int64_t stream);

// Compressor rows. ratio 2: per-channel softmax pooling of the two tokens of a group (state carries the first one across
// calls), ratio 1: pass-through. Then RMSNorm(attn_compressor_norm); the pre-RoPE latent goes to `latent`, and the RoPE'd
// (position group * ratio) FP4 round trip (16 channels, e4m3 scale) goes to cache entry pos / ratio. Only the token that
// completes a group, (pos + 1) % ratio == 0, writes `latent` and `cache`; every token writes its state.
typedef struct {
  const void *kv;        // [T,512] wkv output
  const void *score;     // [T,512] wgate output, NULL for ratio 1
  const float *norm_w;   // [512]
  const float *rope;     // [max_pos,32,2]
  const int32_t *pos;
  const int32_t *slot;
  float *kv_state;       // [slots,2,512] f32, NULL for ratio 1
  float *score_state;    // [slots,2,512] f32, NULL for ratio 1
  void *cache;           // [slots,cap,512] f16 or [slots,cap,288] packed
  uint16_t *latent;      // [T,512] f16, or NULL
  int32_t tokens;
  int32_t in_dtype;
  int32_t ratio;         // 1 or 2
  int32_t cap;           // entries per slot
  float eps;
  int32_t cache_packed;
} Dsv41CompressFinish;
int32_t mistralrs_v100_dsv41_compress_finish(const Dsv41CompressFinish *a, int64_t stream);

// Indexer key rows (the wk GEMV of the latent of a completing token) -> RMSNorm(k_norm) -> RoPE (position group * ratio)
// -> FP4 round trip (32 channels, e8m0 scale) -> key cache entry pos / ratio.
typedef struct {
  const void *x;         // [T,128]
  const float *norm_w;   // [128]
  const float *rope;     // [max_pos,32,2]
  const int32_t *pos;
  const int32_t *slot;
  void *kcache;          // [slots,cap,128] f16 or [slots,cap,80] packed
  int32_t tokens;
  int32_t in_dtype;
  int32_t ratio;
  int32_t cap;
  float eps;
  int32_t cache_packed;
} Dsv41IndexKFinish;
int32_t mistralrs_v100_dsv41_index_k_finish(const Dsv41IndexKFinish *a, int64_t stream);

// Indexer query rows [T,32,128]: RoPE on the last 64 channels of every head (position pos[t]), FP4 round trip (32 channels,
// e8m0 scale).
typedef struct {
  const void *x;         // [T,32,128]
  const float *rope;     // [max_pos,32,2]
  const int32_t *pos;
  uint16_t *out;         // [T,32,128] f16
  int32_t tokens;
  int32_t in_dtype;
} Dsv41IndexQFinish;
int32_t mistralrs_v100_dsv41_index_q_finish(const Dsv41IndexQFinish *a, int64_t stream);

// In place on f16 [T,heads,512]: RoPE (or its inverse) on the last 64 channels of every head at pos[t], then optionally
// the FP8 round trip over all 512 channels. Main queries: forward, no round trip. Attention output: inverse plus FP8.
typedef struct {
  uint16_t *x;
  const float *rope;     // [max_pos,32,2]
  const int32_t *pos;
  int32_t tokens;
  int32_t heads;
  int32_t inverse;
  int32_t fp8;
} Dsv41HeadFinish;
int32_t mistralrs_v100_dsv41_head_finish(const Dsv41HeadFinish *a, int64_t stream);

// FP8 round trip (e4m3, power-of-two scale per 32 channels) of rows [rows,n], n % 32 == 0; out may alias x when f16.
typedef struct {
  const void *x;
  uint16_t *out;
  int32_t rows;
  int32_t n;
  int32_t x_dtype;
} Dsv41Fp8Roundtrip;
int32_t mistralrs_v100_dsv41_fp8_roundtrip(const Dsv41Fp8Roundtrip *a, int64_t stream);

// score[t][p] = sum_h relu(q_h . k_p) * w_h in f32 for every visible position p < (pos[t] + 1) / ratio, written for
// p < lengths[t] only. With cand != NULL only the positions of the candidate blocks are scored, written compactly: entry
// j of row t is position cand[t][j / 8] * 8 + j % 8, and lengths[t] counts the visible compact entries. block_scores (when
// not NULL) gets the maximum score of every block of 8 positions, the block holding the newest visible position forced
// to +inf, and block_lengths[t] the number of blocks with a visible position.
typedef struct {
  const uint16_t *iq;      // [T,32,128] f16 after index_q_finish
  const void *w;           // [T,32] weights_proj output
  const void *kcache;      // [slots,cap,128] f16 or [slots,cap,80] packed
  const int32_t *pos;
  const int32_t *slot;
  const int32_t *cand;     // [T,cand_blocks] or NULL
  float *scores;           // [T,stride]
  int32_t *lengths;        // [T]
  float *block_scores;     // [T,(stride + 7) / 8] or NULL
  int32_t *block_lengths;  // [T] or NULL
  float w_scale;           // 128^-0.5 * 32^-0.5 = 1/64
  int32_t tokens;
  int32_t w_dtype;
  int32_t ratio;
  int32_t cap;
  int32_t stride;          // row width of scores: at least the longest visible row (compact: cand_blocks * 8)
  int32_t cand_blocks;     // columns of cand
  int32_t group;           // tokens per K tile: 1 for a decode batch, 2 for a prefill chunk (consecutive, same slot)
  int32_t cache_packed;
  int32_t max_visible;     // optional host upper bound on visible entries (0 uses min(cap, stride))
} Dsv41IndexScore;
int32_t mistralrs_v100_dsv41_index_score(const Dsv41IndexScore *a, int64_t stream);

// Exact top-k of every row's first lengths[t] scores by (score descending, index ascending), as indices in ascending order
// and -1 padded; a row of at most k entries lists all of them. With block_map != NULL index i becomes
// block_map[t][i / 8] * 8 + i % 8 (the compact rows of a candidate score). With splits > 1 and splits * k <= 18432 each
// row is cut into chunks of 8192 scores, selected by their own blocks, and merged. work then holds
// tokens * splits * 2 * k uint32 and stride <= splits * 8192, splits <= 36.
typedef struct {
  const float *scores;     // [T,stride]
  const int32_t *lengths;  // [T]
  const int32_t *block_map;// [T,map_stride] or NULL
  int32_t *selected;       // [T,k]
  uint32_t *work;          // split scratch or NULL
  int32_t tokens;
  int32_t stride;
  int32_t k;               // 1 to 2048
  int32_t map_stride;
  int32_t splits;          // 0 or 1: one block per row
} Dsv41Topk;
int32_t mistralrs_v100_dsv41_topk(const Dsv41Topk *a, int64_t stream);

// Cross-Island DCP=2 half-K variants (partitioned by 8-entry candidate-block parity).
int32_t mistralrs_v100_dsv41_compress_finish_dcp(const Dsv41CompressFinish *a, int32_t dcp_size, int32_t dcp_rank,
                                                 int64_t stream);
int32_t mistralrs_v100_dsv41_index_k_finish_dcp(const Dsv41IndexKFinish *a, int32_t dcp_size, int32_t dcp_rank,
                                                int64_t stream);
int32_t mistralrs_v100_dsv41_index_score_dcp(const Dsv41IndexScore *a, int32_t dcp_size, int32_t dcp_rank,
                                             int64_t stream);
int32_t mistralrs_v100_dsv41_topk_with_scores(const Dsv41Topk *a, float *selected_scores, int64_t stream);
int32_t mistralrs_v100_dsv41_topk_from_blocks(const Dsv41Topk *a, int32_t max_blocks, float *selected_scores,
                                              int64_t stream);
int32_t mistralrs_v100_dsv41_dcp2_topk_merge(const int32_t *idx_local, const float *scores_local,
                                             const int32_t *idx_remote, const float *scores_remote,
                                             int32_t *out_local_filtered, int32_t tokens, int32_t k, int32_t dcp_rank,
                                             int64_t stream);

#ifdef __cplusplus
}
#endif
