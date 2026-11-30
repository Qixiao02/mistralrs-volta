// DeepSeek-V4.1 dense decode projections on SM70 over the GGUF planes: Q5_K (row-tiled byte planes of v100_gguf_iq.cu) and
// Q8_0 (Q8Planes) tensor-core GEMV, the fused Q5_K gate/up GLU of the shared expert (v100_gguf_dsv41_dense.cuh), and the
// fixed-shape F16/BF16 row GEMV of the router, compressors and indexer (v100_gguf_dsv41_gemv.cuh). The split workspace is the
// one v100_gguf_iq.cu sizes (mistralrs_v100_gguf_iq_split_words).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include "v100_gguf_dsv41_dense.cuh"
#include "v100_gguf_dsv41_gemv.cuh"

namespace {
constexpr int kTypeQ8 = 8;
constexpr int kTypeQ5K = 13;
// Q5_K in the lane-contiguous chunks of Q5Kv (converted from the planes by mistralrs_v100_dsv41_q5k_chunk_pack).
constexpr int kTypeQ5KChunked = 113;
constexpr int kPackThreads = 256;
// (Block, slice) items of a tile below which the plan splits every block into more slices, and items one CTA part carries at
// most (one per warp).
constexpr int kBusyItems = 1000;
constexpr int kPartItems = 16;
constexpr int kPlanMaxWarps = 16;
// Warps of the CTAs of weights too tall for the workspace (one part, every unit of a tile in the CTA).
constexpr int kTallWarps = 5;
constexpr int kMaxSlices = 4;
constexpr int kSplitWords = dsv41_dense::kSplitCounters + dsv41_dense::kSplitCounters * dsv41_dense::kMaxParts *
                                                              dsv41_dense::kMaxTokens * dsv41_dense::kWarp;

struct Dsv41DenseArgs {
    const uint8_t* weight;
    const uint8_t* aux;
    const half* input;
    void* output;
    uint32_t* split;
    uint64_t row_bytes;
    uint64_t group_bytes;
    // parts, warps and slices of 0 take the plan.
    int type, n, k, groups, tokens, f32_output, parts, warps, slices;
};

struct Dsv41GluArgs {
    const uint8_t* weight[2];
    const half* input;
    half* output;
    uint32_t* split;
    uint64_t row_bytes;
    float limit;
    int type, n, k, tokens, parts, warps, slices;
};

struct Plan {
    int parts, warps, slices;
};

struct TunedPlan {
    int n, k, groups;
    Plan plan;
};

// Per-rank shapes of the model (TP4) with the plan of the lowest 2 * (M=1 us) + (M=8 us) in the sweeps on a V100; the token count
// cannot pick the plan because parts, warps and slices fix the f32 summation order.
constexpr TunedPlan kQ5kPlans[] = {
    {8192, 1280, 1, {1, 3, 1}},   // attn_q_b (TP4)
    {4096, 1280, 1, {1, 3, 1}},   // attn_q_b (TP8)
    {1024, 4096, 2, {4, 4, 1}},   // attn_output_a, two groups (TP4)
    {1024, 4096, 1, {4, 4, 1}},   // attn_output_a, one group (TP8)
    {5120, 2048, 1, {1, 8, 1}},   // attn_output_b (TP4)
    {5120, 1024, 1, {1, 4, 1}},   // attn_output_b (TP8)
    {5120, 768, 1, {1, 6, 2}},    // shared down, 3 superblocks
    {5120, 512, 1, {1, 4, 2}},    // shared down, 2 superblocks
    {5120, 256, 1, {1, 4, 4}},    // shared down, 1 superblock (TP8)
    {1280, 2304, 1, {3, 3, 1}},   // shared down, balanced TP4
    {640, 2304, 1, {3, 6, 2}},    // shared down, balanced TP8
    {768, 5120, 1, {10, 5, 2}},   // shared gate and up
    {576, 5120, 1, {10, 5, 2}},   // shared gate and up, balanced TP4
    {512, 5120, 1, {5, 10, 2}},   // shared gate and up
    {288, 5120, 1, {10, 8, 4}},   // shared gate and up, balanced TP8
    {256, 5120, 1, {10, 8, 4}},   // shared gate and up, 1 superblock (TP8)
    {6400, 6144, 1, {1, 6, 1}},   // Engram wkv (TP4)
    {3200, 6144, 1, {1, 6, 1}},   // Engram wkv (TP8)
    {32320, 5120, 1, {1, 5, 1}},  // output head (TP4)
    {16160, 5120, 1, {1, 5, 1}},  // output head (TP8)
};
constexpr TunedPlan kGluPlans[] = {
    {768, 5120, 1, {5, 5, 1}},
    {576, 5120, 1, {5, 5, 1}},
    {512, 5120, 1, {5, 10, 2}},
    {288, 5120, 1, {10, 8, 4}},
    {256, 5120, 1, {10, 8, 4}},
};
constexpr TunedPlan kQ8Plans[] = {
    {1280, 5120, 1, {10, 4, 2}},  // attn_q_a
    {512, 5120, 1, {10, 4, 1}},   // attn_kv
};

int unit_k(int type) { return type == kTypeQ8 ? dsv41_dense::kQ8Unit : dsv41_dense::kQ5kBlock; }

bool is_q5k(int type) { return type == kTypeQ5K || type == kTypeQ5KChunked; }

bool shape_ok(int type, int n, int k, int groups, int tokens) {
    return (is_q5k(type) || type == kTypeQ8) && n >= 1 && k >= unit_k(type) && k % unit_k(type) == 0 && groups >= 1 &&
           (groups == 1 || (is_q5k(type) && n % dsv41_dense::kWarp == 0)) && tokens >= 1 && tokens <= dsv41_dense::kMaxTokens;
}

// Slices, parts and warps from the shape alone (never from the token count: all three fix the f32 summation order).
Plan plan_for(int tiles, int units, bool has_workspace) {
    if (!has_workspace || tiles > dsv41_dense::kSplitCounters) return {1, std::min(units, kTallWarps), 1};
    const long items = long(tiles) * units;
    const int slices = items >= kBusyItems ? 1 : 2 * items >= kBusyItems ? 2 : kMaxSlices;
    const int parts = std::min({(units * slices + kPartItems - 1) / kPartItems, units, dsv41_dense::kMaxParts});
    const int units_per_part = (units + parts - 1) / parts;
    return {parts, std::min(units_per_part * slices, kPlanMaxWarps), slices};
}

template <size_t Count>
Plan table_plan(const TunedPlan (&table)[Count], int n, int k, int groups, int tiles, int units, bool has_workspace) {
    for (const TunedPlan& tuned : table)
        if (tuned.n == n && tuned.k == k && tuned.groups == groups && (tuned.plan.parts == 1 || has_workspace)) return tuned.plan;
    return plan_for(tiles * groups, units, has_workspace);
}

Plan resolve(Plan plan, int parts, int warps, int slices) {
    if (parts > 0) plan.parts = std::min(parts, dsv41_dense::kMaxParts);
    if (warps > 0) plan.warps = std::min(warps, dsv41_dense::kMaxWarps);
    if (slices > 0) plan.slices = slices;
    return plan;
}

bool slices_ok(int slices) { return slices == 1 || slices == 2 || slices == kMaxSlices; }
}  // namespace

extern "C" int mistralrs_v100_dsv41_dense_split_words() { return kSplitWords; }

extern "C" bool mistralrs_v100_dsv41_dense_supported(int type, int n, int k, int groups, int tokens) {
    return shape_ok(type, n, k, groups, tokens);
}

extern "C" Plan mistralrs_v100_dsv41_dense_plan(int type, int n, int k, int groups) {
    const int tiles = (n + dsv41_dense::kWarp - 1) / dsv41_dense::kWarp;
    const int units = k / unit_k(type);
    return type == kTypeQ8 ? table_plan(kQ8Plans, n, k, groups, tiles, units, true)
                          : table_plan(kQ5kPlans, n, k, groups, tiles, units, true);
}

extern "C" int mistralrs_v100_dsv41_dense(const Dsv41DenseArgs* args, cudaStream_t stream) {
    const Dsv41DenseArgs& a = *args;
    if (!shape_ok(a.type, a.n, a.k, a.groups, a.tokens)) return int(cudaErrorInvalidValue);
    const int tiles = (a.n + dsv41_dense::kWarp - 1) / dsv41_dense::kWarp;
    const int units = a.k / unit_k(a.type);
    const Plan base = a.type == kTypeQ8 ? table_plan(kQ8Plans, a.n, a.k, a.groups, tiles, units, a.split != nullptr)
                                        : table_plan(kQ5kPlans, a.n, a.k, a.groups, tiles, units, a.split != nullptr);
    const Plan plan = resolve(base, a.parts, a.warps, a.slices);
    if (!slices_ok(plan.slices) || (plan.parts > 1 && (a.split == nullptr || tiles * a.groups > dsv41_dense::kSplitCounters)))
        return int(cudaErrorInvalidValue);
    const dsv41_dense::Args m{a.weight, a.aux, a.input, a.output, a.split, a.row_bytes, a.group_bytes, a.n, a.k, a.tokens, a.groups,
                              a.f32_output, plan.parts, plan.slices};
    if (a.type == kTypeQ8) return int(dsv41_dense::launch<dsv41_dense::Q8>(m, plan.warps, stream));
    if (a.type == kTypeQ5KChunked) return int(dsv41_dense::launch<dsv41_dense::Q5Kv>(m, plan.warps, stream));
    return int(dsv41_dense::launch<dsv41_dense::Q5K>(m, plan.warps, stream));
}

namespace {
__global__ void chunk_unpack_kernel(const uint4* chunks, uint8_t* planes, uint64_t row_bytes, int blocks) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t tile = blockIdx.y;
    const uint64_t total = uint64_t(blocks) * dsv41_dense::Q5Kv::kChunks * dsv41_dense::kWarp;
    if (index >= total) return;
    const int lane = index % dsv41_dense::kWarp;
    const int chunk = (index / dsv41_dense::kWarp) % dsv41_dense::Q5Kv::kChunks;
    const uint64_t block = index / (dsv41_dense::kWarp * dsv41_dense::Q5Kv::kChunks);
    const uint4 value = __ldg(chunks + tile * total + index);
    const uint32_t words[] = {value.x, value.y, value.z, value.w};
    uint8_t* target = planes + (tile * row_bytes + block * dsv41_dense::kQ5kBytes + chunk * sizeof(uint4)) *
                                  dsv41_dense::kWarp + lane;
#pragma unroll
    for (int word = 0; word < sizeof(uint4) / sizeof(uint32_t); ++word) {
#pragma unroll
        for (int byte = 0; byte < sizeof(uint32_t); ++byte) {
            target[(word * sizeof(uint32_t) + byte) * dsv41_dense::kWarp] = uint8_t(words[word] >> (8 * byte));
        }
    }
}
}

extern "C" int mistralrs_v100_dsv41_q5k_chunk_unpack(const uint8_t* chunks, uint8_t* planes, uint64_t row_bytes,
                                                     int n, int k, cudaStream_t stream) {
    const int blocks = k / dsv41_dense::kQ5kBlock;
    const uint64_t total = uint64_t(blocks) * dsv41_dense::Q5Kv::kChunks * dsv41_dense::kWarp;
    const dim3 grid(unsigned((total + kPackThreads - 1) / kPackThreads), n / dsv41_dense::kWarp);
    chunk_unpack_kernel<<<grid, kPackThreads, 0, stream>>>(reinterpret_cast<const uint4*>(chunks), planes, row_bytes, blocks);
    return int(cudaGetLastError());
}

// planes: Q5_K row-tiled planes of `n` rows (a multiple of 32) and `k` columns; chunks: the same bytes as Q5Kv chunks.
extern "C" int mistralrs_v100_dsv41_q5k_chunk_pack(const uint8_t* planes, uint8_t* chunks, uint64_t row_bytes, int n, int k,
                                                   cudaStream_t stream) {
    if (!shape_ok(kTypeQ5K, n, k, 1, 1) || n % dsv41_dense::kWarp != 0) return int(cudaErrorInvalidValue);
    const int tiles = n / dsv41_dense::kWarp, blocks = k / dsv41_dense::kQ5kBlock;
    const uint64_t total = uint64_t(tiles) * blocks * dsv41_dense::Q5Kv::kChunks * dsv41_dense::kWarp;
    dsv41_dense::chunk_pack_kernel<<<unsigned((total + kPackThreads - 1) / kPackThreads), kPackThreads, 0, stream>>>(
        planes, reinterpret_cast<uint4*>(chunks), row_bytes, tiles, blocks);
    return int(cudaGetLastError());
}

extern "C" int mistralrs_v100_dsv41_glu(const Dsv41GluArgs* args, cudaStream_t stream) {
    const Dsv41GluArgs& a = *args;
    if (!is_q5k(a.type) || !shape_ok(a.type, a.n, a.k, 1, a.tokens) || a.split == nullptr) return int(cudaErrorInvalidValue);
    const int tiles = (a.n + dsv41_dense::kWarp - 1) / dsv41_dense::kWarp;
    if (2 * tiles > dsv41_dense::kSplitCounters) return int(cudaErrorInvalidValue);
    const Plan plan = resolve(table_plan(kGluPlans, a.n, a.k, 1, 2 * tiles, a.k / dsv41_dense::kQ5kBlock, true), a.parts, a.warps, a.slices);
    if (!slices_ok(plan.slices)) return int(cudaErrorInvalidValue);
    const dsv41_dense::GluArgs m{{a.weight[0], a.weight[1]}, a.input, a.output, a.split, a.row_bytes, a.limit, a.n, a.k, a.tokens,
                                 plan.parts, plan.slices};
    if (a.type == kTypeQ5KChunked) return int(dsv41_dense::launch_glu<dsv41_dense::Q5Kv>(m, plan.warps, stream));
    return int(dsv41_dense::launch_glu<dsv41_dense::Q5K>(m, plan.warps, stream));
}

namespace {
// Elements of a row one warp covers per 16-byte vector pass; the plan gives each thread about this many passes.
constexpr int kGemvPassElements = 1024;
constexpr int kGemvThinRows = 64;

struct Dsv41GemvArgs {
    const uint16_t* weight;
    const half* input;
    void* output;
    // warps of 0 takes the plan.
    int n, k, tokens, bf16, f32_output, warps;
};

bool gemv_shape_ok(int n, int k, int tokens) {
    return n >= 1 && k >= dsv41_gemv::kVector && k % dsv41_gemv::kVector == 0 && tokens >= 1 && tokens <= dsv41_gemv::kMaxTokens;
}

// Warps per row from the shape alone: about one pass of kGemvPassElements per warp, twice that for few rows.
int gemv_plan_warps(int n, int k) {
    const int warps = (k + kGemvPassElements - 1) / kGemvPassElements;
    return std::min(std::max(n < kGemvThinRows ? 2 * warps : warps, 1), dsv41_gemv::kMaxWarps);
}
}  // namespace

extern "C" bool mistralrs_v100_dsv41_gemv_supported(int n, int k, int tokens) { return gemv_shape_ok(n, k, tokens); }

extern "C" int mistralrs_v100_dsv41_gemv(const Dsv41GemvArgs* args, cudaStream_t stream) {
    const Dsv41GemvArgs& a = *args;
    if (!gemv_shape_ok(a.n, a.k, a.tokens)) return int(cudaErrorInvalidValue);
    const int warps = a.warps > 0 ? std::min(a.warps, dsv41_gemv::kMaxWarps) : gemv_plan_warps(a.n, a.k);
    const dsv41_gemv::Args m{a.weight, a.input, a.output, a.n, a.k, a.tokens, a.bf16, a.f32_output};
    return int(dsv41_gemv::launch(m, warps, stream));
}
