---
title: V100 long-context inference
description: Qualified SM70 source-build configurations for Qwen3.6 and Swift NVFP4, cache tradeoffs, startup timing, and reproducible benchmarks.
---

This branch provides an SM70 source-build path qualified on four V100 SXM2 32 GB GPUs. The measurements below cover Qwen3.6-35B-A3B-NVFP4 and the inspected text-only Swift-1.5-Qwen3.8-Flash-Next-NVFP4 graft. They do not extend current prebuilt-binary support or certify arbitrary quantized MoE checkpoints.

## Build and configuration

Use a CUDA toolkit with SM70 compilation support, the branch's configured CUDA dependencies, and NCCL for TP4:

```bash
CUDA_COMPUTE_CAP=70 cargo build --release -p mistralrs-cli --features "cuda v100 nccl"
```

The accepted builds use these features without `flash-attn`. Other feature combinations may select different prompt-mask and packing paths and require their own qualification. The environment setup, checkpoint files and GPU layout must match the deployment; building alone does not select the measured runtime options.

From the repository root, use the launcher scripts in `scripts/v100/` (see `scripts/v100/README.md`):

```bash
GPUS=0,1,2,3 \
MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4 \
BIN=./target/release/mistralrs \
bash scripts/v100/start.sh --daemon
```

The four qualified long-context presets below compare F16 and I8G64 KV configurations on a 4-GPU NVLink island (TP4):

| Preset | KV format | Requested total token pool | Qualified longest c4 input | Main purpose |
| --- | --- | ---: | ---: | --- |
| `qwen-f16` | F16 | 1052672 | 261888 | Measured Qwen c4 speed |
| `qwen-int8` | I8G64 | 1052672 | 261888 | Lower Qwen persistent KV memory |
| `swift-f16` | F16 plus bounded auxiliary tail | 525312 | 131072 | Faster measured Swift 128K comparison |
| `swift-int8` | I8G64 plus bounded auxiliary tail | 1052672 | 261888 | Qualified Swift 256K c4 capacity |

The pool is shared by resident requests, not allocated per request. Page rounding and output headroom matter. The nominal 256K benchmark uses 261888 input tokens and 256 output tokens per request. Four simultaneous requests require approximately four times that token residency. Swift's F16 and I8 peaks use different pool capacities and cannot be compared as an equal-capacity compression ratio.

## Implemented changes and their limits

Quantized GDN projections are loaded according to checkpoint layout and quantization metadata, with their namespace preserved. The qualified Qwen projection layout can be sharded across TP ranks; other layouts retain their supported replicated route. NVFP4 expert weights do not imply that every GDN tensor has the same quantization format.

Recurrent state pools can use actual serving concurrency instead of a larger default reservation. Swift's unfinished auxiliary groups use bounded slot-owned tails, while completed block keys remain available to the indexer. Append position, owner identity, slot reuse and reorder checks prevent reading another sequence's state. The accepted raw-tail route excludes rollback, prefix reuse, graphs and speculation.

Qwen's optional vocabulary TP shards the vocabulary projection and gathers the resulting logits. Its optional MoE reduction combines the qualified local shared/routed contributions before a single collective. These changes reduce replicated storage or communication; they are not general rewrites of arbitrary expert backends.

The F16 D256 M64 attention tile increases useful query work while keeping scratch within V100 shared-memory limits and preserving the qualified reduction order. At the measured Qwen c4 shapes, gathered contiguous F16 M64 is faster than native-page F16 M64, so the speed preset deliberately retains the gather. Actual Nsight traces confirm the dense M64 specialization.

I8G64 stores 256 signed bytes and four F16 scales per head/token, in groups of 64. The typed cache path qualifies owned standard D256 pages with page size 32 and F16 compute. Fused readers unpack stored bytes without expanding the full KV history to F16. Quantization itself is approximate; bitwise reader tests compare the same stored cache, and model-level quality checks are separate. Qwen's dense packed M64 and Swift's sparse grouped reader are different kernels.

## Runtime controls

These options are process configuration. Set them before startup; cached policies are not dynamically reloaded.

| Control | Qualified use |
| --- | --- |
| `MISTRALRS_RECURRENT_POOL_EXACT_CAPACITY=1` | Serving-sized recurrent pool |
| `MISTRALRS_V100_QWEN35_VOCAB_TP=1` | Qualified Qwen vocabulary sharding |
| `MISTRALRS_V100_QWEN35_MOE_REDUCE=1` | Qualified Qwen combined MoE reduction |
| `MISTRALRS_V100_GDN_QUANT_TP` | `1` for measured Qwen; `0` for measured Swift |
| `MISTRALRS_V100_FLASH_PREFILL_M64=1` | Opt-in F16 D256 causal M64 |
| `MISTRALRS_V100_FLASH_PREFILL_INT8_M64=1` | Independent opt-in packed I8G64 M64 |
| `MISTRALRS_V100_PAGED_FLASH_PREFILL` | `0` for Qwen F16 speed preset; `1` for packed/native paths |
| `MISTRALRS_V100_QSA_BLOCK_ROPE=1` | Swift group-start rotation layout |
| `MISTRALRS_V100_QSA_RAW_TAIL=1` | Qualified Swift bounded auxiliary tail |
| `MISTRALRS_V100_QSA_SG_STAGING=0` | Avoid retained F16 history staging in these presets |
| `MISTRALRS_V100_QSA_SG_QUERIES=8` | Keep the measured Q8 grouping |
| `MISTRALRS_V100_QSA_INDEXER_SPLIT` | `rows` (default with NCCL tensor parallelism) scores each rank's quarter of a prompt chunk's indexer rows and all-gathers the selections, for chunks of at least 1024 rows over at least 16K keys; `replicated` scores every row on every rank. The selections are identical |
| `MISTRALRS_V100_QSA_I8_CHUNK_READ` | `dequant` (default) decodes an I8G64 chunk's prefix into dense F16 rows for the grouped kernel; `direct` decodes each selected key inside the kernel. Outputs match bit for bit; `dequant` prefills 7-10% faster at 32K-256K and reserves `kv_len x 1 KiB` more per KV head during a chunk |
| `MISTRALRS_CUDA_GRAPHS=0` | Accepted graph-disabled configuration |

The preset also selects Swift's PLE map and its qualified QSA indexer/attention route. Prefix caching and speculation are disabled. Configured chunk and batched-token budgets are 4096, but the existing long-prompt policy expands chunks to 8192 at prompts of at least 32768 tokens when `--max-seqs` is 8 or less. `MISTRALRS_V100_LONG_CHUNK=0` disables this expansion, and a positive value sets the long-prompt chunk at any `--max-seqs`. GGUF IQ models whose routed experts prefill through a decoded copy (`MISTRALRS_V100_GGUF_IQ=tensorcore-gemv-all`) use 16384-token chunks from 122,880-token prompts when `--max-seqs` is 8 or less, for 5% lower TTFT at 128K and 8% at 256K at 1.7 GB more per GPU; a positive `MISTRALRS_V100_LONG_CHUNK` replaces both chunk sizes. It is not part of the accepted default: a matched Swift 128K experiment reduced sampled peak by 960 MiB but increased whole-wave time by 9.23% and TTFT by 11.25%.

Smaller query groups, several shared-memory/register layouts and an SG-local vector-reader candidate were measured without promotion. The final SG reader candidate passed bitwise tests but improved only the isolated SG total by about 2%, with more compiled spill traffic. Its patch is not included in production code.

## Startup and performance acceptance

`OUT/startup.json` measures immediately before process creation through the first HTTP 200 from `/health`. It includes workers, model loading and cache setup; it excludes compilation, prompt preparation and benchmark warmup. Filesystem cache state was uncontrolled, so different launch times are observations rather than cold-start speedup claims.

| Completed configuration | Whole startup s | Largest sampled rank MiB | 128K wave s | 256K wave s |
| --- | ---: | ---: | ---: | ---: |
| Qwen F16 M64 | 39.691 | 19347 | 109.814 | 378.692 |
| Qwen I8G64 M64 | 22.884 | 14355 | 125.529 | 436.527 |
| Swift F16 raw-tail | 115.215 | 31179 | 68.296 | Not admitted at this pool |
| Swift I8G64 raw-tail | 78.070 | 32011 | 73.593 | 154.517 |

The recorded Qwen executable MD5 is `2576e1301cc73c65f0584f7bbf0d7f04`; the recorded Swift full-matrix executable is `ea5641969e35fd88e321ff3c89ce5aba`. Source builds create a new executable identity. Record it and rerun the campaign before attributing these measurements to a different build.

Each admitted length has two four-request waves and exactly 256 output tokens per request. Before/after short QA and synthetic exact-code retrieval are separate gates. The retrieval test reserves 64 output tokens, so its 256K input is 262080. These checks establish the tested fixtures, not general long-context accuracy or equivalence for arbitrary prompts. A separate Swift c8 probe qualifies repeated 128K residency and short QA, with long-text nondeterminism retained in the report.

Metrics must preserve their windows:

- Aggregate prefill: total prompt tokens divided by the interval from earliest request start to latest first token.
- Per-request decode: output tokens after the first divided by that request's first-to-last-token interval.
- Aggregate client decode: all output tokens after each request's first divided by the common earliest-first-to-latest-last interval. It includes scheduling waits and can overlap remaining prefill.
- Whole-wave time: earliest request start through the last request completing.

Do not multiply median per-request decode by concurrency or sum server per-request rates to manufacture aggregate throughput. Pool rates across waves using total tokens divided by summed windows. Profiler runs are separate and are not included in formal performance tables. Exclude server compilation and competing GPU experiments during formal timing.

## Reproducibility and fallback

When benchmarking or qualifying a new source build:

- Record the executable hash, CUDA/NCCL versions, GPU topology, and exact runtime flags alongside every run.
- Supply byte-identical prepared prompt sets when comparing builds; a newly generated prompt set is a new measurement.
- For fallback, revert both the binary and its complete set of runtime controls together. Turning off one independent option provides an experiment arm but does not reproduce a different historical build. Keep cache type, model identity, pool size, concurrency, masks, and chunk policy explicit.
