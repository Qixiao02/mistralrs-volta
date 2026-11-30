---
title: DeepSeek-V4.1 on V100
description: Native DSpark decoding, KV snapshots, and expert cache controls for DeepSeek-V4.1 on SM70.
---

These controls apply to the DeepSeek-V4.1 backend in a V100 source build. See [V100 build requirements](/guides/perf/v100-long-context/#build-and-configuration) and the [CLI options](/reference/cli/) for the build and loader entry points.

## Compute configuration

On V100, `MISTRALRS_V100_DSV41_DENSE_KERNEL=generic` selects the generic dense kernel for the fast DeepSeek-V4.1 backends. The default is `dsv41`. For compact memory mode, `MISTRALRS_V100_DSV41_EXPERT_WORKSPACE_MIB=96` reserves a larger shared expert workspace. The accepted range is 16 to 128 MiB.

## Native DSpark decoding

DSpark is disabled by default. Setting `dspark-tokens` alone does not load or enable a drafter; the default verification prefix is five tokens once a checkpoint is supplied.

For DeepSeek-V4.1-Flash-1017, add `dspark=/path/to/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf,dspark-tokens=5` to the loader options to enable the native DSpark drafter. It requires a complete model segment with `attention=fast,ffn=fast,decode=eager`. Verification prefixes may contain 1, 3, or 5 draft tokens. The drafter shares the target embedding and output projection and requires additional GPU memory for its three stages. Single-sequence greedy text requests use speculation, including requests for log probabilities. Other sampling modes use ordinary decoding. Prompt snapshots retain the exact target hidden-state tail needed to resume speculation; its 7.5 MiB per rank for a full 128-row tail counts toward the snapshot quota. A missing or incompatible tail triggers regular prefill. `dspark=off` disables the drafter. Set `DSV41_DSPARK_TIMING=1` to synchronize round measurements in the `dsv41_dspark` logs.

The five-row draft backbone is retained for every verification prefix. `dspark-tokens=3` verifies only the first three draft tokens; compare 1, 3, and 5 on the same workload before choosing a prefix.

Native speculation requires one active sequence, one choice, and at most one `best_of` candidate. Grammar constraints, tool calls, images, nonzero sampling penalties, logit biases, and custom logit processors select ordinary decoding. A final round may use a shorter prefix to stay within the output budget.

Three optional draft paths are disabled by default:

- `MISTRALRS_V100_DSV41_DSPARK_MXFP4_TC=1` converts native MXFP4 expert storage to the existing SM70 tensor-core layout without changing its reconstructed weights.
- `MISTRALRS_V100_DSV41_DSPARK_METADATA_CACHE=1` caches static CUDA layout metadata for the draft backbone.
- `MISTRALRS_V100_DSV41_DSPARK_FUSED_HC=1` uses the fused hyper-connection kernels for the draft stages.

Use `DSV41_DSPARK_TIMING=0` for ordinary performance measurements. Synchronized timing and per-round tracing (`DSV41_DSPARK_TRACE=1`, with a nonempty `DSV41_PERF_CAPTURE_ID`) are diagnostic settings. Compare exact generated tokens before comparing throughput.

`DSV41_DSPARK_PROFILE=/path/to/profile.json` opts into experimental cost-based verification for greedy requests and requires a loaded drafter with `dspark-tokens=5`. The policy generates five drafts, collects their current-round confidence, then chooses a verified prefix of 1, 3, or 5. The profile must supply calibrated temperatures, measured costs including confidence collection, a context range, a fallback prefix, and measurement provenance. Invalid explicit profiles fail startup. Outside the calibrated context range or near an output/context limit, the configured profile fallback applies. Without a profile, the original fixed-prefix behavior is unchanged. Profile integration still requires V100 model qualification; synthetic policy tests do not establish a speedup.

`MISTRALRS_V100_DSV41_PAIRED_GATE_UP=1` enables experimental expert weight reuse for four-row eager DSpark verification on the balanced V100 IQ2_XXS path. This is off by default. Prefill, normal decode and CUDA graph capture use the existing operator.

`MISTRALRS_V100_DSV41_DSPARK_DEVICE_PROPOSAL=1` keeps intermediate DSpark proposals and the next Markov row on the GPU until the end of each draft round. This experimental option requires V100 NCCL TP4 with the communicator and model on the same CUDA stream. It is off by default. Native output and throughput validation is pending.

## KV storage and prompt reuse

On V100 fast attention, `MISTRALRS_V100_DSV41_PACKED_MAIN_KV=1` packs the main KV cache and leaves the sparse index keys in FP16. Use this setting to reduce the GPU memory held by long requests.

DeepSeek-V4.1 can retain exact text prompt snapshots in host RAM and on disk. This option applies to the full CUDA model with `attention=fast,ffn=fast,decode=eager`. Snapshots cover complete prompts of at least 4096 tokens and are reused when the same token sequence is submitted. They include the final prompt logits so generation resumes from the same position. The snapshot is captured before the first generated token, and the sequence's GPU state is freed when the sequence ends.

For this supported execution mode, the RAM snapshot cache defaults to **5 GiB (5120 MiB)** across the tensor-parallel group. Set `DSV41_KV_OFFLOAD_RAM_MIB` to change its quota, or `0` to disable it. Other execution modes do not enable the implicit default. The managed budget includes retained snapshots, unique payloads still held by readers or background writers, and reserved serialization/restore buffers. The cache allocates memory as needed. Process RSS also includes model memory, Candle/CUDA internal staging, and allocator retention.

`MISTRALRS_V100_DSV41_ACTIVE_RAM=1` opts into experimental active KV parking with native DSpark on four NCCL ranks. Use the default scheduler with `--max-seqs 2` and a positive RAM quota. One request runs on the GPU at a time. When a second request is waiting, the scheduler can park the first at a committed decode position, then restore it when the resident slot opens. The parked target and draft state and its restore staging share the RAM quota with prompt snapshots. The original request keeps its streaming connection. This mode needs native V100 serving qualification.

When a park needs room, the cache can evict old prompt snapshots whose payloads have no other readers or pending writes. It checks that the available room can cover both capture and restore before evicting. A peer rejection can leave some prompt snapshots evicted, and a later cache miss runs prefill on all ranks. Parked requests hold their own leases until restore or cancellation.

Capture currently keeps both the serialized payload and its source buffers alive, so admitting one snapshot needs roughly twice its final payload size. Capture is skipped when that reservation cannot fit, including when a background writer still holds an evicted payload. Logs separate retained bytes, unique live payload bytes, reserved staging, and queued/in-flight write references; the reference counts are not added twice to the managed total.

Disk snapshots default to **disabled (0 MiB)**. Set both `DSV41_KV_OFFLOAD_DISK_DIR` and a positive `DSV41_KV_OFFLOAD_DISK_MIB` to enable disk persistence, with or without the RAM cache. Remove the directory setting when using a disk quota of `0`. Both quotas apply to the tensor-parallel group and are divided evenly across its ranks. Startup logs report enabled tiers and total and per-rank quotas. Disk writes are queued in the background. A disk miss or a snapshot that cannot be restored triggers regular prefill.

For disk-only snapshots (`DSV41_KV_OFFLOAD_RAM_MIB=0` with a positive disk quota), also set an explicit positive `DSV41_KV_OFFLOAD_STAGING_MIB`. This is the managed host budget across all TP ranks for disk I/O and serialization; it retains no RAM LRU. The staging setting is rejected when the RAM cache is enabled, because that mode already shares the RAM quota. Successful disk reads report cumulative `completed_snapshot_read_bytes`, including file headers.

If a background write finds an identical snapshot already on disk, it verifies the existing bytes and skips the write. Logs report `duplicate_check_read_bytes` and `snapshot_write_bytes_avoided` separately from restore and write totals.

**HIGH SSD WEAR:** sustained KV snapshot writes can cause very high SSD endurance loss. A disk quota limits stored data, not the total bytes repeatedly written. Enabling disk snapshots emits this warning at startup. Successful writes report `completed_snapshot_write_bytes` per rank since process startup, including snapshot headers; this counter excludes failed writes and filesystem write amplification and does not measure physical NAND writes. Monitor the drive's SMART endurance counters to assess actual wear.

Set `DSV41_KV_IDLE_MIB` to cap the GPU allocations held for reuse after DeepSeek-V4.1 sequences finish. The limit applies to each rank. A value of `0` releases all idle KV allocations. The default retains up to four idle states.

At a prompt boundary, the full CUDA backend can reclaim unused allocator-pool memory when driver free memory falls below 1 GiB. It keeps a 256 MiB warm reserve and trims only when at least 128 MiB above that reserve is cached. This maintenance skips CUDA graph capture and pipeline-parallel execution. The reclaimed amount depends on completed frees and allocator page layout.

On the V100 fast attention path, `MISTRALRS_V100_DSV41_PACKED_INDEX_K=1` enables experimental packed storage for index keys. The scorer reconstructs the FP16 operands from the existing FP4 codes and scales. The default stores 256 bytes per expanded FP16 key row, and the packed layout uses 80 bytes per row.

`MISTRALRS_V100_DSV41_SHARED_INDEX_SCRATCH=1` enables experimental sharing of temporary index-score buffers between the two compression ratios. Candidate lists remain separate because later layers still use them. `MISTRALRS_V100_DSV41_INDEX_TILE_ROWS` selects 64, 128, or 256 prefill rows per index tile; the default remains 256. Smaller tiles reduce workspace but can add kernel launches. These paths need exact-output and peak-memory validation together before increasing resident expert capacity.

`MISTRALRS_V100_DSV41_SHARED_HC_INDEX_SCRATCH=1` additionally reuses the index-score backing for transient HC partials and unnormalized inputs. It requires shared index scratch and fast attention to be installed before the fast FFN backend. HC arrival counters and candidate lists remain separate. With hidden size 5120, 4096 HC rows and index stride 132097, the theoretical allocation reduction is 120 MiB at 256 index rows, 64.5005 MiB at 128 rows, and 32.2502 MiB at 64 rows. This option is off by default and awaits native GPU qualification; these allocation estimates are not measured peak-memory or speed improvements.

## Expert transfers

Set `MISTRALRS_V100_DSV41_BALANCED_PREFILL_HOT_ALIAS=1` with `MISTRALRS_V100_DSV41_BALANCED_TP=1` to try overlapping transfers of selected host experts with computation on resident experts. This experimental setting applies to prefill on layers with a device expert cache and is disabled by default.

Set `MISTRALRS_V100_DSV41_DECODE_DMA=1` to try CUDA DMA for cold expert fills during multi-token decode verification. This experimental setting applies to 2 to 6 rows with six experts per row outside CUDA graph capture. GPU cache assignment and the decode compute kernels stay unchanged. Each eligible host expert layer reads back 388 bytes of fill descriptors before copying into its existing GPU cache, so the additional synchronization must be included when comparing performance. The default is disabled; single-row decode and graph capture retain the existing fill path.

`MISTRALRS_V100_DSV41_CACHE_LAYER_SLOTS` accepts comma-separated `layer=slots` overrides for existing host expert caches. Startup validates the entire allocation against the original per-rank byte budget, including the actual three expert planes and cache metadata. Equal slot totals do not imply equal memory use. The default leaves the global cache size unchanged. Capture routes before choosing a redistribution; a replay predicts logical fill bytes and still needs an independent model performance comparison.

`MISTRALRS_V100_DSV41_MAPPED_HOST_EXPERTS=1` enables experimental mapped GGUF expert weights with two shared pinned transfer buffers per rank. Use the complete DeepSeek-V4.1-Flash-1017 model with balanced TP4, `ffn=fast,decode=eager,host-experts-from=30,host-cache=device,host-cache-slots=60,host-pages=base`, and `MISTRALRS_V100_DSV41_COLD_RING_DEPTH=0`. The buffers hold up to 234.14 MiB per rank. The initial GPU cache fill still reads the corresponding GGUF pages. Startup peak memory and serving throughput require native validation. This option is off by default.

`MISTRALRS_V100_DSV41_MAPPED_PREFILL_COALESCE=1` merges adjacent GPU destination slots when mapped host experts are copied during prefill. It uses the existing pinned buffers and copies the same weight bytes. This option is off by default.

`MISTRALRS_V100_DSV41_RESIDENT_PACKED_B192=1` enables an experimental resident expert path for eligible compact 4096-token prefill blocks with whole-expert overlap. It extends the packed path to experts with 129 to 192 routes while using the existing workspace. This option is off by default and requires native output and throughput validation.

