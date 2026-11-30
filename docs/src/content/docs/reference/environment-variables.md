---
title: Environment variables
description: Environment variables read by mistralrs at build time or runtime.
---

User-facing environment variables read by `mistralrs` or its build scripts. Standard Cargo build variables such as `OUT_DIR` and `TARGET` are omitted.

## Hugging Face

| Variable | Purpose |
|---|---|
| `HF_HOME` | Root of the Hugging Face cache. Default `~/.cache/huggingface`. |
| `HF_HUB_CACHE` | Hugging Face hub cache location. |
| `HF_TOKEN` | Auth token. Overrides any token saved by `mistralrs login` at `$HF_HOME/token`. |
| `HF_HUB_TOKEN` | Auth token fallback when `HF_TOKEN` is not set. |
| `HF_HUB_OFFLINE` | Set to `1`/`true`/`yes`/`on` to disable all Hugging Face Hub network calls. Files and listings are then served only from `$HF_HUB_CACHE`/`$HF_HOME/hub`, and a missing file errors out. Also skips the `mistralrs doctor` connectivity check. |

If `--token-source env:NAME` is used, mistral.rs reads the environment variable named by `NAME` as the token source.

For the offline workflow (pre-downloading models, local paths), see [run models](/guides/models/run-any-model/).

## Logging

| Variable | Purpose |
|---|---|
| `RUST_LOG` | Override the `tracing` log filter. Examples: `mistralrs_core=debug,tower_http=info`, `trace`. CLI users can usually use `-v` or `-vv` instead. |
| `MISTRALRS_DEBUG` | `MISTRALRS_DEBUG=1` enables extra debug-level engine tracing. |

## Quantization and loading

| Variable | Purpose |
|---|---|
| `MISTRALRS_NO_MMAP` | `MISTRALRS_NO_MMAP=1` loads safetensors without mmap. |
| `MISTRALRS_ISQ_SINGLETHREAD` | If set, runs [ISQ (in-situ quantization)](/reference/quantization-types/) single-threaded. |

## CPU runtime

| Variable | Purpose |
|---|---|
| `RAYON_NUM_THREADS` | Sets the default CPU worker count used by Candle and Rayon-backed CPU kernels unless a more specific variable is set. |
| `CANDLE_NUM_THREADS` | Sets Candle's CPU worker count. This overrides the fallback from `RAYON_NUM_THREADS` for Candle's own thread pools. |
| `CANDLE_CPU_MASK` | Linux only. Pins CPU worker threads to a cpulist such as `15-19` or `5-9,15-19`. If no explicit thread-count variable is set, the mask size also becomes the default worker count. |
| `CANDLE_CPU_AFFINITY` | Linux only. Set to `1` to try Candle's automatic high-capacity CPU affinity mask on heterogeneous CPUs. Default is off. |
| `CANDLE_BARRIER_POOL_SPIN_LIMIT` | Advanced CPU tuning. Overrides the spin count used by Candle's persistent barrier pool before worker threads park. |

See [CPU threads and affinity](/guides/perf/throughput-tuning/#cpu-threads-and-affinity) for examples.

## Sandbox

| Variable | Purpose |
|---|---|
| `MISTRALRS_SANDBOX` | `auto`, `on`, or `off`. Overrides the sandbox only when the resolved mode is `auto`; `on` and `off` in CLI/TOML win. See [sandbox reference](/reference/sandbox/). |

## Server and UI

| Variable | Purpose |
|---|---|
| `MCP_CONFIG_PATH` | [MCP (Model Context Protocol)](/guides/agents/connect-mcp-server/) client configuration path used when `--mcp-config` is not passed. |
| `KEEP_ALIVE_INTERVAL` | SSE (Server-Sent Events) keep-alive interval in milliseconds. Falls back to the default if missing or invalid. |
| `MISTRALRS_ALLOW_RUNTIME_LORA_UPDATING` | Set to `1`, `true`, `yes`, or `on` to enable runtime LoRA load and unload endpoints. Disabled by default; the read-only route remains registered, but the target model must have a dynamic LoRA runtime. See [LoRA adapters](/guides/customize/lora-adapters/#enable-http-mutation). |
| `MISTRALRS_LORA_ADAPTER_ROOT` | Canonical directory root allowed for runtime LoRA adapter paths. Use this whenever runtime LoRA updating is enabled in production. |
| `XDG_CACHE_HOME` | Base cache directory for web UI state. The UI uses `$XDG_CACHE_HOME/mistralrs`. |
| `HOME` | Fallback for web UI cache path when `XDG_CACHE_HOME` is not set. |

## CUDA acceleration

| Variable | Purpose |
|---|---|
| `MISTRALRS_CUDA_GRAPHS` | CUDA graph acceleration is enabled by default when supported. Set to `0`, `false`, `no`, or `off` to disable. See [CUDA graphs](/guides/perf/paged-attention/#cuda-graphs). |
| `MISTRALRS_W7_GPU_SAMPLE` | Opt-in single-stream greedy decode on CUDA: run the argmax on the device so only the token id crosses PCIe instead of the whole logits row. Off by default; batch sizes above one and non-greedy sampling keep the existing path. |
| `MISTRALRS_DFLASH_ADAPTIVE` | Enabled by default for automatic CUDA DFlash serving: use the full reserved depth for up to 8 live contexts and at most 3 drafts above that. Set to `0` or `false` to tune depth from measured throughput instead. Applies only when `--mtp-n-predict` is unset. |
| `MISTRALRS_DFLASH_ISQ` | ISQ type for DFlash drafter weights (`q4k`, `q6k`, ... or `none` for bf16); defaults to the target's in-situ quantization type. |
| `MISTRALRS_FLASHINFER_DECODE` | Disables FlashInfer decode acceleration when set to `0`, `false`, `no`, or `off`. Use only for compatibility troubleshooting. |
| `MISTRALRS_GDN_DECODE_KERNEL` | Overrides the CUDA GDN decode kernel for benchmarking or troubleshooting. Accepted values are `auto` (default), `baseline`, `cooperative`, `pipelined`, `vmajor4`, and `vmajor32`; an incompatible forced kernel returns an error. The value-major kernels need compute capability 8.0 or newer. |
| `MISTRALRS_GDN_PREFILL_KERNEL` | Overrides the CUDA GDN prefill kernel. Accepted values are `auto` (default), `vmajor1`, `vmajor2`, `vmajor4`, `vmajor8`, `legacy-chunked`, `cutile` (cuTile builds, head dim 128), and `flashinfer-sm90` (Hopper builds only). |
| `MISTRALRS_FP8_SM90_PROVIDER` | Selects the SM90 provider for compatible 128x128 blockwise FP8 weights. DeepGEMM decode is selected automatically on Linux with CUDA 12.8 or newer; set `cutlass` to disable it, or `deepgemm`/`auto` to select it explicitly. Kernels are prepared before graph capture, with clean CUTLASS fallback when JIT or cache preparation is unavailable. |
| `MISTRALRS_DEEPGEMM_CACHE_DIR` | Overrides the owner-private, content-versioned DeepGEMM cubin and JIT-header cache. Defaults below `XDG_CACHE_HOME`, then `~/.cache`. |
| `MISTRALRS_DEEPGEMM_NVCC` | Path to the `nvcc` executable used only when a DeepGEMM kernel is absent from the cache. A populated cache does not require runtime `nvcc`. |
| `MISTRALRS_NO_MLA` | Disables MLA acceleration for DeepSeek V2/V3 when set to `1`. Use only for compatibility troubleshooting. |
| `MISTRALRS_GGUF_AFFINE_BACKEND` | Set to `on` to speed up GGUF matmuls at batch sizes of 8 or more. Off by default because it keeps a second copy of the quantized weights, taking that memory from the KV cache. Worth enabling for production serving with high concurrency. |
| `MISTRALRS_V100_GGUF_Q4_CHUNKS_MB` | Experimental SM70 packed-GGUF decode cache budget in MiB, per model-loading context and CUDA context. Unset or `0` disables it. For example, `512` permits up to 512 MiB of additional Q4_K weight layouts for an already enabled dense GEMV backend. Allocated at model load; canonical weights remain available for prefill and embeddings. |
| `MISTRALRS_V100_I8_GQA2` | Experimental SM70 I8G64 decode with two query heads sharing reconstructed K/V. Disabled by default; only `1` or `true` enables it. Requires `MISTRALRS_W7_DECODE_PIPE=1` or `true`, D256, six query heads, one KV head, batch 1-4, 128-512 partitions and both K/V cache pointers aligned to 8 bytes. Otherwise the existing dispatch is used. Partitions contain 512 tokens; these bounds describe a dispatch bucket rather than exact context lengths. Full-model logits, task quality and serving-performance acceptance remain pending. This switch does not enable I8G64 CUDA graph capture. |
| `MISTRALRS_V100_PREFIX_CHECKPOINTS_MB` | Experimental V100 hybrid prefix-cache retained snapshot budget in MiB per manager. Unset or `0` preserves the existing single-checkpoint policy. A positive budget defaults to grid-only checkpoints, retaining up to five adaptive anchors plus the last complete natural chunk, without splitting the final prompt tail. The measured profile uses `512`, `MISTRALRS_V100_PREFIX_FINE_CHECKPOINTS=0` and `MISTRALRS_V100_LONG_CHUNK=8192`. Owners remain limited by `--prefix-cache-n`; byte/KV pressure can evict entries. One incoming snapshot is reserved outside the retained-byte limit. Only the C1 32K numerical gate has passed; broader acceptance is pending. |
| `MISTRALRS_V100_PREFIX_FINE_CHECKPOINTS` | With a positive checkpoint budget, `0` or unset selects grid-only scheduling; `1` restores the experimental fine 64-aligned tail checkpoint. The fine mode changes prefill segmentation and failed the recorded strict numerical gate. Budget `0` remains unchanged regardless of this variable. |
| `MISTRALRS_V100_LONG_CHUNK` | Long-prompt chunk override in tokens. Use `8192` for the measured grid-only profile; it also clears the automatic 16K very-long tier. With no override, that tier can make the conservative grid-capture guard decline snapshots, as observed in the initial V9 run. `0` disables the long-prompt override. Fixed8K changes the former 128K cold 16K-chunk geometry, so quality and timing require separate measurements. |
| `MISTRALRS_V100_GDN_PREFILL_PAD256` | Experimental GDN projection diagnostic; unset or `0` disables it, and `1` pads qualifying single-batch F16 SM70 prefill calls with 9-256 tokens to 256 projection rows, then trims qkv/z/a/b before convolution and recurrent state updates. Requires split GGUF qkv/z projections without active dynamic LoRA or calibration. Decode, speculation, Q2 fallback and prequantized input retain their existing paths. Numerical, quality and performance acceptance remain unverified. |
| `MISTRALRS_V100_LOGIT_AUDIT_DIR` | Diagnostic directory for full CPU sampler scores before penalties, bias and constraints. Unset disables recording. Scoring requests need `logprobs=true` to reach this path; GPU timing from this diagnostic profile is not comparable to GPU sampling. Records contain F32 little-endian scores, token-history hashes and metadata. |
| `MISTRALRS_V100_LOGIT_AUDIT_MAX` | Maximum recorded score vectors per process, default `32`. Requires `MISTRALRS_V100_LOGIT_AUDIT_DIR`. |
| `MISTRALRS_V100_LOGIT_AUDIT_TARGETS_FILE` | Diagnostic teacher-forcing JSON file, read before each CPU sample. JSON `null` disables forcing; otherwise provide `prompt_token_ids_sha256` and `token_ids`. Raw scores are recorded before masking to the requested token. Requires the audit directory and identical target-file access on every TP rank. Keep unset for ordinary generation and task-quality evaluation. |
| `MISTRALRS_V100_ACTIVATION_AUDIT_DETAIL_TAIL_ROWS` | Optional activation-audit detail window, from `1` (default) to `256` rows. Requires `MISTRALRS_V100_ACTIVATION_AUDIT_DIR`, selected `MISTRALRS_V100_ACTIVATION_AUDIT_POSITIONS` and `MISTRALRS_V100_ACTIVATION_AUDIT_DETAIL_LAYER`. Captures only the selected layer's logical query tail, excluding padding. Values above `1` add schema-v2 row ranges, absolute/native positions and layout metadata. Embedding, all 64 residual taps and final normalization remain single-row captures. This diagnostic adds readbacks and is unsuitable for performance measurements. |
| `MISTRALRS_MOE_BACKEND` | Overrides the MoE experts backend. `fused` (also `native`, `legacy`, `wmma`) selects the fused CUDA kernels, `cutile` the cuTile grouped GEMM, `cutlass` the CUTLASS grouped GEMM, and `fast` the gather-based path used on Metal, CPU, and ISQ. Unset, the fastest eligible backend is chosen; on cuTile builds, checkpoints whose experts carry 128x128 block-FP8 scales use the cuTile blockwise FP8 grouped GEMM unless `fast` is forced. |
| `MISTRALRS_CUTILE_TUNE` | Controls the cuTile kernel autotuner that runs during warmup on cuTile builds. `auto` (default) reuses a persisted tuning record whose provenance (kernel source, GPU architecture, candidate set) matches and measures candidate configs for each registered kernel shape (MoE experts, FP8 GEMMs, routed LoRA) otherwise, `force` re-measures, and `off` uses the built-in policies. |
| `MISTRALRS_CUTILE_TUNE_CACHE` | Directory holding the autotuner's records, one JSON file per kernel, shape, and GPU model. Defaults to `cutile_tune` under `XDG_CACHE_HOME/mistralrs`, then `~/.cache/mistralrs`. |
| `CUDA_TOOLKIT_PATH` | CUDA toolkit root used by cuTile for headers, `tileiras`, and Tile IR bytecode compatibility. Recommended when multiple CUDA toolkits are installed. |
| `CUTILE_TILEIRAS_PATH` | Path to a specific `tileiras` executable. Takes precedence over `CUDA_TOOLKIT_PATH` and automatic discovery. |
| `CUTILE_SETUP_DIAGNOSTICS` | Set to `1` to print cuTile toolkit and `tileiras` discovery diagnostics. |
| `CUTILE_JIT_LOG` | Set to `1` to print cuTile JIT and persistent-cache diagnostics. |
| `CUTILE_JIT_TIMING` | If set, prints per-stage cuTile compilation timings and bounds-check placement counts. |
| `CUTILE_BYTECODE_VERSION` | Advanced override for the emitted Tile IR bytecode version, such as `13.2`. Normally inferred from the selected toolkit or `tileiras`. |

## Multi-GPU and multi-node

| Variable | Purpose |
|---|---|
| `MISTRALRS_NO_NCCL` | Disables NCCL for single-machine multi-GPU inference when set to `1`. Also set this for ring deployments when the binary includes NCCL. |
| `MISTRALRS_MN_GLOBAL_WORLD_SIZE` | Total NCCL tensor-parallel world size across nodes. Presence of this variable enables multi-node NCCL mode. |
| `MISTRALRS_MN_LOCAL_WORLD_SIZE` | Local NCCL tensor-parallel size contributed by each node. |
| `MISTRALRS_MN_HEAD_NUM_WORKERS` | Set on the head node: number of worker nodes. |
| `MISTRALRS_MN_HEAD_PORT` | Set on the head node: listening port for worker connections. |
| `MISTRALRS_MN_WORKER_SERVER_ADDR` | Set on worker nodes: address of the head node. |
| `MISTRALRS_MN_WORKER_ID` | Set on worker nodes: worker index (0-based). |
| `RING_CONFIG` | Path to the ring backend JSON config. Setting it selects the ring backend when built with the `ring` feature. If the binary also has `nccl`, set `MISTRALRS_NO_NCCL=1` as well. |

See the [distributed inference guide](/guides/perf/distributed-inference/) for use.

## GPU memory

| Variable | Purpose |
|---|---|
| `MISTRALRS_IGPU_MEMORY_FRACTION` | Overrides the memory budget on CUDA integrated GPUs, such as DGX Spark, as a fraction of system memory. The default is available RAM minus 1 GiB, with the KV cache capped to the model context length. |

## Build-time

These are read by build scripts, not at runtime.

| Variable | Purpose |
|---|---|
| `MISTRALRS_METAL_PRECOMPILE` | `MISTRALRS_METAL_PRECOMPILE=0` skips Metal kernel precompilation at build time; kernels are compiled at runtime on first use. Also accepts `false`, `no`, and `off`. |
| `MISTRALRS_METAL_PLATFORMS` | Limits which Metal platform metallibs are precompiled. Accepts comma-separated `macos`, `ios`, `tvos`, or `all`; defaults to all platforms. For local macOS development, use `MISTRALRS_METAL_PLATFORMS=macos`. |
| `CUDA_NVCC_FLAGS` | Extra compiler options passed to CUDA builds. |
| `MISTRALRS_INSTALL_TAG` | Pins the installers to a specific release tag (e.g. `v0.9.2`): the prebuilt is downloaded from that release, and a source build checks out that git tag. Default is the latest stable release (prebuilt) or latest `master` (source). |
| `MISTRALRS_INSTALL_FROM_SOURCE` | `MISTRALRS_INSTALL_FROM_SOURCE=1` makes the shell and PowerShell installers skip the prebuilt download and build from the latest `master` (bleeding edge) instead of the latest stable release. |
| `MISTRALRS_INSTALL_NCCL` | `MISTRALRS_INSTALL_NCCL=1` forces the shell and PowerShell installers to add the `nccl` feature for CUDA builds even if NCCL is not detected. |
| `MISTRALRS_INSTALL_NO_NCCL` | `MISTRALRS_INSTALL_NO_NCCL=1` makes the shell and PowerShell installers skip the `nccl` feature. |
| `MISTRALRS_INSTALL_ALLOW_CUDA_MISMATCH` | `MISTRALRS_INSTALL_ALLOW_CUDA_MISMATCH=1` lets a source build continue when local `nvcc` is newer than the CUDA version reported by the NVIDIA driver. |
| `MISTRALRS_INSTALL_YES` | `MISTRALRS_INSTALL_YES=1` auto-confirms every installer prompt (non-interactive installs for CI/containers; used by `mistralrs update`). |
| `MISTRALRS_INSTALL_IGNORE_FFMPEG` | `MISTRALRS_INSTALL_IGNORE_FFMPEG=1` skips the installer's FFmpeg step, leaving any existing FFmpeg untouched. |
| `MISTRALRS_GIT_REVISION` | Git revision embedded in the binary by the build script. |

## Internal

Not intended for direct use.

| Variable | Purpose |
|---|---|
| `__MISTRALRS_DAEMON_INTERNAL` | Set by the engine on spawned worker processes. |
