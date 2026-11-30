---
title: GGUF compatibility
description: Model families, multimodal projectors, and storage formats supported for GGUF files.
---

This page is the compatibility reference for GGUF models. For commands and workflows, see
[Run GGUF models](/guides/models/run-gguf/).

## Text model families

The `GGUF architecture` column is the value stored in the file's `general.architecture` metadata.
Fine-tunes and model sizes within a family use the same entry.

| Model family | GGUF architecture |
|---|---|
| Llama, Mistral, Mixtral | `llama` |
| Mistral 3 text weights | `mistral3` |
| Gemma | `gemma` |
| Gemma 2 | `gemma2` |
| Gemma 3 text weights | `gemma3` |
| Phi-2 | `phi2` |
| Phi-3 and Phi-3.5 | `phi3` |
| Phi-3.5 MoE | `phimoe` |
| Qwen2 and Qwen2.5 | `qwen2` |
| Qwen3 | `qwen3` |
| Qwen3 MoE | `qwen3moe` |
| Qwen3-Next and Qwen3-Coder-Next | `qwen3next` |
| Qwen3.5 and Qwen3.6 dense | `qwen35` |
| Qwen3.5 and Qwen3.6 MoE | `qwen35moe` |
| StarCoder2 | `starcoder2` |
| DeepSeek-V2, DeepSeek-V3, DeepSeek-R1 (non-distill), GLM-4 MoE Lite | `deepseek2` |
| GLM-4 dense | `glm4` |
| GLM-4 MoE | `glm4moe` |
| SmolLM3 | `smollm3` |
| Granite dense | `granite` |
| Granite MoE | `granitemoe` |
| Granite hybrid | `granitehybrid` |
| GPT-OSS | `gpt-oss` |
| Hunyuan dense | `hunyuan-dense` |
| Hunyuan MoE | `hunyuan-moe` |
| LFM2 and LFM2.5 dense | `lfm2` |
| LFM2 and LFM2.5 MoE | `lfm2moe` |

Some GGUF architectures cover more than one model family. Repository files and GGUF metadata are
used together to select the family. For a standalone file that cannot be identified unambiguously,
pass the original model with `--tok-model-id`.

GLM GGUFs configured for multimodal input are not supported as text-only models.

## Multimodal model families

Multimodal GGUF requires a compatible companion projector. Depending on the family, the loader may
also need the original configuration or processor assets. Repository loading selects supporting
files when the repository and GGUF metadata identify them unambiguously. The direct local
`-f /path/model.gguf` shorthand also selects an unambiguous projector stored beside the model.

| Model family | GGUF architecture |
|---|---|
| Gemma 3 | `gemma3` |
| Gemma 3n | `gemma3n` |
| Gemma 4 dense and MoE | `gemma4` |
| Idefics3 and SmolVLM | `llama` |
| Mistral 3 and Pixtral | `mistral3` |
| Llama 4 | `llama4` |
| LFM2-VL and LFM2.5-VL | `lfm2` |
| Muse Glimmer | `muse-glimmer` |
| Qwen2-VL and Qwen2.5-VL | `qwen2vl` |
| Qwen3-VL | `qwen3vl` |
| Qwen3-VL MoE | `qwen3vlmoe` |
| Qwen3.5 and Qwen3.6 multimodal dense | `qwen35` |
| Qwen3.5 and Qwen3.6 multimodal MoE | `qwen35moe` |

Input modalities depend on the model. A listed family does not imply that every checkpoint accepts
image, audio, and video. Use the model card and [multimodal input guide](/guides/models/multimodal-input/)
for its supported request types.

Multimodal Qwen3.5 and Qwen3.6 accept image and video input, but not audio. Gemma 4 accepts
image/video and audio when the matching components are present in the model configuration and
projector files.

Muse Glimmer GGUFs require a companion `muse-glimmer` projector. Current published GGUF
repositories also require `--tok-model-id meta-models/Muse-Glimmer-30B` because they do not carry
enough base-model configuration metadata for standalone loading. Image input is supported. Video
input is rejected because the llama.cpp conversion irreversibly sums each pair of temporal patch
weights in the projector.

The `gemma3n`, `gemma4`, `llama4`, `qwen2vl`, `qwen3vl`, and `qwen3vlmoe` architectures always need a
projector. Architectures that appear in both tables above, including `gemma3`, `llama`, `mistral3`,
`lfm2`, `qwen35`, and `qwen35moe`, load as text models when no projector is supplied.

## Storage formats

mistral.rs accepts GGUF files using the following storage types. A file can mix types, as common
`_K_M` and `_K_S` artifacts do.

| Category | Supported storage types |
|---|---|
| Floating point | `F32`, `F16`, `BF16` |
| Legacy block quants | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| GPT-OSS | The GPT-OSS MXFP4 representation |
| Experimental CPU / SM70 IQ | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| Experimental CPU / SM70 scalar | `Q2_0` (dtype 42, 64-element blocks) |

IQ storage is preserved in a packed backend independent of Candle's QTensor enum.
CPU has a correctness reference; CUDA execution requires the `v100` feature and an
enabled SM70 backend. Other CUDA devices and Metal produce a capability error.
IQ loading does not provide IQ ISQ creation, UQFF export, LoRA merging, or automatic
IQ projector selection. Other storage types not listed above and big-endian GGUF
files are unsupported.

## Feature compatibility

| Capability | GGUF support |
|---|---|
| Local exact-file loading | Yes, with `-f` |
| Hugging Face exact-file loading | Yes, with `-m` and `-f` |
| Automatic artifact selection | Yes, with `-m` and `--quant` |
| Tokenizer and chat-template discovery | From embedded GGUF metadata or supplied model assets |
| Multimodal projector discovery | From an unambiguous GGUF repository, or an adjacent projector with the direct local `-f` shorthand |
| Serving, tool calling, and agents | Same runtime paths as other loads; checkpoint and chat-template support still apply |
| Dynamic LoRA | Language-model adapters for compatible rotary layouts; adjacent-RoPE layouts are rejected |
| Multimodal LoRA | Language-model adapters only; projector, vision, and audio adapters are not supported |
| Legacy static LoRA | Text GGUF with the `phi3` architecture; not supported with multimodal GGUF |
| X-LoRA | Text GGUF with the `phi3` architecture; not supported with multimodal GGUF |
| ISQ requantization | Yes, for compatible weights selected with `-f` |
| Offline loading | Yes, when every required file is local or cached |

Dynamic LoRA is currently rejected for native GGUF architectures that store Q/K features in
adjacent rotary order: `llama`, `mistral3`, `deepseek2`, `glm4`, `smollm3`, `granite`,
`granitemoe`, `granitehybrid`, `llama4`, and `muse-glimmer`. This also covers multimodal models
routed through those architectures, including Idefics3, Mistral 3/Pixtral, Llama 4, and Muse
Glimmer. Base-model loading is unaffected.

GGUF support covers text generation and the multimodal families listed above. GGUF is not a
loading format for embedding, speech, diffusion, or image-generation pipelines.

## Inspect a checkpoint before loading

From a source checkout, generate a CPU-only storage inventory without constructing a model:

```bash
cargo run -p mistralrs-quant --example gguf_inventory --locked -- /models/model.gguf --tp-size 4 --sha256 --output inventory.json
```

Pass every shard filename for a split checkpoint. The report lists tensor shapes, storage types,
byte counts, name-inferred roles, and candidate tensor-parallel cuts. A block-aligned candidate
does not verify model bindings, replicated heads, or runtime backend support. Optional Q8 checks
compare sampled F16 reconstruction bits with Candle and verify lossless plane packing.
`--q8-sample-blocks 0` disables these checks; the default checks up to four blocks per Q8 tensor.

For a previously captured GGUF header prefix, use `--header-only`. This mode reports metadata
without validating tensor contents, full-file hashes, storage bounds, or the complete shard set.
It rejects truncated headers and cannot perform weight checks. Inspecting an IQ type does not
enable IQ model execution or change the storage support listed above.

## Experimental SM70 Q8 execution

The `v100` feature exposes a developer Q8 operator API with F16 activations, F16
weight reconstruction, FP32 accumulation, and F16 output. It provides a Volta MMA
kernel and a bounded dequantization/cuBLAS reference route. Native GGUF model
loading can select this path explicitly; the default remains the existing
Q8 implementation. IQ uses the separate packed backend described below.

Set `MISTRALRS_V100_GGUF_Q8=reference` or `auto` before loading a native GGUF
model built with the `v100` feature. `reference` uses the new reference route for
Q8 projections. `auto` also admits the P2-qualified MMA shapes below. Unset the
variable, or use `legacy`, for existing GGUF execution. `MISTRALRS_V100=0` also
keeps the existing path. Explicit new modes require SM70 devices.

The native path prepares final TP shards after GGUF structural transforms. Q8
embeddings and projections share compressed GPU planes, while original blocks
remain on the host. Each source/context/stream shares an 8 MiB workspace. Eligible
row-parallel projections retain FP32 partials through NCCL and convert after the
reduction; their F16-only push reduction and MMA variants use the compatible
reference route. Active dynamic LoRA retains its existing collective behavior.
Rank-3 Q8 expert stacks are rejected in the new mode.

These modes select a different activation-precision contract from legacy Q8_1
activation quantization. Operator measurements do not admit automatic model
routing or establish a serving speedup.

Build and run its operator checks on an SM70 development GPU:

```bash
cargo test -p mistralrs-quant --features v100 --test gguf_v100 --locked -- --test-threads=1
cargo run -p mistralrs-quant --features v100 --example gguf_v100_bench --locked -- --benchmark --output q8-operators.json
```

The operator's automatic MMA selection covers measured N=2560, K=160/640, and
M=1/2/4/8 shapes with aligned contiguous F16 input. Other shapes use the compatible
reference route. Model reference execution also caps its N tiles at 256 rows;
the standalone operator retains its original budget-based tile selection.
Qualification must name the checkpoint, TP size, attention configuration, and
graph mode; operator coverage alone does not qualify those combinations.

The pinned Qwen3-0.6B-Q8_0 development checkpoint passes model checks at TP1/2/4
with `MISTRALRS_V100_FLASH_PREFILL=0`. Final TP1 serving passes, while TP4
dynamic graph serving still fails its large-margin first-divergence gate.
Default Flash Prefill does not pass that checkpoint's TP4 cross-rank logits L2
gate. Use `MISTRALRS_CUDA_GRAPHS=0` together with the explicit attention setting
for the passing TP4 eager configuration. These
small-model results do not qualify other checkpoints, IQ weights, long contexts,
or a model throughput improvement.

## Experimental packed IQ execution

Select an exact artifact with `--quant IQ3_S`, `--quant IQ4_XS`, or `-f`.
Numeric choices such as `--quant 4` retain their Q/K preference; an IQ-only
repository asks for an explicit IQ name. A filename can contain several storage
types, so the archive's actual tensor descriptors determine execution.

The packed backend provides dense projections, selected-expert gather and
selected-row embeddings. Structural row slices, concatenation, row permutations,
stacking and row-preserving reshapes keep the original codes and scales. TP cuts
inside an IQ block retain its complete boundary block and a logical K offset,
without requantizing. Unsupported arithmetic projection transforms fail instead
of silently expanding a whole weight tensor.

SM70 dense projections use bounded F16 reconstruction stored exactly in FP32
tiles, then strict FP32 GEMM and explicit F16 output conversion. A source shares
an 8 MiB decode/BLAS workspace per CUDA context and stream. Routed experts use
direct packed decoding and FP32 dot products; embeddings decode selected rows.
Mixed IQ archives also route Q4_K/Q5_K/Q6_K through this F16-operand backend to
avoid a legacy activation-quantized output head. For mixed Q8 tensors, select
`MISTRALRS_V100_GGUF_Q8=reference` for the compatible F16 Q8 contract.

Row-parallel dense projections expose FP32 partials. There is no persistent
expanded weight bank. Original compressed host and GPU bytes are separate
allocations; partial boundary blocks add TP storage overhead. Temporary input
casts and FP32 outputs depend on activation shape. Graph owners retain weights,
workspace and temporary tensors through replay, and that retention must be
included in graph memory budgets.

The complete 83,617,662,656-byte IQ3_S checkpoint from
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, revision
`ed59f92082b1e93c0e96d60a8b11aab089b52f09`, passes the native text-model
reference profile on four 32 GiB V100s. Both complete shards have verified SHA256
hashes. The test loads all 48 layers and the CPU-mapped PLE table, runs three
prompts with cached decoding, and checks identical logits across all four ranks.
An independent reference rerun also matches every saved logit exactly.
Use `MISTRALRS_V100_GGUF_IQ=reference`, `MISTRALRS_V100_GGUF_Q8=reference`,
`MISTRALRS_V100_FLASH_PREFILL=0`, `MISTRALRS_CUDA_GRAPHS=0` and NCCL without push
reduction for this profile. The tested prompts contain 19-25 tokens, followed by
up to 32 decode steps; this does not qualify long contexts, vision, serving graphs
or other TP sizes.

The explicit `MISTRALRS_V100_GGUF_IQ=tensorcore` candidate is under evaluation.
It retains compressed weights, uses SM70 MMA for small dense and routed expert
projections, and bounded F16 tiles for larger dense batches. Operator tests and
Tensor Core instruction measurements have passed, but its full-model logits
currently fail the frozen accuracy gate. It is not admitted for this model.
A narrower profile, `MISTRALRS_V100_GGUF_IQ=tensorcore-experts` with
`MISTRALRS_V100_GGUF_IQ_TYPES=IQ4_NL,Q2_0`, uses guarded expert down projections
and retains reference execution elsewhere. It passes all 276 full-model logit
comparisons exactly. Its resident decode speedup is about 0.5%, below the 5%
admission gate. Earlier head-MMA and strict-cache candidates also miss that gate.

The explicit `MISTRALRS_V100_GGUF_IQ=tensorcore-decode` profile with
`MISTRALRS_V100_GGUF_IQ_TYPES=IQ4_NL,Q2_0,Q6_K` now passes the pinned checkpoint's
TP4 model and performance gates. It combines guarded expert-down MMA, a
coalesced FP32 Q6_K M=1 output-head GEMV and strict dense decode graphs. Every
decoded weight coefficient retains its original F16 reconstruction. The head
uses four FP32 accumulators and SIMD execution at M=1; FP32 partials and larger
head batches retain their compatible paths. The operator's dense graphs keep
the original 256-row FP32 GEMM order and fuse input conversion into the first
decode tile. Outer model CUDA graphs remain disabled in this profile.

`MISTRALRS_V100_GGUF_IQ=tensorcore-decode-gemv` is an unqualified candidate that
adds a single-token GEMV for dense Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS projections with
F16 output. It keeps the same F16 coefficient reconstruction, and only changes
the FP32 summation order. Row-parallel FP32 partials and multi-token batches
keep the strict path.

`MISTRALRS_V100_GGUF_IQ=tensorcore-decode-gemv-experts` adds format-specialized
kernels for routed gate/up experts in IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS. Calls with fewer
than 64 tokens run one block per route. Larger calls group the routes by expert
and decode each tile once per eight routes.

`MISTRALRS_V100_GGUF_IQ=tensorcore-gemv-all` is an unqualified candidate. It
extends the dense GEMV to FP32 partials and to batches of up to 8 tokens. Each
token keeps the single-token summation order, so a GEMV output does not depend on
the batch composition. The same holds for grouped versus per-route experts.

The native GGUF loader reads `MISTRALRS_V100_GGUF_IQ` and
`MISTRALRS_V100_GGUF_IQ_TYPES` once when it opens the archive. Unknown profile or
format names fail that load, and later changes do not affect an open loader.

Ten paired ABBA blocks pass all 11,592 rank/case/step comparisons, with maximum
normalized logit L2 1.849e-5, absolute error 0.0078125 and zero predicted-token
or large-margin flips. Decode geometric mean speedup is 1.25879, with 95% paired
block interval [1.13202, 1.40512]; warm prefill is 1.07057 [1.02229, 1.12631].
The shared host shows substantial variance. These results describe matched
model-forward measurements with benchmark-only reference banks resident. A
separate process with one compressed bank passes all numeric checks and peaks
at 18,165 MiB per GPU maximum. It does not establish a serving throughput claim.
Keep the same reference-Q8, eager-attention, NCCL and short-context settings
listed above. Qualification uses `CUDA_MODULE_LOADING=LAZY` and clears the
preload-library experiment. Reference remains the default backend.

Run the portable and hardware checks separately:

```bash
cargo test -p mistralrs-quant --test gguf_iq
cargo test -p mistralrs-quant --features v100 --test gguf_iq -- --test-threads=1
```
