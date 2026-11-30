# Third-Party Notices

mistral.rs is licensed under the MIT License (see [LICENSE](LICENSE)). Some source files of the SM70 (Volta / V100)
port contain portions adapted from the third-party projects listed below. Those portions remain under their original
licenses, whose notices are reproduced or referenced here. The entries below identify adaptations and generated inputs.
Binary distributions that include these CUDA kernels should ship
this file and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) with the binaries.
Portable archives also carry the full GGML notice in `LICENSES/GGML.txt`, the NCCL
2.27.5 BSD license in `LICENSES/NCCL-2.27.5.txt`, and the CUDA 12.8 agreement in
`LICENSES/CUDA-12.8.txt`. The optional runtime archive includes the same notices
and licenses alongside the unmodified CUDA and NCCL libraries.

This file only covers code adapted for the SM70 port. It does not list other third-party code in the repository,
such as the vendored sources under the `third_party/` directories, which ship their own license or notice files.

## Upstream projects

- 1Cat-vLLM, https://github.com/1CatAI/1Cat-vLLM, commit `615710ae5106beeeab87950599fff28977e92962` unless an
  entry below names another commit, Apache License 2.0.
- flash-attention-v100, vendored in 1Cat-vLLM as the `flash-attention-v100/` directory (original project
  https://github.com/ai-bond/flash-attention-v100), used as vendored at the 1Cat-vLLM commit of each entry,
  BSD 3-Clause License, Copyright (c) 2025, D.Skryabin.
- v100-skinny, https://github.com/dnv2003/v100-skinny, reached through 1Cat-vLLM (revision not recorded upstream),
  MIT License, Copyright (c) 2026 v100-skinny contributors.
- sglang-V100, https://github.com/haohervchb/sglang-V100 (a fork of SGLang), reached through 1Cat-vLLM, which cites
  revision `845b9fdf7a7e`, Apache License 2.0, Copyright 2023-2024 SGLang Team.

## Adapted files

### GGUF IQ readers, kernels, and codebooks

- Upstream: llama.cpp, https://github.com/ggml-org/llama.cpp, commit
  `bed0a856606ee4a24a164066f73d2379447033f5`, `ggml/src/ggml-common.h`
  and `ggml/src/ggml-quants.c`.
- License: MIT; the full upstream notice is retained in
  `mistralrs-quant/third_party/gguf/LLAMA-LICENSE` and must accompany distributions.
- Files: `mistralrs-quant/src/gguf/codecs/iq.rs`,
  `mistralrs-quant/src/gguf/codecs/k_quants.rs`,
  `mistralrs-quant/kernels/v100/v100_gguf_iq.cu`,
  `mistralrs-quant/kernels/v100/v100_gguf_iq_tables.cuh`, and
  `mistralrs-quant/third_party/gguf/iq-codebooks.bin`.
- Changes: checked Rust readers and SM70 execution preserving source codes, scales,
  and F16 reconstruction. Generated tables retain the original little-endian bytes.
  Source and independent fixture hashes are recorded in `third_party/gguf/SOURCE.toml`
  and `tests/fixtures/gguf/iq/manifest.json` under `mistralrs-quant`.
- The register MMA mapping in `v100_gguf_iq.cu` also adapts the Apache-2.0
  Q8 kernel described below. Its original packed IQ readers retain the MIT notice;
  the adapted MMA mapping retains the vLLM copyright and Apache-2.0 notice.
  Local execution adds lossless byte tiling, bounded deterministic split-K and
  guarded reference sums near F16 rounding boundaries.

### `mistralrs-quant/kernels/v100/v100_gguf_q8.cu`

- Upstream: 1Cat-vLLM, commit `6f3557c973b4602905037e086fd4acba9b0d867f`, file
  `csrc/sm70_turbomind/ops/gguf_dense_segments_sm70.cuh`.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt));
  Copyright contributors to the vLLM project.
- Changes: Q8-only C ABI port with four warps, one projection, and split-K=1;
  removes Torch integration, multi-format and split-K dispatch while retaining
  signed F16 reconstruction and FP32 SM70 MMA mapping. Provenance is recorded in
  `mistralrs-quant/third_party/gguf/SOURCE.toml`.

### `mistralrs-quant/src/gguf/codecs/affine.rs`

- Upstream: 1Cat-vLLM, commit `6f3557c973b4602905037e086fd4acba9b0d867f`, file
  `vllm/model_executor/layers/quantization/gguf_dense_hmma_formats.py`.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt));
  Copyright contributors to the vLLM project.
- Changes: Q8-only Rust port of signed-code reconstruction and the lane-major plane layout,
  with checked dimensions, explicit endianness, and lossless unpacking. Independent reference
  fixture hashes and file provenance are recorded in `mistralrs-quant/third_party/gguf/SOURCE.toml`.

### `mistralrs-paged-attn/src/cuda/v100/flash_prefill.cu`

- Upstream: flash-attention-v100 as vendored in 1Cat-vLLM, file `flash-attention-v100/kernel/fused_mha_forward_paged.cu`
  at commit `615710ae5106beeeab87950599fff28977e92962`.
- License: BSD 3-Clause License, Copyright (c) 2025, D.Skryabin (the `flash-attention-v100/LICENSE` file of
  1Cat-vLLM; full text below). The upstream source file has no per-file license header; the 1Cat-vLLM repository as
  a whole is licensed under the Apache License 2.0.
- Changes: modified for mistral.rs (SM70 port). Only the generic fp16 path is kept (no torch, fp8, low-smem, split-kv
  or pipeline variants); it is exposed through a C ABI and was later extended in mistral.rs, for example with a
  block-sparse selection bitmap and output accumulators kept in registers.

### `mistralrs-quant/kernels/v100/v100_nvfp4_moe.cu`

- Upstream: 1Cat-vLLM at commit `615710ae5106beeeab87950599fff28977e92962`, the SM70 QPN kernels in
  `csrc/sm70_turbomind/ops/` (mainly the M=1 kernel in `mxfp4_qpn_m1_sm70.cu`, plus `nvfp4_qpn2_sm70.cu`): the
  lane-major quadpair-N weight layout for `mma.m8n8k4`, the e2m1 and e4m3 decode, and the split-K M=1 dataflow.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). Notice retained from the upstream
  files: "Copyright contributors to the vLLM project".
- Further upstream: according to 1Cat-vLLM, the quadpair-N m8n8k4 layout is derived from v100-skinny
  (https://github.com/dnv2003/v100-skinny), MIT License, Copyright (c) 2026 v100-skinny contributors. The MIT notice
  that 1Cat-vLLM retains in `csrc/sm70_turbomind/ops/LICENSE.v100-skinny` is reproduced below.
- Changes: modified for mistral.rs (SM70 port). Rewritten for NVFP4 W4A16 routed experts (e4m3 block scales, f32
  per-row global scales) without torch, exposed through a C ABI, and extended with further mistral.rs MoE kernels.

### `mistralrs-quant/kernels/v100/v100_push_allreduce.cu`

- Upstream: 1Cat-vLLM at commit `615710ae5106beeeab87950599fff28977e92962`, the SM70 one-shot push all-reduce in
  `csrc/custom_all_reduce.cuh` (`sm70_cross_device_reduce_1stage_push`): 16-byte packs written straight into every
  peer's IPC buffer, the reserved f16 NaN `0x7f7f` as the empty-slot sentinel (inputs holding it are sent as
  `0x7e00`), and two slot sets alternated per CTA.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). The upstream file carries no
  per-file copyright header.
- Further upstream: the upstream code states that it is "Adapted from SGLang-V100's SM70-capable one-shot push
  collective at haohervchb/sglang-V100@845b9fdf7a7e" (https://github.com/haohervchb/sglang-V100, Apache License 2.0,
  Copyright 2023-2024 SGLang Team).
- Changes: modified for mistral.rs (SM70 port). Generalized to up to 8 ranks, exposed through a C ABI, and extended
  with a packet region for all-gathers fused into other kernels.

### `mistralrs-core/src/cuda/v100/hc_mix.cu`

- Upstream: 1Cat-vLLM at commit `615710ae5106beeeab87950599fff28977e92962`, the sharded hyper-connection up-mix with
  an in-kernel push to peers in `csrc/custom_all_reduce.cu` (`sm70_qwen38_hc_up_mix_push`): each result is sent as a
  32-bit packet holding a 16-bit generation tag above the f16 value, into one of two slots chosen by the generation
  parity, and peers poll until the tag matches.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). The upstream file carries no
  per-file copyright header.
- Changes: modified for mistral.rs (SM70 port). Generalized shapes, token counts and world sizes, and exposed through
  a C ABI.

### `mistralrs-core/src/cuda/v100/qsa_indexer.cu`, `mistralrs-core/src/v100/qsa_indexer.rs`

- Upstream: 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), its SM70 QSA indexer and top-k
  (`vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `csrc/qsa_lexicographic_topk.cuh`): a bounded score workspace per query
  sub-block, and a radix top-k that keeps ties at the lower block and emits blocks in ascending order.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
- Changes: modified for mistral.rs (SM70 port). Scoring is a WMMA kernel with the relu and head sum in its epilogue
  instead of a cuBLAS GEMM plus epilogue, and the top-k bins the raw bits of the non-negative scores.

### `mistralrs-core/src/cuda/v100/qsa_grouped.cu`, `mistralrs-core/src/v100/qsa_grouped.rs`

- Upstream: 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), the grouped QSA page4 prefill for SM70 (pull request
  #387, commit `94ce990`): eight adjacent query rows per CTA that read the union of their selected 4-key blocks once,
  an exact 4-bit key mask per query row, a deterministic GPU planner and Volta WMMA for QK^T and PV.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
- Changes: modified for mistral.rs (SM70 port). The planner classifies blocks by the m-tiles that see them from
  per-query bitmaps, keys and values come from the gathered paged cache, and the kernels are exposed through a C ABI.

### `mistralrs-core/src/cuda/v100/qsa_page4.cu`, `mistralrs-core/src/v100/qsa_page4.rs`

- Upstream: flash-attention-v100 as vendored in 1Cat-vLLM, file `flash-attention-v100/kernel/flash_decode_paged.cu`
  at commit `3d56d991002dc132565ac585c8dabb76c4ff877b`: the grouped sparse page4 planner
  (`grouped_sparse_page4_plan_kernel` with its hash, owner and m-tile category helpers) and the grouped verifier
  (`flash_attention_grouped_verify_e5m2_partial_kernel` as `flash_attention_grouped_sparse_page4` instantiates it,
  with `grouped_verify_qk`, `load_xqa_tc_kv_panel` and the warp reductions it uses). The Rust module follows the
  orchestration and route admission in `vllm/models/qwen4_exp/nvidia/ops/qsa.py` at the same commit.
- License: BSD 3-Clause License, Copyright (c) 2025, D.Skryabin (the `flash-attention-v100/LICENSE` file of
  1Cat-vLLM; full text below) for the kernels. The orchestration in `qsa.py` is under the Apache License 2.0
  ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)), notice "Copyright contributors to the vLLM project".
- Changes: modified for mistral.rs (SM70 port). Only the f16 single-split instantiation is kept, without torch and
  behind a C ABI; the planner reads per-query block selections instead of expanded token indices, keys and values
  come from the gathered paged cache, a short last group and several KV heads are handled in the same launch, and
  the log-sum-exp output is dropped.

### `mistralrs-core/src/cuda/v100/qsa_indexer_gemm.cu`, `mistralrs-core/src/v100/qsa_indexer_gemm.rs`

- Upstream: 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at commit `3d56d991002dc132565ac585c8dabb76c4ff877b`,
  the SM70 cuBLAS path of `qsa_select_paged_tokens` in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`: the
  `_use_sm70_qsa_indexer_cublas` and `_qsa_indexer_cublas_*` admission, the per-request split of
  `_qsa_select_by_request`, `_qsa_visible_blocks_kernel`, `_qsa_gather_single_request_keys_kernel`, `_qsa_mqa_cublas`
  with `_qsa_relu_headsum_visible_kernel`, and the bounded logits and score-tile chunking; the defaults of
  `vllm/models/qwen4_exp/nvidia/ops/sm70_qsa_tuning.py`; and the exact top-k `qsa_lexicographic_topk_body` of
  `csrc/qsa_lexicographic_topk.cuh`.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). Notice retained from the upstream
  files: "Copyright contributors to the vLLM project".
- Changes: modified for mistral.rs (SM70 port). The Triton kernels are rewritten in CUDA, the f16 x f16 -> f32 GEMM
  calls `cublasGemmEx` on candle's cuBLAS handle, keys come from the paged block-key cache of mistral.rs, the top-k
  takes its budget at run time and also writes each row's count, selections stay block indices instead of being
  expanded to tokens, and the kernels are exposed through a C ABI.

### `mistralrs-core/src/cuda/v100/qsa_splitk.cu`, `mistralrs-core/src/v100/qsa_splitk.rs`

- Upstream: 1Cat-vLLM at commit `3d56d991002dc132565ac585c8dabb76c4ff877b`, the sparse QSA attention in
  `vllm/models/qwen4_exp/nvidia/ops/qsa.py` (`_qsa_sparse_paged_gqa_splitk_kernel`, `_qsa_merge_splitk_kernel`,
  `_qsa_sparse_launch_profile` and the SM70 two-warp gate): split-K over 16-column tiles of each query's key list, an
  exp2 online softmax whose probabilities are rounded to the KV dtype before PV, f32 partial outputs with a base-2 LSE,
  and the merge across splits.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). Notice retained from the upstream
  file: "Copyright contributors to the vLLM project".
- Changes: modified for mistral.rs (SM70 port). The Triton kernels are rewritten in CUDA with f32 FMA dot products
  and warp reduce-scatters, keys come from each query's selected blocks through the mistral.rs paged caches (both
  layouts) instead of expanded token indices, tiles past a query's last key are skipped, and the kernels are exposed
  through a C ABI.

### `mistralrs-core/src/cuda/v100/qsa_topk_long.cu`, `mistralrs-core/src/v100/qsa_topk_long.rs`

- Upstream: 1Cat-vLLM at commit `3d56d991002dc132565ac585c8dabb76c4ff877b`, the persistent top-k in
  `csrc/persistent_topk.cuh`: the 2048-bin f16 histogram for rows up to 8192 entries, the 256-bin coarse pass with f32
  radix refinement up to 32768, and the multi-CTA radix select through global histograms and inter-CTA barriers past it.
- License: Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). The upstream file carries no
  per-file copyright header.
- Further upstream, as stated in that file: the 256-bin path is adapted from SGLang v0.5.8
  (`sgl-kernel/csrc/elementwise/topk.cu` by DarkSharpness, described there as copied from a TileLang kernel;
  https://github.com/sgl-project/sglang, Apache License 2.0), and the multi-CTA radix select from FlashInfer pull
  request #2215 (https://github.com/flashinfer-ai/flashinfer, Apache License 2.0).
- Changes: modified for mistral.rs (SM70 port). Picks are marked in bitmaps and written in ascending block order with
  pivot ties admitted lowest block first (upstream writes them in atomic order), threshold-bin candidates past the
  shared buffer are rescanned instead of dropped, the CTAs of a group exchange their counts to write in order, CUB is
  replaced by in-kernel scans, the FilteredTopK path for large batches is not ported, and the kernel is exposed through
  a C ABI with a launch plan computed from shapes.

## Notes

- 1Cat-vLLM ships no NOTICE file (checked at the commit above and on its default branch), so there is no NOTICE
  content to carry over. sglang-V100 has no top-level NOTICE file either.
- v100-skinny ships a NOTICE file. According to that file its kernels are original MIT-licensed work, and the
  Apache License 2.0 attributions it lists cover its `fork_patches/` directory, which is not used here.
- `kernel/fused_mha_forward_paged.cu` does not exist at that path on the current default branch of
  ai-bond/flash-attention-v100, so it may have been added in 1Cat-vLLM; this is not confirmed.

## License texts

### Apache License 2.0

See [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

### BSD 3-Clause License (flash-attention-v100)

As shipped in `flash-attention-v100/LICENSE` of 1Cat-vLLM at the commits above (the same text at both):

```text
BSD 3-Clause License

Copyright (c) 2025, D.Skryabin

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT INCLUDING
NEGLIGENCE OR OTHERWISE ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN
IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### MIT License (v100-skinny)

As retained by 1Cat-vLLM in `csrc/sm70_turbomind/ops/LICENSE.v100-skinny` at the commit above:

```text
MIT License

Copyright (c) 2026 v100-skinny contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
