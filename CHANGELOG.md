# Changelog

发布标签按语义化版本 `v0.x.y` 维护；底层 Rust CLI crate 沿用上游 `0.9.4`。

## v0.1.7 (2026-12-08)

### 问题修复
- **彻底修复 GLM-5.3 长上下文 `invalid CUDA top-k sampling output` 触发 PP2 整组 `exit 70`（[#2](https://github.com/Qixiao02/mistralrs-volta/issues/2)）**：
  - 修复 `glm5_moe_prefill.cu` 与 `glm5_dense.cu` 中 SwiGLU gate 单侧钳位及 F16 预舍入导致的 `silu_f(-Inf) = NaN`（改为 F32 双侧安全截断，并在 `silu_f` 增加 `<= -80.0f` 零保护），为 `glm5_moe_prefill.cu`、`glm5_dense.cu`、`glm5_embed.cu` 与 `glm5_kda.cu` 补齐 `FP16_FINITE_MAX`（`65504.0f`）有限饱和；
  - 修复 `sort.cu`（`sample_ranked_topk_kernel`）中 `top_p` 循环漏判 `rank > 0` 及 `min_p` 在 FMA 误差下误过滤 `rank == 0` 的边界问题；
  - 新增 `cuda_topk_sampling_submission_complete_raw`（`ops.rs`），`Glm5NextRunner::sample_microbatch_out` 遇到非法输出时仅拷贝异常行回 CPU F32 打印 `glm5_sampling` 诊断并执行跨 TP rank 确定性恢复（全 `NaN`/`-Inf` 时返回该序列 EOS 结束单条请求），Stage 1 照常完成 `exchange_tokens` 不再拖垮整组。
- **修复 GLM-5.3 250K+ 上下文 `GPU0` 单独涨满与掉速至 `6–8 tok/s` 不恢复（[#1](https://github.com/Qixiao02/mistralrs-volta/issues/1)）**：
  - 为 GLM-5.3 全套 5 条 CUDA Graph 捕获路径（`MultiVerifyCache`、`Glm5NextVerifyGraphs` verify/sparse/tree、`Glm5NextDecodeGraphs`、`Glm5NextRaggedDecodeGraphs`、`BatchedStage`）增加 `GRAPH_CAPTURE_OOM_COOLDOWN_STEPS = 64` 捕获 OOM 冷却退避，消除两步一抖的 `sync -> capture -> OOM -> teardown` 死循环；
  - 槽位停入 `pool` 时清除 `cache_graphs`，空载且可用显存低于 `4 GiB` 时先清闲置共享图使 `live_cuda_graph_count` 归零再 `trim_cuda_mempool(..., 0)`；
  - 实现 `Glm5NextHfPipeline` 的 `MetadataMixin::reclaim_cuda_graph_memory`，并将 `snapshot.graph_pool` 纳入 `probe_cluster_vram_health`。

### 新增功能与文档改进
- 新增服务端全局环境变量 `MISTRALRS_TRUNCATE_SEQUENCE=1`（支持 `1/true/yes/on`），为 `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/messages` 与 `/v1/responses` 提供未传 `truncate_sequence` 时的默认截断（客户端显式传参仍优先）。
- 将 `README.md` 与 `docs/BENCHMARKS.md` 中全部实测/规格 Markdown 表格升级为自适应亮/暗色 Data-Line SVG 图表，同步更新英雄页、首页与基准页展示。

## v0.1.6 (2026-12-04)

### 优化内容
- **新增完整支持 `Qwen4-35B-A3B`（原生 `[128,128]` 块级 `FP8` + `NVFP4` · `2×/4×/8×` V100 · 纯 HBM `1M` · `DFlash2 block8`）**：
  - 新增 SM70 原生 `[128,128]` 块级 FP8 反量化与 fused MoE 内核（`v100_fp8_dequant.cu` / `v100_fp8_moe.cu` / `fp8_moe.rs`），搭配 `SPLIT=16` 零寄存器溢出、`DOWN_KSPLIT=1` 合并访存、128-CTA Radix `sharded_topk`、64-CTA 融合 `out_proj/moe_finalize_ar_combine`（`-0.32 ms`）、本地 W8 TC `hc_mix`（`-0.69 ms`）、GDN 64-CTA 分块环与 3 合 1 确定性 L2 RMSNorm、NVFP4 稠密层 W8 TC 与常驻 FP8 PLE。
  - 升级 DFlash2 4-stream HC 特征聚合为按层 **`tap=mix`**（`AL` 实测 GSM8K `+1.68` / HumanEval `+1.32`），并将草稿 `is_causal` 与 `tokenizer-compat/` / Jinja2 `default(none)` 全面适配；**4 卡 TP4 `target_graph (b=1, r=8)` 低至 `7.34 ms`（NVFP4）/ `7.99 ms`（FP8）**，纯非投机 `r=1` 达 **`191.9 tok/s`（`4.79 ms`）**。
  - **新增 `T>0`（含 `T=0.6`）稀疏 GPU 异步验证→备草稿→草稿链（`try_chain_sparse_b1`）**：将 `T>0` 投机验证、回滚准备与下一轮草稿串入同一 GPU 异步流水，零中间 `D2H` 停顿，`T=0.6` 实测相比同步校验再提 **`+8.2%`**。
  - 全拓扑实测（`DMAR=0`, `Xid=0`, `325/325` SM70 真卡单测全绿）：
    - **4 卡 TP4 FP8 1M (`I8G64`)**：GSM8K **`714.8 tok/s`（峰 `819.4`, AL `6.27`）**、HumanEval `597.1`（峰 `767.1`）、`B=8` `1,454.2`、`16K×8` 预填 **`17,626.6`**、`128K` **`16,687.1`**、`630K` 捞针 `42.1 s` 命中。
    - **4 卡 TP4 NVFP4 262K (`FP16`)**：仅占 **`17.4 GiB/卡`**，4 域 `B=1` **`581.2`** (`T=0`) / **`503.7`** (`T=0.6`, 峰 `766.4`)、HumanEval **`634.1`（峰 `806.0`）**、`B=8` **`1,694.2 tok/s`**。
    - **2 卡 TP2 64GB FP8 1M**：`PLE_RESIDENT=0 + HC_W8=1`，双卡纯 HBM 1M（峰 `31.5 GiB`, 0 OOM），`B=1` **`353.2 / 335.4`**、`B=8` **`965.2 tok/s`**。
    - **8 卡 HTP8（FP8 1M / NVFP4 262K）**：`B=8` 最高 **`1,802.3`**（`T=0.6` `1,701.2`）、`16K×8` 预填 **`18,700.7`** / 并发解码 **`936.4 tok/s`**，每卡仅占 `12.8–17.8 GiB`、0 挂死。
- **Qwen3.8-Flash-Next SM70 `DFlash2 block8` (`spec_k=7`) 投机解码**：
  - 将 `glm5_drafter.cu` 模板化支持 `HIDDEN ∈ {4096, 2560, 2048}`，新增 [dflash2.rs](mistralrs-core/src/v100/models/qwen4_exp/dflash2.rs) 完整 SM70 `W8 + mma.m8n8k4 + PushAllReduce + Sharded Top-16 + Device Selector + MultiGraphCache (B=1..8)` 草稿管线，兼容官方 `incoai/Qwen3.8-Flash-Next-DFlash2` 与 `Qwen4-35B-A3B-Dflash2`；`rayon` 并行 BF16->F16/F32 转换将草稿加载从 `~51 s` 降至 `<3 s`。
  - Phase 剖析实测 Qwen3.8 DFlash2 草稿+校验+主机总耗时仅 **`1.58 ms`**（`B=1`, 占整步 `9.4%`）与 **`4.04 ms`**（`B=8`, `9.8%`）；4 卡 `TP4 + DFlash2` 单发峰值达 **`433.5 tok/s`**（`+57.9%` vs MTP4 `274.6`），`16K×8` 预填 **`10,115.2 tok/s`**（`+26.7%`）。
- **8 卡 `HTP8 (TP4EP2)` 极速化、`32M` Host-KV 上限与统一启动脚本**：
  - HTP8 下 `embed_tokens`、`lm_head` 与 `DFlash2` 全部岛内本地化，扩充 `QWEN_OVERLAP_MAX_ROWS=12288` 与 `MAX_HOST_TOKENS_CAP=32M`；Qwen3.8 8 卡 `HTP8 + DFlash2 + FP16 KV (262K 池余 12.1 GiB/卡) + 对称 INT4G16/ZC_INT8` 实测 `B=8` 短文并发 **`1,031.6` 共同窗 / `1,066.1` 逐路和**（`+20.0%`）、`16K×8` 预填 **`10,909.6 tok/s`**（`+36.7%`）、`128K` 单发预填 **`11,112.4 tok/s`**（`+22.2%`）。
  - `scripts/v100/{env,start,check-env}.sh` 新增 `Qwen4MoeForConditionalGeneration` 自动识别、`TOPOLOGY=auto|tp2|tp4|tp8|htp8`、`MTP_MODEL` 一键启用 DFlash2 block8、`HTP8` 默认 `PREFILL_CHUNK=12288` 与 2/4/8 卡显存校验。

### 问题修复
- **消除全部 3 处 HTP8/TP4 跨岛非确定性分叉源**：移除 `ple_fp8.cu` 与 `hc_mix.cu` 中跨块非确定性 FP32 `atomicAdd` 归约，并修复 `v100_island_allreduce.cu` 中 `INT4G16` / `INT8G16` / `ZC_INT8` 本岛未量化与远岛反量化相加的非对称舍入（改为双岛对称反量化按固定岛序求和），彻底杜绝双岛 8 卡 HTP8 在 `T=0.6` 锁步采样下的跨岛分叉与死锁（`island_allreduce` 与 4-GPU P2P `hc_mix` 逐 bit 校验全绿）。
- 修复 `qwen4_exp/text.rs::clear_speculative_stash()` 在 `speculative_commit()` 误清 `last_spec_capture` 导致每两步退化为单 token 解码并打穿草稿 KV 环的回归（拆分 `clear_spec_captures()`，Qwen3.8 JSON 单发 `155.5 -> 407.9–433.5 tok/s`）。
- 修复 `qwen4_exp` 长上下文 QSA 2-tier 短长切换、Jinja2 `default(none)` 模板兼容与 2 卡 `TP2` 64GB `group=8 / H16` 边界问题。

## v0.1.5 (2026-12-02)

### 优化内容
- **GLM-5.3-Flash（8× V100）**：
  - 冷层 KV 升级为 `2,112 B` 池级异步 DMA + `192 MiB` 每层池 LRU + 跨层预取 + `/dev/shm` 同岛去重，淘汰整块同步拷贝与串行 `B=1` 冷层回退；`4×500K`（`2.1M`）冷层解码 PP2 提速 `7.66×`（`13.6 -> 104.2 tok/s`）、HTP8 提速 `3.7×`（`13.1 -> 48.4 tok/s`），总墙钟缩减 `19.5%`，`/dev/shm` 峰值仅 `2.9 GiB`。
  - 支持 4 路岛内分片 `kpool` 与 `B=16 (8+8)` 并发投机。
- **Qwen3.8-Flash-Next（4× V100 TP4）**：
  - 新增 `ColdQsaTier`（`MISTRALRS_V100_QSA_HOST_KV=1`）与 `INT8` 稀疏索引（`MISTRALRS_V100_QSA_INDEX_I8=1`），4 卡 `8M`（`16×512K`）+ `MTP4` 索引显存降至 `3,537 MB/卡`（省 `46.9%`）；配套自适应 GPU 缓存（`MISTRALRS_V100_QSA_HOST_CACHE_MIB=auto`）、2-head `/dev/shm` 去重与可选 `CPU_ATTN=1` 省显存模式。
  - 放开 `B=16` MTP/MoE/GDN 上限与 128 行单趟批处理，`1K / 16K / 64K` 稳态 `B=16` 达 `272.9 (+20.5%) / 251.5 (+23.0%) / 209.4 (+10.9%) tok/s`。
- 新增 `MISTRALRS_VOTE_MIN_TIMEOUT_S`（默认 `30`s，最小 `5`s）自定义跨段屏障等待超时。

### 问题修复
- 修复 PP2 多并发冷层 Stage 0/1 未同步读取本地冷块驱逐状态导致的 `vote_min` 超时死锁。
- 修复 PP2 `Glm5NextStageModel` 未计入 CUDA mempool 空闲显存引发的 Stage 1 换页降速。
- 修复 Qwen3.8 256K 稀疏注意截断，全链路打通 512K（`482K` 75% 深度大海捞针 `1/1` 命中 @ `63.0 tok/s`）。
- 修复 `glm5-serve.sh` `.env` 键覆盖顺序（保留 CLI 优先）并增加拓扑冲突提示；Profile B 显式关闭冷层默认项；发布包全部脚本统一规范为 LF 换行。

## v0.1.4 (2026-12-02)
- **GLM-5.3-Flash Wave 4 + Wave 5 全栈重铸**：NVFP4 加载期重排（`-40%` ALU 指令）、`[router; shared_gate; shared_up]` 融合、全 PTX `mma.m8n8k4` KDA prepare、批量 `kda_state=leapquant` (`B=1..64`)；`INT4G16` 跨岛预填压缩 + 前向 DAG 尾段重叠；弹性 2M 冷热池修复 33.8K 断崖（`48K` 预填 `3.33×`、`128K` 解码 `4.62×` 至 `148–161 tok/s`、PP2 `128K` 预填 `6,673 tok/s`）。
- 8 卡 `4×125K` 与 `4×500K`（`2.10M`）极限并发三套配置 `24/24` 通过、零崩溃、`0 DMAR / 0 Xid`。

## v0.1.3 (2026-12-01)
- **双旗舰统一 8 卡 HTP8**：GLM-5.3-Flash（2M 分层 `ColdLatentTier` + INT5/6 跨岛 `IslandAR` + 无原子 `W2`）、Qwen3.8-Flash-Next（`TP4/TP8/HTP8` 一键选档 + `MTP5 + EMA`）。
- 新增 4 层全集群显存守护与真实 `cached_tokens` / 纳秒步进指标。

## v0.1.2 (2026-11-23)
- 全链路稳定性与抗挂死加固：调度/抢占与断连清理、PP2 IPC 报错传递、L1+L2 LRU 与 QSA/GDN 生命周期校验、`/v1/messages/count_tokens` 与 `top_logprobs` 边界校验；V100 真卡单测 `53/53` + 8 卡混沌压测全绿。

## v0.1.1 (2026-11-22)
- 统一 `HostCheckpoint` 分组块布局，修复并发长序列溢出降级后恢复路径的 KDA 维度不匹配退出。

## v0.1.0 (2026-11-21)
- GLM-5.3 Waves 1A–2A：`MultiVerifyGraph` 奇偶全图、`SPARSE_TOPK=128`、中段检查点、跨请求 `WarmNextPrompt`（`B=8` E2E `+51%`，P99 ITL `-42%` 至 `62.6 ms`）。
- Qwen3.8 Waves 5–10：`hc_mix.cu` 融合 `AR+HC+Norm`、`MtpChainGraph` 4 步 GPU 自推进、跨 KV/QSA/GDN 统一 `L1+L2 LRU`（4 卡 `TP4+MTP4` `B=8` `859.5 tok/s` / E2E `672.6 tok/s`）。

## v0.0.8 – v0.0.9 (2026-11-14 .. 11-18)
- 引入 `LeapQuant-R4I8`（`2.56×` 循环状态压缩）、`PinnedSlabArena` 零 OOM 锁页 DMA、`ColdLatentTier`、`pld=auto` + `tool_json_draft` 与 Strict-IOMMU 安全 `TOPOLOGY=tp8`。

## v0.0.4 – v0.0.7 (2026-10-18 .. 11-12)
- Qwen3.8 256K 16/16 大海捞针全过与 `9,092 tok/s` 预填；GLM-5.3 8 卡 `PP2×TP4` 上线、73 s 冷盘直读、TP4 W8 DFlash2 `DrafterMegaGraph` 与 4 MiB Push AR。
