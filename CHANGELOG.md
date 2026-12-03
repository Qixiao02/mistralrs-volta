# Changelog

发布标签按语义化版本 `v0.x.y` 维护；底层 Rust CLI crate 沿用上游 `0.9.4`。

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
- **三旗舰统一 8 卡 HTP8**：GLM-5.3-Flash（2M 分层 `ColdLatentTier` + INT5/6 跨岛 `IslandAR` + 无原子 `W2`）、Qwen3.8-Flash-Next（`TP4/TP8/HTP8` 一键选档 + `MTP5 + EMA`）、DeepSeek-V4.1-Flash MXFP4 Wave 3A–3C（64 GiB `/dev/shm` 共享 Engram + `PairHandoff` + `B=2..8` 批解码注意力，`256K×8` `8/8 PASS`）。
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
