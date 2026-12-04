# README 与配图的实测口径与条件说明

根目录 `README.md` 和 `res/volta/*.svg` 中展示的每一组数字，均在下方说明对应的硬件拓扑、运行配置与测量口径。凡属历史基线或未重测项均如实标注。

口径约定：

- **测试驱动**：指不经 HTTP 与调度器、直接驱动推理阶段进程的矩阵基准（如 `glm5_next_pp2x4_run`）。
- **HTTP 服务**：指经过 `mistralrs serve` 与完整调度器的端到端请求实测。
- 同机优化对照均在同一台 8 × V100-SXM2-32GB（双 4 卡 NVLink 岛，岛间 PCIe）或 4 × V100-SXM2-32GB（单 NVLink 岛）节点上测量。

## 1. 头图、指标卡与技术特性（`hero-*.svg` / `bench-*.svg` / `qwen4-35b-charts-*.svg` / `qwen38-charts-*.svg`）

| 图 / 位置 | 指标摘要 | 测量条件与配置 |
| --- | --- | --- |
| `hero-*.svg` / `bench-*.svg` | `v0.1.6` 三旗舰概览：GLM-5.3 `4×500K` `104.2 tok/s` (`7.66×`)、Qwen3.8 `DFlash2` 峰 `433.5` / `HTP8 11.1K` / `32M`、Qwen4-35B-A3B GSM8K `714.8`（峰 `819.4`）/ `B=8 1,802` / `16K×8 18,701` / `2卡 64GB 1M` | 详见下方 `1X`（Qwen4-35B `v0.1.6`）、`1Y`（Qwen3.8 `v0.1.6`）、`1Z`（`v0.1.5`）与 `1A`（`v0.1.4`）实机口径 |

## 1X. `v0.1.6` Qwen4-35B-A3B（FP8 / NVFP4 · 2×/4×/8× V100 · Wave 3.5/3.6）实测口径

在同台双 4 卡 NVLink2 岛（岛间 PCIe Gen3 x16、严格 VT-d IOMMU）8 × V100-SXM2-32GB 节点上对 `Qwen4-35B-A3B-FP8`（原生 `[128,128]` 块级 FP8）与 `Qwen4-35B-A3B-NVFP4`（ModelOpt NVFP4）搭配 `Qwen4-35B-A3B-Dflash2`（`spec_k=7`、`block8`、`tap=mix`、`T>0` 稀疏 GPU 异步链）进行端到端 HTTP 实测，全程 `DMAR_DELTA=0`、`XID_DELTA=0`、`325/325` SM70 真卡单测全绿（`223` core + `72` quant + `30` 4-GPU NVLink P2P `hc_mix::tests::sharded`）：

| 配置 | 关键实测指标 | 测量条件 |
| --- | --- | --- |
| **4 卡 TP4 非投机基线（`--no-mtp`, `r=1`, `262K FP16`）** | FP8：`B=1 T=0.0` **`189.2`** / `T=0.6` **`189.9 tok/s`**（峰 `194.0`，`target_graph 4.93–5.07 ms / min 4.78 ms`）；NVFP4：`B=1 T=0.0` **`191.9`** / `T=0.6` **`191.2 tok/s`**（峰 `195.7`，`target_graph 4.93–4.99 ms / min 4.79 ms`） | `pa-cache-type=native`, `kv=262144`, `CUDA_GRAPHS=1`, `PLE_RESIDENT=auto` |
| **4 卡 TP4 `FP8 1M` (`I8G64` + `DFlash2 tap=mix`)** | SpecForge GSM8K (`T=0`, Think) **`714.8 tok/s`**（`AL=6.27`, 接收 `75.3%`, 峰 **`819.4`**, vs W2.5 `451.0` `+58.5%`）；GSM8K NT/Think `590.4` (`AL=4.61`) / `710.1` (`AL=5.74`, 峰 `745.0`)；HumanEval SF/NT/Think **`597.1`** (`AL=5.18`, 峰 `721.8`) / `579.0` (`AL=5.49`, 峰 `767.1`) / `485.0` (`AL=4.16`)；4 域 `B=1` `T=0.0` **`506.5`**（W3.5 `494.9`, 峰 `725.0`） / `T=0.6` **`465.4`**（峰 **`743.6`**）；`B=8` 短文 (`T=0.6`) 共同窗 `1,427.0` / 逐路和 **`1,454.2`** (`AL=4.19`)；`16K×8` 预填 **`17,626.6`** / 解码 `765.1`；`128K` 预填 **`16,687.1 tok/s`** (`8.95 s`)；`630K` 大海捞针 **`1/1 HIT`**（`42.06 s`, 预填 `14,975.2`, 解码 `111.3 tok/s`） | `pa-cache-type=i8g64`, `kv=1048576`, `chunk=12288`, `PLE_RESIDENT=auto`, `target_graph(b=1,r=8) 7.987ms med / 7.593ms min`, 就绪 `24.6 GiB` / 峰值 `29.9 GiB/卡` |
| **4 卡 TP4 `NVFP4 262K` (`FP16 KV` + `DFlash2 tap=mix`)** | SpecForge GSM8K (`T=0`, Think) **`709.9 tok/s`**（`AL=5.98`, 单题 **`817.8`**）；GSM8K NT/Think `601.7` / `680.8`（峰 `778.9`）；HumanEval NT/Think/SF **`634.1`**（峰 `799.3`）/ `511.2` / `520.7`（峰 **`806.0`**）；4 域 `B=1` `T=0.0` **`581.2`**（W3.5 `562.0`, 峰 `716.6`）/ `T=0.6` **`503.7`**（峰 **`766.4`**；W3.6 异步链 `p99 8.74 -> 8.61 ms`, 较 `CHAIN=0` **`+8.2%`**）；`B=8` 短文 (`T=0.6`) 共同窗 **`1,677.0`** / 逐路和 **`1,694.2`** (`AL=4.49`)；`16K×8` 预填 `16,687.9` / 解码 `726.8`；`128K` 预填 `16,427.2 tok/s` (`9.09 s`) | `pa-cache-type=native`, `kv=262144`, `chunk=12288`, `DENSE_W8=1`, `PLE_RESIDENT=auto`, `target_graph(b=1,r=8) 7.339ms med / 7.096ms min`, 就绪仅 **`17.4 GiB/卡`** |
| **2 卡 TP2 `64GB FP8 1M` (`I8G64` + `DFlash2`)** | 4 域 `B=1` `T=0.0` **`353.2`**（峰 `523.9`） / `T=0.6` **`335.4`**（峰 `499.5`）；`B=8` 短文 (`T=0.6`) 共同窗 `943.5` / 逐路和 **`965.2 tok/s`**；`128K` 预填 `8,793.0 tok/s` (`16.98 s`) | 2×V100-32GB (`GPUS=0,1`), `kv=1048576`, `PLE_RESIDENT=0`, `HC_W8=1`, 就绪 `30.4 GiB` / 峰值 `31.5 GiB/卡`（0 OOM） |
| **8 卡 HTP8 `FP8 1M` / `NVFP4 262K`** | **FP8 1M**：GSM8K SF `603.4`（峰 `653.4`, `AL=5.77`）、HE SF `513.0`（峰 `671.3`）、4 域 `B=1` `438.0 / 404.0`（峰 `697.8`）、`B=8` 短文 `T=0` `1,535.7 / 1,606.9`、`T=0.6` `1,465.6 / 1,512.5`、`16K×8` PF **`18,700.7`** / 解码 `844.5`（就绪 `17.8` / 峰 `23.1 GiB/卡`）；**NVFP4 262K**：GSM8K SF `634.7`（峰 `698.9`, `AL=5.89`）、HE SF `496.8`（峰 `716.7`）、4 域 `B=1` `488.0 / 483.5`（峰 `656.8`）、`B=8` 短文 `T=0` **`1,729.3 / 1,802.3`**、`T=0.6` **`1,676.4 / 1,701.2`**、`16K×8` PF `18,346.3` / 解码 **`936.4`**（就绪 **`12.8`** / 峰 `18.1 GiB/卡`，余 `14.5 GiB/卡`） | `QWEN_HIERARCHICAL_TP8=1`, `hybrid_ep2`, 对称 `IslandAR` + 确定性 `ple_fp8`/`hc_mix`, 全程 `0` 挂死、`0` 分叉、`DMAR=0` |
| **Tap 聚合 A/B 对照** | `tap=mean`：GSM8K `AL=4.34 / 436.0 tok/s`、HE `AL=3.68 / 375.7 tok/s` → **`tap=mix`**：GSM8K **`AL=6.02 / 620.4 tok/s`** (`+1.68 AL`)、HE **`AL=5.00 / 511.3 tok/s`** (`+1.32 AL`) | 同机同二进制同题库严格 A/B |

## 1Y. `v0.1.6` Qwen3.8-Flash-Next SM70 DFlash2 block8 与 8 卡对称 HTP8 实测口径

在双 4 卡 NVLink2 岛（岛间 PCIe Gen3 x16、严格 VT-d IOMMU）8 × V100-SXM2-32GB 节点上使用 `Swift-1.5-Qwen3.8-Flash-Next-NVFP4` 与官方 `incoai/Qwen3.8-Flash-Next-DFlash2`（`spec_k=7`、`enable_thinking=false`）通过 HTTP 端到端实测，全程 `DMAR_DELTA=0`、`XID_DELTA=0`：

| 配置 | 关键实测指标 | 测量条件 |
| --- | --- | --- |
| **4 卡 `TP4 + DFlash2 block8` (`I8G64`)** | `B=1 T=0` (`1024 tok` × 4 域)：json **`407.9` (2s 峰 `433.5`)**、math **`381.0` (峰 `406.1`)**、python **`324.8` (峰 `367.6`)**、prose `173.7`（4 域均 `287.8`，峰值接收率 `74.5%` / `len 6.22`；`T=0.6` 4 域均 `280.7`）；`B=8` 短文 (`T=0.6`, `8,192 tok`) 共同窗 **`965.5`** / 逐路和 **`993.4 tok/s`**；`16K×8` (`125,384 tok`) 预填 **`10,115.2 tok/s`** (`12.40 s`)、并发解码 `611.9 tok/s`；`128K` (`127,936 tok`) 预填 **`9,948.4 tok/s`** (`12.86 s`) | `chunk=20480`, `kv=163840`, `MISTRALRS_V100_DFLASH_GRAPHS=1`, `MISTRALRS_DRAFTER_TP=1`, `MISTRALRS_DRAFTER_W8=1`, `29.5 GiB/卡`（启动后余 `5,710 MiB`）；`MISTRALRS_CUDA_PHASE_TIMINGS=1`：`B=1` `16.85 ms` (`target 15.25 + dflash/verify/host 1.58 ms`)、`B=8` `41.20 ms` (`target 37.14 + 4.04 ms`) |
| **8 卡 `HTP8 + DFlash2 block8` (`I8G64`, 精确 FP16 AR)** | `B=1 T=0`：math `382.5`、json `382.4` (峰 **`408.4`**)、python `317.3`、prose `194.7`（均 **`296.2`**，`T=0.6` 均 `276.2`）；`B=8` 短文共同窗 `1,024.2` / 逐路和 `1,060.3 tok/s`；`16K×8` 预填 `9,768.3` / 并发解码 **`630.5 tok/s`**；`128K` 预填 `9,665.1 tok/s` | `QWEN_HIERARCHICAL_TP8=1`, `hybrid_ep2`, `chunk=12288`, `kv=262144`, `COMPRESS=0 ZC_INT8=0`, `23.5 GiB/卡`（余 `13,574 MiB`） |
| **8 卡 `HTP8 + DFlash2 block8` (`FP16 KV` + 对称 `INT4G16`/`ZC_INT8`)** | `B=1 T=0` 峰 `405.2`（均 `278.1`；`T=0.6` 均 `271.9` 零跨岛分叉）；`B=8` 短文共同窗 **`1,031.6`** / 逐路和 **`1,066.1 tok/s`**；`16K×8` 预填 **`10,909.6 tok/s`** (`11.49 s`) / 并发解码 `628.1`；`128K` 单发预填 **`11,112.4 tok/s`** (`11.51 s`) | `pa-cache-type=native`, `chunk=12288`, `kv=262144`, 对称 `INT4G16` 预填 + 对称 `ZC_INT8` 解码，`25.4 GiB/卡`（启动后余 `12,102 MiB`）；SM70 单测 `qwen4_exp` `54/54` + `hidden_2560` `1/1` + `island_allreduce` `13/13` 全绿 |

## 1Z. `v0.1.5` Host-KV `16×512K` 全栈（GLM-5.3 + Qwen3.8）与 PP2 并发回归实测口径

所有 `v0.1.5` 实测均在同台双岛 8 × V100-SXM2-32GB（Qwen3.8 使用单岛 4 × V100-SXM2-32GB NVLink2）上以真实多样源码语料实测，全线 **`DMAR_DELTA=0`、`XID_DELTA=0`、`0` 崩溃**：

| 模型与配置 | 关键实测指标 | 测量条件 |
| --- | --- | --- |
| **GLM-5.3-Flash `v0.1.5` `PP2 B23 + leapquant + 2M ColdTier`** | `4×500K`（`2.10M`）：500K 冷层解码 **`104.2 tok/s`**（vs `v0.1.4` `13.6 tok/s`，**`7.66×`**）、总墙钟 **`532.89 s`**（vs `662.25 s`，`-19.5%`）、`/dev/shm` 冷存峰值仅 **`2,944 MiB`**（`min_ram_avail=167,800 MiB`, `min_gpu_free=2,306 MiB`）、**`4/4` Needle 命中**、`PARITY=f83659b79a46`、`128K` 预填 `6,175` / 解码 `105.8 tok/s`、`B=8` `8/8 OK`、`B=16` `16/16 OK` | `2,112 B` 池级异步 `copy_stream` DMA + `192 MiB` 池 LRU + 跨 3 层 KDA+MoE 预取 + `/dev/shm` 同岛去重 + `B=16 (8+8)` 投机验证 |
| **GLM-5.3-Flash `v0.1.5` `HTP8 + 2M ColdTier`** | `4×500K`（`2.10M`）：500K 冷层解码 **`48.4` / `43.4 tok/s`**（vs `v0.1.4` `13.1 tok/s`，**`3.3–3.7×`**）、`/dev/shm` 冷存峰值 `5,632 MiB`、`min_gpu_free=1,674 MiB`、**`4/4` Needle 命中**、`PARITY=f83659b79a46`、`B=16` `16/16 OK` | `TOPOLOGY=tp8`, `GLM5_HIERARCHICAL_TP8=1`, `MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4`, `GLM5_COLD_SHM_DEDUP=1` |
| **GLM-5.3-Flash `v0.1.5` PP2 共享前缀跨冷窗回归验证** | `4×` 并发 `50,670 tok` 100% 共享前缀跨越 `33,792` 热窗：**`4/4 OK`、`4/4` Needle 命中**（墙钟 `58.04 s`, `W2` 解码 `54.7 tok/s`）、前后 `PARITY=f83659b79a46` 逐位一致、**`0` `vote_min` / `0` `exit 70` / `0` `tight_vram_swap` / `0` `ERROR`** | `PP2 B23 + leapquant + 2M ColdTier`, `MISTRALRS_VOTE_MIN_TIMEOUT_S=60`, 含 `build_prefetched_multi_mb0` / `supports_tree_spec_slot` 跨段死锁修复与 `Glm5NextStageModel::available_pass_bytes()` |
| **Qwen3.8-Flash-Next `v0.1.5` 4 卡 TP4 `8M` Host-KV + `INDEX_I8=1` + `MTP4`** | `--pa-context-len 8388608`（`8,390,944 tok` 含 MTP 共 13 层 QSA）仅占 **`3,537 MB/GPU`**（`442 B/tok`，对比 `INDEX_I8=0` 需 `6,657 MB` 超出 `6,324 MB` 上限，**省 `-3,120 MB` / `-46.9%` HBM**）；自适应 LRU 解析 `cache_mib=2368 (auto, 90,436 slots/layer)`；**482,347 tok 75% 深度（~362K 跨过旧 256K 截断）大海捞针 `1/1` 精确命中 @ `63.0 tok/s`**（`max_shm=6,820 MiB` ≈ `14.1 GiB/1M` 2-head 去重）；纯稳态 `B=8 -> B=16`：`1K` `226.4 -> 272.9` (**`+20.5%`**, 峰 `303.4`)、`16K` `204.5 -> 251.5` (**`+23.0%`**, 峰 `269.8`, `16/16 HIT`)、`64K` `188.8 -> 209.4 tok/s` (**`+10.9%`**, 稳态 `204.2–217.8`, 较定长 `1536 MiB` 抖动版 `79.9` 暴涨 **`2.62×`**, `16/16 HIT`) | 4×V100-SXM2-32GB TP4, `MISTRALRS_V100_QSA_HOST_KV=1`, `MISTRALRS_V100_QSA_INDEX_I8=1`, `MISTRALRS_V100_QSA_HOST_CACHE_MIB=auto`, `MISTRALRS_V100_QSA_CPU_ATTN=0`, `batched LeapQuant GDN`, `512K YaRN`, `DMAR=0 / Xid=0`；可选 `CPU_ATTN=1` 额外省 `+1.4–1.8 GiB/卡` 显存（`1K 46.3->47.9`, `16K B=8 19.2 tok/s`，仅限极致省显存应急） |

## 1A. `v0.1.4` GLM-5.3-Flash Wave 4 + Wave 5 双模式与 2.1M 极限并发实测口径（8 × V100-SXM2-32GB）

所有 `v0.1.4` 实测均在双岛 8 × V100-SXM2-32GB（2×4 NVLink2 岛、岛间单条共享 PCIe Gen3 x16、开启严格 VT-d IOMMU）上以真实多样源码语料（`cached=0`、每路独立无前缀复用、贪婪 `T=0.0`）测得，全线 **`DMAR_DELTA=0`、`XID_DELTA=0`、bit-exact `PARITY=f83659b79a46`**：

| 模型与配置 | 关键实测指标 | 测量条件 |
| --- | --- | --- |
| **GLM-5.3-Flash `v0.1.4` HTP8 + `INT4G16` + 弹性 2M ColdTier** | `16K` 暖态 **`6,456.4 tok/s`**、`48K` **`6,134.5 tok/s`**（`3.33×` vs `v0.1.3` 同语料 `1,844.3`）、`128K`（136.6K）**`5,886.1–5,906.8 tok/s`**、`MIXED_B4` **`5,117–5,121 tok/s`**；短文解码 **`200.3–202.5 tok/s`**（后半段 **`208.7–210.3`**）、`48K` 解码 **`147.0–153.6`**（后半段 **`172.8`**）、`128K` 解码 **`142.1–148.3`**（后半段 **`161.4`**，`4.62×` vs Wave 4 `32.1`）；`B=8` 解码 `285.9 decwin`（开启 `GLM5_MHC_FUSED_ZC_PROXY=1` 达 **`292.7 decwin / 282.3 wall`**） | `TOPOLOGY=tp8`, `GLM5_HIERARCHICAL_TP8=1`, `MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4`, `GLM5_ACTIVE_HOT_KV_TOKENS=32768`, `GLM5_ACTIVE_COLD_RAM_MIB=16384`, 编译内置默认 `GLM5_NVFP4_FAST_PACK=1`, `GLM5_KDA_PREPARE_PTX=1`, `GLM5_MOE_FUSE_ROUTER_SHARED=1`, `GLM5_INDEX_DECODE_ISLAND_TP4=1`, `GLM5_MOE_DEFER_TAIL=1` |
| **GLM-5.3-Flash `v0.1.4` `PP2×TP4` (`BOUNDARY=23 + ADAPTIVE_CHUNK=1 + leapquant`)** | `16K` 暖态 **`5,747.4 tok/s`**、`48K` **`6,438.7 tok/s`**、`128K`（136.5K）**`6,673.2 tok/s`**（20.45s）、`MIXED_B4` **`5,015.8 tok/s`**（`+26.6%` vs Wave 4 B23 `3,963.0`）；批量 `kda_state=leapquant` `B=8` 暖态 **`251.9 decwin / 244.2 wall`**（`+13.8%`）且多省 `+1.0–1.1 GiB/GPU` 显存 | `TOPOLOGY=pp2`, `BOUNDARY=23`, `GLM5_PP_ADAPTIVE_CHUNK=1`, `GLM5_PP_PREFILL_BURST_TOKENS=8192`, `kda_state=leapquant` / `f32`, `DMAR_DELTA=0, XID_DELTA=0` |
| **4 并发超长多子代理压测（`4×125K = 544K` & `4×500K = 2.10M`）** | `4×125K`（`544,272 tok`）：`HTP8 2M` `110.9s` (`4,942 tok/s`, 尾路解码 `166.5 tok/s`, 最低剩显存 `3,208 MiB`)、`PP2 纯 HBM` `122.5s` (`2,320 MiB`)、`PP2 + 2M ColdTier` `122.0s` (尾路 `147.0 tok/s`, `3,140 MiB`)；`4×500K`（`2,100,470 tok`）：`HTP8 2M` `1,045.3s` (`2,332 MiB`)、`PP2 纯 HBM` `528.2s` (`5,762 tok/s`, `1,406 MiB`, 显存准入限流 + 休眠)、**`PP2 + 2M ColdTier` `662.3s` (`3,218 tok/s`, `2,438 MiB`, `0 ERROR / 0 WARN`)** | 0 错峰同时 4 并发、`max_tokens=128`、`MAX_MODEL_LEN=550000`、每路 50% 深度唯一 Needle；全部 **`24/24` 通过、`24/24` Needle 命中、`DMAR=0 / Xid=0`、8/8 进程存活且压测后健康校验全过** |

## 1B. `v0.1.3` 三旗舰统一 HTP8 实测口径（8 × V100-SXM2-32GB）

| 模型与配置 | 关键实测指标 | 测量条件 |
| --- | --- | --- |
| **GLM-5.3-Flash HTP8 + 2M 分层 KV + DFlash2** | 冷预填 `8K 7,064 tok/s` / `16K 6,914` / `32K 6,410` / `46K 6,349 tok/s`；DFlash2 `B=1` `189–231`（代码冒烟达 `282.2 tok/s`）、`B=4` `268–303`、`B=8` `411–421 tok/s`；2M 分层 KV 池 `2,097,152` positions（8 卡每卡空余 ~5.4 GiB，支持 `8×256K`） | `TOPOLOGY=tp8`, `GLM5_HIERARCHICAL_TP8=1`, `MISTRALRS_V100_ISLAND_AR_COMPRESS=1`, `GLM5_DENSE_W8=all`, `GLM5_ACTIVE_HOT_KV_TOKENS=32768`, `GLM5_ACTIVE_COLD_RAM_MIB=16384`, `spec_k=7` (`MID=5, LARGE=3`), `DMAR_DELTA=0, XID_DELTA=0` |
| **DeepSeek-V4.1-Flash MXFP4 HTP8 Wave 3C** | 真实多样代码语料（`cached=0`）冷预填：`16K×1/4/8 = 4,517 / 4,764 / 4,722 tok/s`，`32K×1/4 = 5,044 / 5,125 tok/s`，`64K×1/4/8 = 1,814–2,301 / 2,225 / 2,245`，`128K×1 = 3,006`，`256K×1 = 2,525 tok/s`；纯并发解码（`max_tokens=256`，1/4/8 并发）：`16K = 59.3 / 116.0 / 154.2`，`64K = 60.1 / 121.6 / 162.2`，`128K = 61.1 / 121.3 / 155.4`，`256K = 61.3 / 101.9 / 119.0 tok/s`（`8/8 PASS`，峰值显存 `29,705 MiB`） | `DeepSeek-V4.1-Flash-1017-REAP256-MXFP4`, 8×V100 HTP8, `DSV41_ENGRAM_SHARED_CACHE_GIB=64`, `DSV41_ENGRAM_PAIR_SPLIT=1`, `DSV41_ENGRAM_IO_WORKERS=16`, `DSV41_ENGRAM_SCALE_MMAP=1`, `MISTRALRS_V100_DSV41_BATCHED_DECODE=1`, `MISTRALRS_V100_DSV41_INTERLEAVED_PREFILL=1`, `DMAR_DELTA=0, XID_DELTA=0`, 0 错误 |
| **Qwen3.8-Flash-Next `v0.1.3` TP4 / TP8 / HTP8** | `start.sh` 按 `TOPOLOGY=auto\|tp4\|tp8\|htp8` 自动选档：4 卡 `tp4`（MTP4, `163,840` KV 池, `chunk=20480`, ~6.8 GiB/卡余量）、8 卡 `htp8`（`MTP5 + EMA`, `262,144` KV 池, `hybrid_ep2`, ~14.2 GiB/卡余量） | `MISTRALRS_V100_PLE_MAP=0`, `MISTRALRS_V100_GDN_FAST_RING=1`, `MISTRALRS_V100_DENSE_W8=1`, `MISTRALRS_V100_MTP5_EMA=1`, 4 层显存洗牌守护 |

| 图 / 位置（`v0.1.0–v0.1.2` 历史配图） | 指标摘要 | 测量条件与配置 |
| --- | --- | --- |
| `stats.svg` | GLM `B=8` 公共 `451~525`（峰 `600`）、E2E `+51.0%`、P99 `-42% (62.6 ms)`、`PLD+DFlash2 192.1~204.3` vs `84.8` | `451.1–473.2 tok/s`（`B=8` 公共窗口）、`518.8–524.6`（引擎峰）、`556–600 tok/s`（HTTP 峰）、E2E `379.9–393.9 tok/s`（vs `260.8`）、P99 ITL `62.6–63.1 ms`（vs `109.0 ms`）为 `v0.1.0` `PP2xTP4 BOUNDARY=25, T=0.6` HTTP 实测；`204.3` / `192.1` 为 `pld=auto` 代码编辑 HTTP 单流；`84.8` 为关闭推测的常规单流 |
| `stats.svg` | Qwen3.8 `B=8` 公共 `859.5`（E2E `672.6`）、`B=1` `212~248`（峰 `274.6`）、`B=4 592.6`、预填 `7,978 / 9,092` | `Qwen3.8-Flash-Next TP4+MTP4+L1/L2 LRU`：`16K T=0.6 L2=16384` 同机对照 `B=8` 公共 `848.3–859.5`、E2E `672.6 tok/s`（vs `1Cat 1.5.4-dev` `807.6 / 654.5`）、`B=1` Avg `231.5–247.8` / Peak 2s `264.6–274.6`、`16K B=1 TTFT 163 ms`；`EnvC`（`L2=4096`）实测 `B=1` `212.3/226.3`、`B=4` `592.6`、`32K TTFT 3.90 s`；GLM `4x64K` `7,978`、Qwen 128K `9,092` |
| `stats.svg` | 热恢复 0.24 s (70K) / 0.58 s (256K) vs 冷算 39.25 s (快 67.7x)；启动 51 s / 73 s vs 256 s (快 5.02x) | `0.242 s`（`302,569.6 tok/s`）：`PP2xTP4` `gpu_cache=0` ~70K 精确命中；`0.58 s` vs `39.25 s`：256K `replicated` 热恢复对冷算；`51 s`：暖页就绪；`73 s` vs `256 s`：冷盘直读对全量读取 |
| `stats.svg` | KV `6,528 B vs 3,552 B`、状态 `65.5 KB/头` 压缩 `2.56x`、21/21 四环境压测零 OOM / Qwen L2 恢复 `627 块 (20K tok)` | `LeapQuant-R4I8` 将 `[128,128] f32`（`65,536 B/头`）压缩 2.56×；四环境混沌 `21/21 PASS`；Qwen `EnvC` Prometheus 实测 L2 `demotions=5, promoted=627 blocks (20,064 tokens)` |
| `tech.svg` | 十大核心能力卡片 (`v0.1.0`) | `原生 NVFP4 + W8 TC`、`I8G64 + R4I8 2.56x`、`512K-1M 冷热分层`、`融合 AR+HC+Norm`、`PLD+DF2 / MTP4 图`、`奇偶全图与零重捕`、`PP2xTP4 与双岛 TP8`、`统一 L1+L2 锁页 LRU`、`SPARSE_TOPK GPU 采样`、`21/21 混沌容错守护` |

## 2. GLM-5.3-Flash NVFP4 实测口径（8 × V100，`PP2×TP4` / `TP8`，`I8G64` KV）

### 并发投机与四环境稳定性（`v0.1.0` / `v0.0.9` / `v0.0.8`）

| 指标 | 条件与配置 |
| --- | --- |
| 8 路预填 `5,881.7–5,897.7 tok/s`（HTTP 峰 `7,000–7,223 tok/s`）；`B=1` `125–135.6 tok/s`；`B=8` 公共 `451.1–473.2`（引擎峰 `518.8–524.6` / HTTP 峰 `556–600 tok/s`）；`B=8` E2E `379.9–393.9 tok/s`（`+45.7% ~ +51.0%` vs `260.8`）；P99 ITL `109.0 -> 62.6–63.1 ms` (`-42%`) | 8×V100 `PP2xTP4` (`BOUNDARY=25, gpu_cache=2048, kda_state=f32, GLM5_SPEC_TREE=off`), `T=0.6, top_p=0.95` 同机 HTTP 实测 |
| `EnvA` (`9/9`): READY `56.2 s` (`min_free=6,962 MiB`); 风暴后 `B=8` Greedy `517.4`, `T=0.6` `494.5 tok/s`; `midchunk_cached=5,120`; `36K` `5.24 s -> 0.39 s -> 0.09 s`; 溢出 `237,920 -> L2 14,336 tok` (`min_free=3,600 MiB`); `128K` `20.6 s`, `244K` `40.9 s` (`min_free=3,080 MiB`) | 四环境混沌与边界验收（含 `B=1..8` 奇偶斜坡、`8->1` 排空、混合采样 `Greedy+TopK+Cat`、`B=12 + 30x RST` 风暴、Tools Auto/Required 与 1/2-img Vision） |
| `EnvA_Submodes` (`4/4`): `ColdLatentTier(16K)` `20,392`-tok `HTTP 200`、`MAX_THINK=48` `content_len=449`; `EnvB_TP8` (`2/2`): READY `64.2 s`、`B=4` + 超限 `HTTP 400`, `dmar_delta=0` | 子模式与 `TP8 NVL` 严格 IOMMU 安全验证 |
| `LeapQuant-R4I8` `2.56×` 循环状态压缩；GLM `B=8` Greedy 峰 `552–619.6 tok/s`、Stoch `412–454 tok/s` | 8×V100 `BOUNDARY=23, MultiVerifyGraph + Two-Gear 16->32` |
| 启动至 READY：`PP2xTP4` `51 s`（冷盘直读 `73 s` vs 全量读取 `256 s`，RSS `1.35–2.17 GiB` vs `62–70.6 GiB`）、`TP8` `77 s`（`v0.1.0` `64.2 s`）；Host-First (`gpu_cache=0`) 空余显存：Stage 0 `9.11 GiB` / Stage 1 `5.59 GiB` / `TP8` 均匀 `7.12 GiB` | GLM-5.3-Flash NVFP4 8×V100，`kv_tokens=524288`，含 ViT + DFlash2 (`spec_k=7`) |
| `B=1` 代码编辑 `192.11 tok/s` (`PP2xTP4`) / `204.32 tok/s` (`TP8`, `2.43x`)；`ToolChoice::Auto` `166.67 / 171.72 tok/s`；纯 DFlash2 HTTP 单流 `178.1 tok/s`（草稿每卡 ~562 MiB） | `pld=auto` + TP4 W8 DFlash2 `DrafterMegaGraph` (`spec_k=7`) HTTP 端到端实测 |
| 4 路超长压测：`150K` (`39.76 s`)、`256K` (`70.28 s`)、4 路 `334,448 tok` (`80.56 s`) **0 OOM / 0 exit 70**；超池 `376,476 tok` 返回 `HTTP 400` | `PP2xTP4` Host-First `PinnedSlabArena` 压测 |

### 图表分项口径（`glm-prefill.svg` / `glm-decode.svg` / `glm-ttft.svg` / `glm-dflash2.svg`）

| 图表 | 指标与条件 |
| --- | --- |
| `glm-prefill.svg` | 左图 HTTP 服务：`TP8 ~70K` `2,327.0`、`PP2 ~70K` `4,092.2`、`v0.1.0` 8 路稳态 `5,881.7–5,897.7`（标 `5,898`）与峰值 `7,000–7,223 tok/s`，`EnvA` `128K` `20.6 s` / `244K` `40.9 s`。右图测试驱动三代对照：`opt=baseline` (`4,108–5,528`) -> 融合算子 (`4,842–6,514`) -> `P0+P1+RecvLane` (`6,113–7,978`, `4x256K = 7,340 tok/s`) |
| `glm-decode.svg` | 左图 HTTP 并发演进：`B=1` `83.9`、`B=4` `273.0`、基线 `B=8 E2E` `260.8`（`P99 109.0 ms`）、`v0.1.0 B=8 E2E` `393.9`（`+51.0%`, `P99 62.6 ms`）、`B=8 公共` `473.2`、HTTP 峰 `600`、Greedy 峰 `619.6`。右图测试驱动非推测 1K–256K 稳态（CUDA Graph 贪心，每请求 256 步）：单流 `84.8 -> 78.3`、4 并发 `214.9 -> 194.7`、2×2 微批 `279.7 -> 260.9` |
| `glm-ttft.svg` | HTTP 前缀缓存首字延迟：冷算 16K–256K `2.88 / 5.00 / 9.56 / 19.09 / 39.25 s`；Host-RAM `local` `0.112 -> 1.423 s`；`replicated` `0.055 -> 0.580 s`（快 `67.7x`）；`v0.1.0 EnvA 36K` `5.24 -> 0.39 -> 0.09 s`；~70K Host-First 精确命中 `0.242 s` (`302,569.6 tok/s`)；批量恢复单阶段 64K `25–27 ms`、256K `103–111 ms`（每 rank 上传 `2.6–3.1 GB/s`，4 卡共用 ~`12 GB/s`） |
| `glm-dflash2.svg` | 左图 HTTP 实测：无推测 `84.8`、`B=1 (T=0.6)` `125–135.6`、Schema 工具 `166.7 / 171.7`、纯 DFlash2 `178.1`、PLD+DFlash2 代码 `192.1 / 204.3`。右图测试驱动 12 组矩阵（`mixed`/`coding`/`math`/`gsm` × `k=3/5/7`，`rows=exact` 输出 72/72 逐字一致） |

## 3. Qwen3.8-Flash-Next NVFP4、KV 容量与历史基准（`swift-compare.svg` / `perf.svg` / `kv.svg`）

| 项 | 指标与条件 |
| --- | --- |
| `swift-compare.svg` | 4 × V100 `TP4 + MTP4 + L2=16384 MiB` (`16K`, `T=0.6`) 同机对照 `1Cat-vllm-1.5.4-Dev`：Stage 1 冷预填 `7,870.4 / 7,967.4 / 7,982.2` vs `4,814.5`；Stage 2 `B=1` TTFT `235.1 / 188.2 / 163.0 ms` vs `923 ms`，Avg `222.8 / 247.8 (Peak 274.6) / 231.5` vs `258.4 (283.5)`；Stage 3 `B=8` 公共 `797.3 / 859.5 / 848.3` vs `807.6`，E2E `591.2 / 654.1 / 672.6 (24.36 s)` vs `654.5 (25.03 s)`，P99 Chunk `36.8 / 34.7 / 34.8 ms` vs `44.2 ms`；Prometheus 核验 `capture=16`, `replay=1446/1482`（零运行时图重捕） |
| `perf.svg` 左图 (`EnvC`) | 4 × V100 `TP4+MTP4+GDN LeapQuant`, `L2=4096 MiB`, `--prefix-cache-n 16`：`B=1 Greedy` `148.5 -> 212.3 (+43%)`、`B=1 T=0.7` `174.1 -> 226.3 (+30%)`、`B=4 混合` `337.2 -> 592.6 (+76%)`、`32K TTFT` `4.18 -> 3.90 s`、`96K` `13.65 -> 11.28 s`、L2 恢复 `627 块 (20,064 tok)` |
| `perf.svg` 右图（256K 基线） | `Swift-1.5-Qwen3.8-Flash-Next-NVFP4` 4 × V100 TP4（非推测，`I8G64` KV，CUDA Graph，`MAX_SEQS=4`）：32K–256K 冷预填 `8,475.0 / 9,047.9 / 9,091.8 / 8,915.3 tok/s`；自然文本暖前缀双轮均值解码 `110.72 / 106.90 / 103.31 tok/s`；4K/32K/128K/256K 共 **16/16 大海捞针精确检索全过** |
| `kv.svg` & Host-RAM 换算 | Qwen3.8 每 token 每卡：`F16` `13,056 B` vs `I8G64` `7,104 B`（4 卡池 `1,052,672 tok`，36 层 GDN ~`28 MiB/卡/序列`）。GLM-5.3 每 token 每卡：`F16` `6,528 B` vs `I8G64` Stage 1 `3,552 B`（6 层 MLA × `592 B`）/ Stage 0 `2,960 B`（5 层 MLA）/ TP8 `6,512 B`（11 层 MLA）；Host-RAM 每 rank `3.47 MiB/1K` + 16K 断点 `17.43 MiB`（详见 `mistralrs-core/src/models/glm5_next/{config.rs,prefix_cache.rs}` 与 `mistralrs-core/src/paged_attention/kv_cache_manager.rs`） |
| 历史对照图（`dsv41.svg` / `gguf-*.svg` / `qwen36.svg`） | 均为早期 `v0.0.4` / `v0.0.5` 阶段实测留档，图内已标注对应硬件配置与未重测边界 |

## 4. 同指标双口径对照说明

| 指标 | 口径 A | 口径 B | 图 / README 采用 |
| --- | --- | --- | --- |
| GLM 单流 1K 解码 | `84.8 tok/s` (`11.79 ms`，常规解码矩阵) | `84.5 tok/s` (`11.84 ms`，早期调优基线) | A |
| GLM 单流预填 8K / 128K / 256K | `6,113 / 7,681 / 7,439`（单次加载连续矩阵） | `6,020 / 7,683 / 7,436`（另一次独立运行） | A |
| GLM 启动就绪时间 | `51 s` (`PP2`) / `77 s` (`TP8`) 暖页含 ViT+DFlash2 | `73 s` 冷盘直读 vs `256 s` 全量读取 | 同时标明 `51 s`（暖页）与 `73 s`（冷盘直读） |
| GLM 长提示冷首字 | `2.88 / 5.00 / 9.56 / 19.09 / 39.25 s`（前缀缓存对照轮） | `2.78 / 5.02 / 9.61 / 19.22 / 39.39 s`（常规 HTTP 轮） | 首字图采用 A |
| GLM 分界层 | `BOUNDARY=25`（生产并发投机推荐） | `BOUNDARY=23`（极限省显存 Profile B / `stage.rs` 默认切分） | 主推档采用 `25`，极限省显存档并列标注 `23` |

## 5. 图表配色说明

所有配图均在深色背景表面 `#0c1424` 上校验对比度与色盲可区分性：分类色板 `#69a800,#3987e5,#d95926,#9085e9`，有序色阶 `#3d6600,#69a800,#a6e22e`，图上数值与标签统一采用高对比文字色。
