# mistral.rs V100 0.1.4

在 V100 32GB 上运行大模型的 OpenAI / Anthropic 兼容推理服务（mistral.rs 的 V100 / SM70 移植）。`v0.1.4` 在 `v0.1.3` 三旗舰统一 8 卡 HTP8 基础上，落地 **GLM-5.3-Flash Wave 4 + Wave 5 全栈 SM70 内核重铸、弹性 2M 冷热分层断崖根治、`INT4G16` 跨岛压缩、批量 `LeapQuant` 与 `PP2×TP4` 连续预填流水**，完成 **4×500K（210 万真实 tokens）** 并发压测零崩溃验收。

0.1.4 为 GLM-5.3-Flash SM70 全栈性能与超长并发大版本：(1) **SM70 共享算子重铸**：NVFP4 加载期原位双射重排（`GLM5_NVFP4_FAST_PACK=1`，16 值反量化由 30 降至 18 条 INT32 指令，`-40%` 整数 ALU，零额外显存）、`[router; shared_gate; shared_up]` 单 GEMM 融合与按列带直写 `shared_down`（`GLM5_MOE_FUSE_ROUTER_SHARED=1`）、`kda_chunk_prepare_ptx_kernel` 全 PTX `mma.m8n8k4` + warp-shuffle 累和（`GLM5_KDA_PREPARE_PTX=1`，`<=48 KiB` SMEM 保持 2 CTAs/SM）、64 行 MoE 预填与批量/ragged `kda_state=leapquant`（`B=1..64`）；(2) **根治 HTP8 33.8K/48K/128K 解码断崖**：修复 `ColdLatentTier` 弹性热池上限（`effective_elastic_limits` 计入空闲热块池，单流 ~277K 内全程零冷块驱逐并保持 `VerifyGraph` 激活）、切换剩余 `has_cold_tier()` 门控至 `has_evicted_cold_blocks()`/`can_stay_hot_for_tree()`、补齐 tiered `compact_tree_kernel`、`glm5_mla.cu` 块基址指针外提与 `SingleVerifyKsAdapter`，叠加 `GLM5_INDEX_DECODE_ISLAND_TP4=1`（岛内 4 卡 NVLink2 分片打分），将 HTP8 `48K` 解码提至 **`147–173 tok/s`（3.1×）**、`128K` 解码暴涨至 **`142–161 tok/s`（4.6×）**、短文 `B=1` 突破 **`200–210 tok/s`**；(3) **跨岛通信与 PP2 流水**：新增 `INT4G16` 跨岛预填压缩（`MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4`，`-16.7%` PCIe 流量且 100% bit-exact）、无 GPU 自旋纯前向 DAG `add_stream + ev_add_done` 尾段重叠（`GLM5_MOE_DEFER_TAIL=1`）、共享代理线程 `1-CTA/8-CTA` mHC ZC Proxy（`GLM5_MHC_FUSED_ZC_PROXY=1`，`B=8` 达 **`292.7 tok/s`**），以及 `PP2×TP4` `BOUNDARY=23` + `GLM5_PP_ADAPTIVE_CHUNK=1` + 连续预填突发流水与混合预填下 `B=2..8` 投机解码（`128K` 预填 **`6,673 tok/s`**、`MIXED_B4` **`5,016 tok/s` `+26.6%`**）；(4) **超长并发零崩溃验证**：在 8×V100 真实代码库语料上对 `HTP8 2M`、`PP2 纯 HBM` 与 `PP2 + 2M ColdTier` 三套配置完成 `4×125K`（`544K`）与 `4×500K`（**`2,100,470` tokens**）0 错峰压测，**`24/24` 全部成功、`24/24` 大海捞针命中、`DMAR=0 / Xid=0`**（`PP2 + 2M ColdTier` 在 2.1M 下耗时 `662 s`、`0 ERROR / 0 WARN`）。

0.1.3 为三旗舰统一 HTP8 大版本：(1) **GLM-5.3-Flash HTP8 + 2M 分层 `ColdLatentTier` KV 池**：单阶段 8 卡层级张量并行（岛内 NVLink Push AR + 跨岛压缩 `IslandAR` + 双频带通信计算重叠 + 无原子 `W2` + `dense_w8=all`）+ 共享锁页 Host-RAM 冷层扩展至 **2,097,152（2M）KV 位置**（支持 8×256K 满额并发）+ TP4 W8 DFlash2 跨岛 `/dev/shm` 同步与批大小自适应 `spec_k`（`7/5/3`），冷预填突破 `7,064 tok/s`，`B=1` 达 `189–282 tok/s`，`B=8` `411–421 tok/s`；(2) **DeepSeek-V4.1-Flash MXFP4 HTP8 Wave 3A/3B/3C**：原生 HF `MXFP4` + `FP8 Engram` 加载（支持 REAP 剪枝模型），落地 **64 GiB 跨进程共享 `/dev/shm` Engram `RowCache`**、`ScaleMmap mlock`、HTP8 `PairHandoff` 预填去重读、4-band 无原子 `W2`、`F16 P2P Attn AR`、`Split-TopK`、真实前缀感知 CED 与 `B=2..8` 批解码注意力（新增 `start-dsv41-mxfp4.sh` 一键脚本），真实代码语料 `16K–32K` 冷预填 **`4,517–5,125 tok/s`**、`256K × 8` 并发解码 **`8/8` 通过**；(3) **Qwen3.8-Flash-Next MTP5 & TP4/TP8/HTP8 一键拓扑**：`start.sh` 新增 `TOPOLOGY=auto|tp4|tp8|htp8` 自动选档，8 卡 `htp8` 默认启用 `MTP5 + EMA`（`--mtp-n-predict 5`）、`WARPS=6` QSA 与 `hybrid_ep2`；(4) **全集群 4 层显存崩溃守护 & 真实可观测性**：引入通用 8 卡拓扑发现、true-free VRAM guard、锁步池清洗与真实 `cached_tokens` / 前缀命中率 / 纳秒步进计时指标。

0.1.2 为全面稳定性加固版本,围绕长时间高并发与异常客户端/边界输入场景系统修复了多处可导致引擎挂死或异常退出的隐患:(1) 修复 `MISTRALRS_V100=0` 下 KDA 状态恢复、tiny hidden size 下 `glm5_embed` head norm 越界、前缀缓存换页与分段恢复边界检查及 TP 组内锁步退出路径;(2) 加固引擎调度循环、PagedAttention L1+L2 锁页前缀缓存、QSA/GDN 状态管理、GLM-5.3/PP2 runner IPC 容错、HTTP `/v1/messages/count_tokens` 与 `/v1/responses` 后台取消与异常断连回收;(3) 通过 6 波端到端实机混沌压测与 `53/53` 真卡 CUDA 单测。

0.1.1 为 0.1.0 的热修版本,修复 GitHub Issue #7(`GLM-5.3-Flash` 在 3~4 路长序列并发 prefill 下 `effective_gpu_budget()` 归零触发 GPU -> Host 检查点降级后,在零有效 GPU 预算路径命中 `restore_host_checkpoint_inplace_cuda` 时因分组布局与交错布局不一致导致的 `invalid host KDA recurrent dims` -> 整组 `exit 70` 错误),统一 `HostCheckpoint` 为分组布局并在双向恢复/直写与 hibernate 路径补齐布局校验。本版复用 `v0.1.0` 的 `cuda12-libs` 归档(CUDA 12.8 + NCCL 2.27.5 运行时库完全一致,无需重复下载)。

0.1.0 在 0.0.9 基础上聚焦预填与多并发解码全链路提速:(1) **GLM-5.3 Waves 1A-2A 优化与 `PP2xTP4` 生产调优**:奇并发(`B=3,5,7`) `MultiVerifyGraph` LRU 缓存、`SPARSE_TOPK=128` 零溢出采样选择器与合并 D2H 回传、单遍预填块中 KDA/MLA 断点与显存池受控回收、`ColdLatentTier` 前缀查找修复(`latent_store`)、跨请求 PP2 前瞻重叠(`WarmNextPrompt`),配合 `BOUNDARY=25, gpu_cache=2048, kda_state=f32, GLM5_SPEC_TREE=off` 将 8 路预填提至 `5,882-7,223 tok/s`、`B=8` 端到端吞吐提至 `379.9-393.9 tok/s`(`+45.7%~51.0%`)、共同窗口 `451.1-473.2 tok/s`(引擎峰值 `518.8-524.6` / HTTP 实测 `556-600 tok/s`)、P99 ITL 降至 `62.6 ms`(`-42%`);(2) **`Qwen3.8-Flash-Next` L1+L2 LRU 前缀缓存与 Waves 5-7 SM70 内核套件**:在 PagedAttention KV、QSA 与 36 层 GDN 循环状态上落地 GPU L1 + Host-RAM `PinnedSlabArena` L2 LRU 分层前缀缓存(`--prefix-cache-n 16` + `MISTRALRS_PAGED_L2_CACHE_MIB`),结合 Dense-TC K128 / 2x 寄存器分块、HC-Mix 融合聚合与零拷贝 MTP 驱动,将 `TP4 + MTP4` 提速至 `B=1` 贪心 `212.3 tok/s`、随机 `226.3 tok/s`、`B=4` 混合 `592.6 tok/s`,完成 21/21 四环境边界混沌验收。

0.0.9 新增与强化五项:(1) **SM70 Tensor-Core `LeapQuant-R4I8` 循环状态压缩**:将 GLM-5.3 34 层 KDA(`kda_state=leapquant,kda_ckpt=r4i8`)与 Qwen3.8-Flash-Next 36 层 GDN(`MISTRALRS_V100_GDN_LEAPQUANT=1`)循环状态压缩为秩-4 FP16 基 + 逐通道 INT8 残差(`2.56x` 带宽与容量节省),并与解码、推测验证、前缀缓存与 `PinnedSlabArena` 换页全链路融合;(2) **静态 `MultiVerifyGraph` + `MultiDrafterGraphs`、双微批 `prefetched_multi` 前瞻与双挡位(`16 -> 32` 行)推测验证**:8 卡 `PP2xTP4` 多并发 HTTP 解码吞吐提升至贪心 `552-619.6 tok/s`、默认随机采样(`T=1.0, top_p=0.95`) `412-454 tok/s`;(3) **原生 GPU 随机拒绝采样与 `Qwen3.8-Flash-Next` `MTP4` 升级**:`CudaMtpSparseAccumulator` 设备端稀疏采样将 `TP4 + MTP4` 提速至单流 `174.1 tok/s`、4 路 `337.2 tok/s`;(4) **OpenAI 模型别名(`--served-model-name` / `SERVED_MODEL_NAME`)与 `<think>` 内 `ToolChoice::Required` 强约束修复**;(5) **长上下文后 CUDA 图池回收、`ColdLatentTier` 与混合采样微批边界加固**。

0.0.8 新增与强化五项:(1) **Issue #5 根治与全局页锁定 Slab DMA(`PinnedSlabArena`)**:以 2 MiB Slab / 4 KiB 子页(`MADV_NOHUGEPAGE`,基于 `CUevent` 异步回收)统一接管 GLM-5.3 与 Qwen3.8-Flash-Next 的前缀降级/恢复及活跃槽位 Swap,配合 Host-First KV(`gpu_cache=0,ram_cache=auto`)每卡省下约 5.2 GiB 显存,单流 256K 与 4 路共 334K 长上下文压测零 OOM;(2) **多槽位并发推测解码、`pld=auto` 混合检索草稿与工具 JSON Schema 确定性草稿**:支持 `B >= 2` 多槽位推测验证、`M=16` top-2 树草稿、`pld=auto` + DFlash2 零开销混合草稿(代码编辑单流达 192.1-204.3 tok/s)及 `ToolChoice` JSON Schema 前缀/字段名确定性补全;(3) **512K-1M 活跃冷潜变量主机内存分层(`ColdLatentTier`)**:`kpool` 常驻显存,I8G64 潜变量块按 HBM Sink + 滑窗热环 + `CU_MEMHOSTREGISTER_DEVICEMAP` 主机内存冷层分层,SM70 共享内存位图去重与 `uint4` 聚合读取保持 0-ULP 逐位一致;(4) **PP2xTP4 与单阶段双岛 TP8 双拓扑开箱即用**:`glm5-serve.sh` 新增 `TOPOLOGY=pp2|tp8`(`BOUNDARY=23` 均衡切分、`pp_scaled` 缩放 FP16 异步交接、MoE/`o_proj` 双频带通信计算重叠,以及 `TOPOLOGY=tp8` 默认 `NCCL_P2P_LEVEL=NVL` 规避严格 VT-d IOMMU 跨桥 BAR1 `DMAR` 故障);(5) **SM70 Warp 掩码与多特性签名加固**。

0.0.7 新增与强化四项:(1) **第二代 SM70 DFlash2 推测解码**(`linear_m8_w8`、Split-K 原地归约、融合 `qkv_norm_rope_split`、TP4 W8 切分草稿模型、2 KiB NVLink `shard_topk16` + 设备端 `selector_walk`、单次捕获/重放 Mega-Graph 与 `VerifyHead::Greedy`,每卡草稿权重仅约 562 MiB,HTTP 端到端推测解码约 178 tok/s);(2) **生产级 GPU + 主机内存 KV 引擎**:GLM-5.3 支持弹性槽位池(`reserve=4096,grow=on,state_reuse=on`,并发下不再以 `HTTP 500 retry` 拒绝请求)、先驱逐再流式恢复(8 块 / 8,192 token 有界暂存,峰值仅 ~29 MiB)、`save_checkpoint` 增量降级与活跃请求 PP2xTP4 同步休眠/唤醒到主机内存;Qwen3.8-Flash-Next PagedAttention + 36 层 GDN 混合状态新增延迟槽位分配、固定循环状态容量防扩容 OOM 与 `MISTRALRS_PAGED_SWAP_MIB`(默认 `16384` MiB)GPU <-> 主机内存按需换入换出;(3) **全协议增量流式工具调用**(OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages` 流式逐 token 推送 `tool_calls.function.arguments` delta,零首字节阻塞);(4) **`<think>` 预算、复读熔断与自适应 `spec_k` + 4 MiB NVLink Push All-Reduce 与原生 FP16 Argmax**。

0.0.6 新增两项:8 张 V100 上的 GLM-5.3-Flash NVFP4 服务(两个流水线阶段,各 4 个张量并行 rank),启动器和说明在 `glm5-serve/`,见第 13 节;以及 `start.sh` 的引擎卡死监视(`STALL_REPORT` / `STALL_STOP`,见 4.5)。Swift、GGUF 和 DeepSeek 三条流程沿用 0.0.5 的启动脚本和参数;它们在当前二进制上重新跑过哪些项,以发布说明为准,没有重跑的项保持下面的历史表述。

The 0.0.5 Alpha 1 qualification statement follows unchanged. The two native Qwen GGUF primary
profiles now pass twelve actual image requests each, plus independent caption
and normal-EOS checks, with I8G64 KV: dense uses eager decode and Flash uses its
existing QSA graph path. Flash vision is a Swift-derived compatible combination,
not a claimed official complete Qwen model. DeepSeek's full40 native matrix
also passed all twelve image requests and the independent caption/EOS check.
Its KV is model-specific F16 window/source/index storage with F32 compressor
carry. The 8.5 ms/token target remains unmet. The release's Alpha-specific
validation asset defines the exact portable package qualification scope. Sections 1-10 retain their historical Swift
scope; current GGUF configuration and evidence are in section 11.

Swift 档的规格:

| 项目 | 说明 |
|---|---|
| 模型 | Swift-1.5-Qwen3.8-Flash-Next-NVFP4(1Cat-vLLM 使用的同一份目录) |
| 硬件 | 4 x V100-SXM2-32GB,NVLink,张量并行 TP=4 |
| 接口 | OpenAI 兼容 HTTP(`/v1/chat/completions` 等),内置网页界面 `/ui` |
| 上下文 | 单请求最长 262,144 token;KV 池 1,052,672 token,可同时放 4 路 256K(开图片输入时 786,432 token,3 路 256K) |
| prefill 基线(P3 native) | 32K / 64K / 128K / 256K 单流冷提示词:8475 / 9048 / 9092 / 8915 tok/s,输出 64 token |
| decode 基线(P3 native) | 8K / 128K / 256K 自然文本暖前缀:110.7 / 106.9 / 103.3 tok/s,每流输出 512 token |
| 输入 | 默认只有文本;`VISION=1` 准备的目录可以带图片(每个请求 1 张,每张最多 1024 x 1024 像素,见 4.4) |

视频输入没有验证。不含 MTP 推测解码。

0.0.4 整合 P1/P2/P3 长 prefill 优化,保留 PLE 4 路和 QSA 64K 门槛,整理性能基线与 decode profile。发布包已通过独立 16/16 needle 和清理验收;视觉、其他模型、16 / 32 路并发和容器均未在本轮重新验证。源码仓库里的本手册会继续勘误,已发布的归档及其哈希保持固定。

某张卡出错时整个服务退出、`start.sh` 自动重启、图片输入和 GPU 编号规则沿用 0.0.3,见第 4 节。

## 当前版本基线

P1 为长提示词选择较宽分块;P2 每个注意力块只反量化一次 I8G64 前缀;P3 保留 64K 切分门槛、各 rank 统一判断 tensor-core 路径,异常时整组退出。PLE 每 warp lookup 数保持 4。`MISTRALRS_V100_QSA_INDEXER_SPLIT_FLOOR=16k` 仅供实验比较,默认 `64k`。

上表是已有 P3 native 二进制的两组独立观测,不是本轮 portable 性能测试。prefill 用冷提示词和 64 输出;decode 用暖前缀和 512 输出,不能混成同一组速度数据。完整 TTFT、输入数量和各轮结果见仓库根目录 [README.md](../../README.md) 及 [DATA-SOURCES.md](../../res/volta/DATA-SOURCES.md)。

除明确标注为当前基线或 0.0.4 验收外,后文性能表、容器和视觉观测均为历史 0.0.3 数据。最新长上下文四流 decode 有未解释的输出间隙,不能给出稳定总吞吐。GGUF 在 0.0.4 里未纳入发布,0.0.5 起见第 11 节。

### 0.0.4 发布验收与参数边界

4K / 32K / 128K / 256K 各四个深度,16/16 needle 全部精确返回代码并自行结束;含两个校准共 18 请求、193 输出 token,GPU 锁至清理结束 319.904 秒,清理通过。

**原 256K 开放式逐字一致门槛仍未通过。** 在 native 和 portable 构建内都复现过长程重复输出微小变化;发布使用独立检索功能标准,不保证开放式长文逐字确定性或构建间数值完全等价。

| 参数 | capacity 脚本默认值 | 0.0.4 新验收值 |
|---|---|---|
| `MAX_SEQS` | 16 | 4 |
| `PREFIX_CACHE_N` | 16 | 0 |
| `CACHE_TYPE` | auto,在 V100 选择 I8G64 | i8g64 |
| `KV_TOKENS` | 1052672 | 1052672 |
| `MAX_SEQ_LEN` | 262144 | 262144,包含输出 |
| PLE lookup / warp、QSA 门槛 | 4、64K key | 4、64K key |

重现本轮文本配置时显式设置 `MAX_SEQS=4 PREFIX_CACHE_N=0 CACHE_TYPE=i8g64`。PLE 4 路是内核每 warp 的 lookup 数,与四个并发请求不同。本轮使用 Ubuntu 24.04、驱动 580.178.04;后文的其他驱动、容器和视觉兼容性数据保留为历史观测。

## 1. 运行要求

| 项目 | 要求 | 验证情况 |
|---|---|---|
| GPU | Swift:4 张 V100 32GB(SXM2 + NVLink),不支持其他卡数;其他模型:取决于模型大小,卡数不限 | 4 x V100-SXM2-32GB 实测;PCIe 版未测试 |
| 驱动 | NVIDIA 驱动 525 以上 | 580.178.04 实测 |
| 系统 | Linux x86_64,glibc 2.35 以上(Ubuntu 22.04 / 24.04) | Ubuntu 24.04 本机、Ubuntu 22.04 容器实测;更老的系统见第 7 节 |
| CPU | 支持 AVX2(Haswell / Zen 及以后) | 二进制按 x86-64-v3 编译,没有 AVX-512 的 CPU 走 AVX2 分支 |
| 内存 | 建议 128 GB 以上;锁页内存上限(`ulimit -l`)31 GiB 以上或 unlimited | 250 GB 实测;47 GB 的嵌入表会被锁页常驻,每个进程锁 12 GiB。上限 15.7 GiB 的机器启动失败过,31 GiB(Ubuntu 默认是内存的 1/8)能用 |
| 磁盘 | 权重约 135 GB | 见第 2 节 |
| CUDA 库 | CUDA 12 运行库(cudart、cuBLAS、cuRAND)和 NCCL 2.x(`cuda12-libs` 包自带 CUDA 12.8 和 NCCL 2.27.5) | 机器上没有、或装的是别的版本,就解压 `cuda12-libs` 包,见 1.1 |

### 1.1 机器上装的 CUDA 版本和驱动版本

核心包本身不带 CUDA 库,`cuda12-libs` 包里是 CUDA 12.8 的库。机器上装的 CUDA 是哪个版本,基本不影响使用,关键看 NVIDIA 驱动:

| 机器情况 | 结果 | 怎么办 |
|---|---|---|
| 装了别的 CUDA 12.x 和别的 NCCL(实测 CUDA 12.4.5 加 NCCL 2.21.5) | 核心包直接能用:服务正常启动,8K 首 token 0.98 s,解码 111 tok/s | 只用核心包 |
| 装的是 CUDA 11.x 或 13.x,或者没装 CUDA 库 | 找不到 `libcudart.so.12`、`libcublas.so.12` 等;`check-env.sh` 会列出缺哪些库 | 解压 `cuda12-libs` 包 |
| 解压了 `cuda12-libs` 包,机器上还装着别的 CUDA | 进程只加载包内的 CUDA 12.8 库和 NCCL 2.27.5,不冲突,不需要卸载或改环境变量 | 不用处理 |
| NVIDIA 驱动低于 525 | CUDA 12 的库起不来;`check-env.sh` 会报错 | 升级驱动,`cuda12-libs` 解决不了 |

- 为什么不冲突:`start.sh` 把包内 `lib/` 放在库搜索路径的最前面,系统里的 CUDA 版本不会被用到;只有驱动自带的 `libcuda.so.1` 取自系统。
- 驱动只在 580.178 上实测过。525 是 NVIDIA 对 CUDA 12.x 的最低要求,525 到 580 之间的驱动没有测。查看驱动版本:`nvidia-smi --id=0,1,2,3 --query-gpu=driver_version --format=csv,noheader`。
- CUDA 12.4 以下的 12.x 没测过,建议直接用 `cuda12-libs` 包。CUDA 11.x、13.x 没有实机可测,依据是程序要求的库名是 `.so.12`;缺库时的报错和检查脚本的输出,已经在只装了驱动的容器里实测过。
- 历史 CUDA 12.4 对照中,10 条贪心测试有 3 条在几十个 token 后措辞不同;这一观测不能单独定位原因。使用自带库可固定依赖版本,但 0.0.4 的 S256 诊断表明同一构建自身也会改变开放式答案,不能保证逐字复现。

### 1.2 支持哪些模型

| 模型 | 架构 | 状态 |
|---|---|---|
| Swift-1.5-Qwen3.8-Flash-Next-NVFP4 | `Qwen4ExpForConditionalGeneration` | 专门优化,完整验证(速度、并发、256K、容器、各档位),只支持 4 卡 |
| Qwen3.6-35B-A3B-NVFP4 | `Qwen3_5MoeForConditionalGeneration` | 通用模式:4 卡和 2 卡验证能加载、能生成(4K 单路、8 路、32K 通过);1 卡装不下,引擎会报"KV 缓存没有可用块" |
| Qwen3.8-27B-QUASAR-NVFP4 | `Qwen3_5ForConditionalGeneration` | 通用模式:4 卡验证能加载、能生成(4K 单路和 4 路、32K 单路通过);冷加载约 8 分钟,自动 KV 池约 237K token |
| Qwen3.8-27B GSQ-RCO IQ3_S(GGUF)+ 视觉塔 | `qwen35` 稠密 | 0.0.5 阶段性支持:4 卡 TP4,文本和图片输入,见第 11 节 |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_S(GGUF) | `qwen4exp` MoE | Native TP4 I8G64 image checks with an explicit Swift-derived compatible projector; see section 11 |
| 其他模型 | | 没测过 |

- **通用模式**没有专门优化:只靠 mistral.rs 本身的实现加 V100 的基础 kernel,CUDA graph 默认关(`MISTRALRS_CUDA_GRAPHS=1` 可以试,没验证过),所以解码速度受 CPU 影响,不给速度数字。
- 通用模式只试过 NVFP4 的 safetensors 目录。GPTQ、AWQ、FP8 权重没测;GGUF 只支持第 11 节列出的两个模型。dtype 固定 f16(V100 没有 BF16)。
- 本包的二进制只含 V100(sm_70)的 kernel。
- Swift 目前只对 TP4 做端到端发布验证;其他卡数的代码审计见 `TP-SIZE-AUDIT.md`,不视为实机验证。

## 2. 模型(Swift)

本包不含权重。需要 1Cat-vLLM 使用的那份 `Swift-1.5-Qwen3.8-Flash-Next-NVFP4` 目录:

- 目录里要有 `model.safetensors.index.json`、`tokenizer.json`、`config.json`,以及 index 里列出的全部权重文件。服务按 index 找文件,文件名怎么起都行;
- 1Cat-vLLM 的目录里 `model-plefp8-*.safetensors` 是指向同级目录 `Qwen3.8-Flash-Next-NVFP4-RadixArk/` 的链接(由目录里的 `graft_swift15.py` 生成),两个目录都要在;
- 权重受上游许可证约束(模型卡:ukisai/Swift-Qwen3.8-Flash-Next,gated),请自行遵守。

服务加载的是 `prepare-model.sh` 生成的目录:原目录每个文件的符号链接,加上改过的配置文件,不改动、不复制原目录。

- 默认 `model-text`:`config.json` 去掉 `vision_config`,只有文本输入,不加载视觉塔,KV 池最大;
- `VISION=1` 生成 `model-vision`:`config.json` 保持原样,`preprocessor_config.json` 里加 `max_pixels`,每张图最多 `MAX_PIXELS` 像素(默认 1048576,即 1024 x 1024,更大的图按比例缩小)。原模型的配置允许 1,677 万像素,一张大照片就能把显卡撑爆,所以一定要有这个上限,见 4.4。

两个目录可以同时存在,用 `MODEL_DIR` 或 `VISION` 选择。`check-env.sh` 和 `prepare-model.sh` 会检查 index 里的每个文件都在(断掉的链接会直接报出来)。

### 2.1 其他模型

不需要准备,直接指定模型目录:

```bash
MODEL_DIR=/path/to/model ./check-env.sh                  # 检查;架构没测过会给警告
MODEL_DIR=/path/to/model GPUS=0,1,2,3 ./start.sh --daemon
```

`start.sh` 按 `config.json` 里的 `architectures` 自动选择:不是 Swift 就用通用模式,默认值见 4.2。想提高并发或上下文,用 `MAX_SEQS`、`MAX_SEQ_LEN`、`KV_TOKENS` 调。`prepare-model.sh /path/to/model` 对这类模型只做检查,不改任何东西。

## 3. 快速开始(Swift)

```bash
# 源码编译（或使用已编译的 mistralrs 二进制）
cargo build --release -p mistralrs-cli --bin mistralrs --features "cuda v100 nccl"

cd scripts/v100
./prepare-model.sh /path/to/Qwen3.8-Flash-Next-NVFP4              # 生成 ./model-text
./check-env.sh                                                    # 检查驱动、显卡、库、内存、锁页上限、模型目录
# 4 卡默认最佳启动 (TP4 + MTP4):
TOPOLOGY=tp4 GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 ./start.sh --daemon
# 8 卡双岛旗舰启动 (HTP8 + MTP5 + EMA):
# TOPOLOGY=htp8 GPUS=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 ./start.sh --daemon
tail -f logs/serve.log                                            # 出现 "Server listening" 即就绪
./smoke-test.sh                                                   # 发一个请求验证
./stop.sh                                                         # 停止
```

要图片输入时,多准备一个目录,启动时选它:

```bash
VISION=1 ./prepare-model.sh /path/to/Swift-1.5-Qwen3.8-Flash-Next-NVFP4   # 生成 ./model-vision
VISION=1 ./check-env.sh
VISION=1 ./start.sh --daemon
```

- 默认使用 0-3 号显卡;要用别的卡:`GPUS=4,5,6,7 ./start.sh --daemon`(必须正好 4 张)。编号就是 `nvidia-smi` 显示的编号:脚本设了 `CUDA_DEVICE_ORDER=PCI_BUS_ID`,混插不同型号显卡的机器上也不会选错卡。
- 启动时间依赖磁盘、页缓存和主机负载。本次 needle 验收观察到约 112 秒;此前诊断约 490-513 秒,另一次超过 660 秒。应等日志和 `/health` 就绪,这些加载时间不是 prefill TTFT。
- 默认只监听 127.0.0.1。要让别的机器访问:`LISTEN_HOST=0.0.0.0 ./start.sh --daemon`。服务没有鉴权,只在可信网络里开放。

## 4. 脚本默认与可调参数(Swift / Qwen3.8-Flash)

`start.sh` 已支持按卡数和拓扑自动选择最佳启动参数(`TOPOLOGY=auto|tp4|tp8|htp8`):

| 拓扑 | 卡数 (`GPUS`) | KV 池 (`--pa-context-len`) | 前缀缓存 (`--prefix-cache-n`) | 预填分块 / 批上限 | 投机解码 (`--mtp`) | 关键环境变量与适用场景 |
|---|---|---|---|---|---|---|
| **`tp4`** (4 卡默认) | `0,1,2,3` (4 卡单岛 NVLink2) | `163840` (`i8g64`, 视觉 `131072`) | `12` | `20480` / `20480` | `MTP4` (`--mtp-n-predict 4`) | `MISTRALRS_V100_PLE_MAP=0`, `MISTRALRS_PREFILL_POLICY=shortest-remaining`, `MISTRALRS_POOL_WASH_*`; 留足 ~6.8 GiB/卡余量防止 8 并发长上下文图捕获 OOM |
| **`tp8`** (8 卡扁平) | `0,1,2,3,4,5,6,7` (8 卡) | `262144` (`i8g64`, 视觉 `196608`) | `16` | `8192` / `8192` | `MTP4` (`--mtp-n-predict 4`) | `QWEN_HIERARCHICAL_TP8=0`, `MISTRALRS_V100_ISLAND_AR=0`, `NCCL_P2P_LEVEL=NVL`, `MISTRALRS_PREFILL_POLICY=adaptive`; 适用于全 NVSwitch 8 卡或扁平 TP8 对照 |
| **`htp8`** (8 卡默认) | `0,1,2,3,4,5,6,7` (双 4 卡 NV2 岛) | `262144` (`i8g64`, 视觉 `196608`) | `16` | `8192` / `8192` | `MTP5 + EMA` (`--mtp-n-predict 5`) | `QWEN_HIERARCHICAL_TP8=1`, `MISTRALRS_V100_ISLAND_AR=1`, `MISTRALRS_V100_ISLAND_AR_COMPRESS=1`, `MISTRALRS_V100_QWEN4_MOE_MODE=hybrid_ep2`, `MISTRALRS_V100_QWEN4_COMM_OVERLAP=1`, `MISTRALRS_V100_MTP5_EMA=1`; 双孤岛 8×V100 旗舰配置 (~14.2 GiB/卡余量) |

```bash
# 4 卡最佳启动 (TP4, 默认):
TOPOLOGY=tp4 GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 CPU_LIST=4-51 ./start.sh --daemon

# 8 卡扁平 TP8 启动:
TOPOLOGY=tp8 GPUS=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 CPU_LIST=4-51 ./start.sh --daemon

# 8 卡双岛 HTP8 旗舰启动 (8 卡默认):
TOPOLOGY=htp8 GPUS=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 CPU_LIST=4-51 ./start.sh --daemon
```

> 所有三种拓扑均默认启用 `MISTRALRS_V100_PLE_MAP=0`(严格 VT-d IOMMU 安全,零 `DEVICEMAP`)、`MISTRALRS_V100_PUSH_ALLREDUCE=1`、`MISTRALRS_V100_GDN_FAST_RING=1`、`MISTRALRS_V100_DENSE_W8=1`、`MISTRALRS_V100_SHARDED_VERIFY_HEAD=1` 以及自动显存池洗牌(`MISTRALRS_POOL_WASH_FRAG_MIB=1280`, `AVAIL=2048`, `HARD_AVAIL=1024`, `ADMISSION_MARGIN=768`)。

### 4.1 两个档位

| 档位 | 启动 | KV 缓存 | KV 池 | 最多并发 | 适用 |
|---|---|---|---|---|---|
| capacity(默认) | `./start.sh` | I8G64(int8,每 token 每卡 7,104 B) | 1,052,672 token | 16 路,可同时 4 路 256K | 长上下文、多用户 |
| speed | `PROFILE=speed ./start.sh` | f16(每 token 每卡 13,056 B) | 614,400 token | 4 路,可同时 4 路 128K 或 1 路 256K | 历史 0.0.3 的 prefill 快 6% 到 10%,本版未复测;仅 KV 改为 f16 |
| capacity + 图片 | `VISION=1 ./start.sh` | I8G64 | 786,432 token | 16 路,可同时 3 路 256K | 要图片输入时;视觉塔和图片的显存从 KV 池里让出来,见 4.4。speed 档不能开图片 |

speed 档的 KV 更占显存,4 路 128K 时单卡峰值 31.0 到 32.0 GB(两次实测),接近 V100 的 32 GB 上限,所以最多并发限制在 4 路。需要更多并发就用 capacity 档。

显存余量(V100 32 GB 卡共 32,768 MiB;重负载 = 依次跑完 8K 的 1、4、8、16(、32)路并发,再跑 4(或 3)路 256K):

| 配置 | 刚启动 | 重负载峰值 | 余量 | 说明 |
|---|---|---|---|---|
| capacity 默认(`MAX_SEQS=16`,池 1,052,672) | 29.7 GB | 31.7 GB | 1.1 GB | 推荐 |
| `MAX_SEQS=32`,池 1,052,672 | 30.2 GB | 32.5 GB | 0.3 GB | 32 路并发可用,但余量很小 |
| `MAX_SEQS=32 KV_TOKENS=983008` | 29.7 GB | 32.0 GB | 0.8 GB | 32 路并发,KV 池缩小到 3.75 路 256K |

要支持 32 路并发,优先用第三行。

### 4.2 `start.sh` 的环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_DIR` | `./model-text`(`VISION=1` 时 `./model-vision`) | `prepare-model.sh` 生成的目录。开不开图片由这个目录的 `config.json` 决定 |
| `VISION` | `0` | 只用来选默认的 `MODEL_DIR`;`prepare-model.sh` 用它决定生成哪种目录 |
| `GPUS` | `0,1,2,3`(没有时取 `CUDA_VISIBLE_DEVICES`) | 用哪些卡,按 `nvidia-smi` 的编号。Swift 必须正好 4 张;其他模型任意 |
| `LISTEN_HOST` / `LISTEN_PORT` | `127.0.0.1` / `1234` | 监听地址和端口 |
| `PROFILE` | `capacity` | `capacity` 或 `speed` |
| `MAX_SEQS` | Swift:capacity 16,speed 4;其他模型 8 | 最多同时处理的序列数 |
| `KV_TOKENS` | Swift:capacity 1052672(开图片 786432),speed 614400;其他模型空(由引擎按显存自动定) | KV 池大小(token) |
| `KV_AUTO` | `0` | `1` 时按启动前各卡的空闲显存算 `KV_TOKENS`,见 4.6 |
| `ENCODER_CACHE_MB` | `256` | 开图片时,缓存图片编码结果的显存上限(MiB);同一张图再次出现时不用重新编码 |
| `RESTART` / `RESTART_MAX` | `1` / `5` | 某张卡出错导致服务退出时自动重启,每小时最多重启几次,见 4.5 |
| `STARTUP_TIMEOUT` | `1800` | 启动后这么多秒 `/health` 还不就绪,就当作启动卡住:停掉服务和它的全部 rank 进程,按 4.5 算一次出错;`0` 不限时 |
| `STALL_REPORT` / `STALL_STOP` | `120` / `600` | 服务运行中引擎卡在同一步这么多秒:前者让 `/health` 返回 503 并记一行日志,后者让全部 rank 以退出码 70 退出并按 4.5 重启;`0` 关掉 |
| `CACHE_TYPE` | capacity `auto`,speed `native` | `--pa-cache-type` |
| `MAX_SEQ_LEN` | Swift 262144;其他模型 32768 | 单请求上下文上限 |
| `PREFIX_CACHE_N` | Swift 16;其他模型 0 | 前缀缓存条目数 |
| `MISTRALRS_CUDA_GRAPHS` | Swift 1;其他模型 0 | 解码是否用 CUDA graph |
| `CPU_LIST` | 空 | 非空时用 `taskset -c` 绑核,例如 `0-31` |
| `LOG_DIR` | `./logs` | 服务日志和 3 个 worker 日志(`worker-0.log` 到 `worker-2.log`) |
| `EXTRA_ARGS` | 空 | 追加到命令行末尾的额外参数 |
| `MISTRALRS_V100_PLE_MAP` | `1` | 见 4.3 |

### 4.3 每个参数为什么这样设

| 参数 | 说明 |
|---|---|
| `--dtype f16` | V100 没有 BF16,BF16 权重按 f16 读取 |
| `--pa-cache-type auto` | 在 V100 上选 I8G64:int8 加每 64 个值一个 f16 缩放。容量是 f16 KV 的 1.84 倍,与 f16 KV 相比下一 token 分布的 KL 差约 1.2e-2 |
| `--pa-context-len 1052672` | KV 池大小,装得下 4 路 256K 加余量。实测 4 路 256K 同时跑,重负载下单卡显存峰值 31.7 GB(余量约 1.1 GB,见 4.1) |
| `--max-seq-len 262144` | 模型最大上下文 |
| `--max-batch-size 1` | 只用于自动设备映射的估算,保持 1 |
| `--max-seqs 16` | 最多 16 路同时处理,多出的请求排队。16 路 8K 同时请求实测全部成功;要 32 路用 `MAX_SEQS=32`,见 4.1 的显存余量 |
| `--prefix-cache-n 16` | 前缀缓存条目数(默认值) |
| `--max-prefill-chunk-tokens 4096` | 预填充分块大小。4096 / 8192 / 16384 的首 token 时间和解码速度没有差别 |
| `MISTRALRS_V100_PLE_MAP=1` | 47 GB 嵌入表直接在权重文件的内存映射上锁页,4 个 rank 共享,省掉一份 47 GB 的拷贝。每个进程锁 12 GiB,需要锁页上限(`ulimit -l`)足够,`check-env.sh` 会查。如果启动时报 PLE 注册失败,先 `ulimit -l unlimited`(systemd 里是 `LimitMEMLOCK=infinity`,docker 里是 `--ulimit memlock=-1`),不行再设 `MISTRALRS_V100_PLE_MAP=0` 退回拷贝方式(实测可用,但启动要约 3 分钟,并多占 47 GB 内存) |
| `MISTRALRS_CUDA_GRAPHS=1` | 解码使用 CUDA graph(默认就是开的) |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | `env.sh` 设的,让 `GPUS` 的编号和 `nvidia-smi` 一致。CUDA 默认把最快的卡排在前面,混插不同型号显卡的机器上编号会对不上 |
| `--encoder-cache-memory-mb 256` | 只在开图片时加,见 4.4 |
| 不要设 `MISTRALRS_V100_PUSH_ALLREDUCE=0` | NVLink push all-reduce 默认开启;关闭它的组合在长文本并发下出现过一次引擎挂起 |

### 4.4 图片输入

视觉塔(27 层 ViT,0.9 GB 权重)在每张卡上各有一份,每张卡都会把图片完整编码一遍,所以开图片要从 KV 池里让出显存:权重常驻约 0.9 GB,编码时的临时显存随图片面积增长。V100 上视觉塔的注意力没有 flash 实现,0.0.4 把它改成按 256 行分块计算,临时显存约为 0.0.2 的三分之一。

实测(4 x V100 32GB,KV 池 786,432,刚启动每卡 28.7 GB,每个请求单独发,数字是请求期间每卡显存比请求前多出的部分):

| 图片 | prompt token | 0.0.2 | 0.0.4 |
|---|---|---|---|
| 512 x 512 | 302 | +0.2 GB | +0.06 GB |
| 1024 x 1024 | 1,070 | +1.2 GB | +0.4 GB |
| 1536 x 1536 | 2,350 | +2.7 GB(峰值 31.7 GB) | +0.9 GB |
| 2048 x 2048 | 4,142 | 没测(估计会显存不够) | +1.5 GB |

- `VISION=1 ./prepare-model.sh` 默认把每张图限制在 1024 x 1024 像素(按面积,保持长宽比,小图不放大),这时每张图最多 1,070 个 token,临时显存约 0.4 GB。要更清楚可以设 `MAX_PIXELS`,比如 1536 x 1536 是 `MAX_PIXELS=2359296`,超过这个大小 `check-env.sh` 会提醒。
- 开图片的默认 KV 池是 786,432 token(3 路 256K)、16 路并发:刚启动每卡约 28.7 GB,比纯文本少放 26 万 token。纯文本的需求只用 `model-text` 目录。
- 图片编码结果缓存在显存里,上限 `ENCODER_CACHE_MB`(默认 256 MiB)。
- `--max-edge N`(可以放进 `EXTRA_ARGS`)在 0.0.4 里对这个模型也是按面积限制到 N x N,不再把每张图补黑边成 N x N;用 `MAX_PIXELS` 就够了。
- 支持单个请求输入多张图。Alpha1 补充验收完成单请求 1、2、4、6 张 1024 x 1024 图片,12 次计时请求与四个独立颜色顺序检查通过。本轮以 6 张为测试上界,尚未测出容量上限或图片请求并发上限;可处理数量取决于图片像素、上下文和显存预算。视频没有验证。

### 4.5 出错时自动退出和重启

4 张卡上的 4 个进程必须一步一步同步执行。0.0.2 里如果只有一张卡出错(典型的是这张卡显存不够),这个进程把请求标成失败后继续往下走,另外 3 个进程却还停在上一步等它,整个服务就卡死了:不报错、不退出、不再响应,只能手动杀进程。

0.0.4 里只要有一张卡出现显卡错误(显存不够、CUDA / cuBLAS / NCCL 报错),或者有一个进程崩溃、被杀,4 个进程都会在几秒内退出,退出码 70,日志里有一行 `tensor parallel group stopping: <原因>`。实测:一张卡被占到只剩 300 MiB 后发一个 72K 的请求,6 秒内整个服务退出;`kill -9` 掉一个 worker,4 秒内全部退出,显存全部释放。

`start.sh` 遇到退出码 70 会等 10 秒后重新启动(服务曾经就绪过才重启,启动阶段就失败的不重启;每小时最多 `RESTART_MAX` 次)。损失的只是出错时正在处理的请求,客户端会收到错误或者连接断开,重试即可。`RESTART=0` 关掉自动重启。`./stop.sh` 会先停掉重启循环,再停服务。

启动阶段卡住(进程不退出、`/health` 一直不通,典型现场是一张卡显存明显比其他卡少、利用率 0%,其他卡 100%)时,`start.sh` 等满 `STARTUP_TIMEOUT` 秒(默认 1800)后打一行 `startup stuck: ...`,停掉服务和全部 rank 进程(先 TERM,30 秒后 KILL),然后按上面的规则重启一次(算进 `RESTART_MAX`);`RESTART=0` 时直接以退出码 70 退出,交给 systemd 之类的外层处理。权重已经在页缓存里时启动约 1 分钟,可以把 `STARTUP_TIMEOUT` 调到 600;第一次冷启动要从磁盘读全部权重,主机内存紧张时也会慢几分钟,不要设得太短。

运行中卡住(进程都在、`/v1/models` 正常、请求不返回,典型现场是几张卡利用率 100% 但功耗只有正常的三分之一)时,每个 rank 进程里的监视线程会发现引擎停在同一步:超过 `STALL_REPORT` 秒(默认 120),`/health` 返回 503,正文是 `engine <模型> has not moved for <秒数> s (phase: <阶段>)`,日志记一行同样内容的 ERROR,`/metrics` 的 `mistralrs_engine_stalls_total` 加 1;超过 `STALL_STOP` 秒(默认 600),这个进程以退出码 70 退出,日志是 `tensor parallel group stopping: the engine has not moved for ... s in its ... phase`,其余 rank 跟着退出,`start.sh` 按上面的规则重启。阶段有 `admission`(接收和调度请求)、`memory preflight`(预填前的显存检查)、`prompt`(预填)、`decode`(解码)。`/metrics` 的 `mistralrs_engine_phase_age_seconds` 是当前这一步已经运行的秒数,空闲时为 0。这两个限制量的是引擎循环的一步,不是整个请求:256K 提示词分成很多块,每块是一步,所以长请求不会被误判;只有引擎循环本身不再前进才会触发。直接运行 `mistralrs serve` 而不经过 `start.sh` 时这两个限制默认关闭,用环境变量 `MISTRALRS_ENGINE_STALL_REPORT_S` 和 `MISTRALRS_ENGINE_STALL_STOP_S` 打开。

### 4.6 按空闲显存定 KV 池(`KV_AUTO=1`)

卡上还有别的程序、或者想换个并发数时,可以让 `start.sh` 按启动前的空闲显存算 KV 池(只适用于 capacity 档):

```
KV_TOKENS = (最满那张卡的空闲 MiB - 基础占用 - 余量) x 1048576 / 7104,向下取到 4096 的倍数
基础占用 = 22500 + 50 x (MAX_SEQS - 16) + 880(开图片时)
余量     = 3200 + 720(开图片时)
```

7,104 B 是 I8G64 KV 每 token 每卡的大小;3,200 MiB 余量里约 2 GB 是重负载时的峰值,其余是保底;开图片多留的 720 MiB 是一张 1024 x 1024 图片的临时显存加编码缓存。空卡上算出来,纯文本约 104 万 token,开图片约 80 万 token,和默认值一致。

## 5. 调用

```bash
curl http://127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "default",
  "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
  "max_tokens": 1024
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="none")
reply = client.chat.completions.create(model="default", messages=[{"role": "user", "content": "你好"}], max_tokens=1024)
print(reply.choices[0].message.content)
```

- `model` 填 `default` 即可;加 `"stream": true` 得到流式输出;网页界面在 `http://127.0.0.1:1234/ui`。
- 模型会先思考:思考内容在 `reasoning_content`,最终回答在 `content`。`max_tokens` 太小会只看到思考没有回答,建议至少 1024。

## 6. 历史实测数据(0.0.3)

本节保留旧协议下的数据,不代表 0.0.4 的新性能测量。当前 P3 native prefill / decode 基线见本文开头与根目录 [README.md](../../README.md)。

测试机:4 x V100-SXM2-32GB,NVLink,驱动 580.178.04,NCCL 2.27.5,capacity 档(I8G64 KV),每个格子 2 遍取第 2 遍,提示词互不相同(冷启动,无前缀缓存命中),输出 256 token。

单流(1 路请求):

| 上下文 | 首 token 时间 | 预填充 tok/s | 解码 tok/s | 每步 ms |
|---|---|---|---|---|
| 1K | 0.21 s | 4,786 | 114.3 | 8.7 |
| 4K | 0.64 s | 6,379 | 111.7 | 9.0 |
| 8K | 1.04 s | 7,849 | 111.2 | 9.0 |
| 32K | 4.35 s | 7,474 | 109.7 | 9.1 |
| 64K | 8.66 s | 7,563 | 108.1 | 9.3 |
| 128K | 17.68 s | 7,182 | 107.1 | 9.3 |
| 256K | 39.18 s | 6,662 | 103.3 | 9.7 |

4 路同时到达(最慢一路的首 token 时间,解码速度为每路):

| 上下文 | 最慢首 token 时间 | 预填充合计 tok/s | 解码每路 tok/s |
|---|---|---|---|
| 8K | 3.98 s | 8,172 | 82.7 |
| 32K | 16.86 s | 7,718 | 81.1 |
| 128K | 68.95 s | 7,366 | 76.9 |
| 256K | 152.90 s | 6,829 | 72.0 |

更多路并发(8K 提示词、冷启动同时到达、输出 256 token,单遍实测,解码速度为每路;32 路需要 `MAX_SEQS=32`):

| 并发 | 最慢首 token 时间 | 解码每路 tok/s |
|---|---|---|
| 8 | 7.8 s | 58.8 |
| 16 | 15.5 s | 38.0 |
| 32 | 31.2 s | 29.3 |

speed 档(f16 KV)单流:8K 首 token 1.03 s,32K 4.09 s,128K 16.43 s,256K 35.78 s;解码 8K 112.3 tok/s,256K 104.4 tok/s。

## 7. 老系统 / 没有 CUDA 库的机器:用容器运行

宿主机 glibc 低于 2.35,或者不想装 CUDA 库时,把包挂进 Ubuntu 22.04 容器运行(宿主机只需要 NVIDIA 驱动和 nvidia-container-toolkit)。先在宿主机上完成第 3 节的解压(含 `cuda12-libs`)和 `prepare-model.sh`,然后:

```bash
docker run --rm --init --gpus '"device=0,1,2,3"' --network host --ipc host --ulimit memlock=-1 \
  -v "$PWD":/pkg \
  -v /path/to/models:/path/to/models:ro \
  nvidia/cuda:12.8.1-base-ubuntu22.04 \
  env MODEL_DIR=/pkg/model-text LISTEN_HOST=0.0.0.0 /pkg/start.sh
```

`/path/to/models` 要换成放模型的目录(包含 Swift 目录和 RadixArk 目录),并且容器里的路径和宿主机一致(`model-text` 里的符号链接是绝对路径)。`--init` 让 `docker stop` 能正常转发退出信号。开图片时把 `MODEL_DIR` 换成 `/pkg/model-vision`。`--ulimit memlock=-1` 不能省,见 4.3 的 `MISTRALRS_V100_PLE_MAP`。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `version 'GLIBC_2.xx' not found` | 系统太老,用第 7 节的容器 |
| `error while loading shared libraries: libcublas...`(或 `libcudart.so.12`、`libnccl.so.2`) | 没有 CUDA 12 运行库,装的是 CUDA 11 / 13 也一样:解压 `cuda12-libs` 包,见 1.1 |
| 启动时 CUDA 初始化失败(驱动版本不够新) | NVIDIA 驱动低于 525:升级驱动,见 1.1 |
| `Illegal instruction` | CPU 不支持 AVX2(Haswell / Zen 之前的 CPU) |
| 启动时 CUDA out of memory | 显卡上有别的进程:`nvidia-smi` 看一下;或者调小 `KV_TOKENS`(每减少 100,000 token,每卡省约 0.7 GB),或者用 `KV_AUTO=1`(4.6) |
| 启动时报 PLE 注册失败(`registering PLE pages ... failed`) | 锁页上限不够:`ulimit -l` 看一下,改成 unlimited 再启动;不方便改就 `MISTRALRS_V100_PLE_MAP=0 ./start.sh`,退回拷贝方式 |
| 日志里有 `tensor parallel group stopping` | 某张卡出错,整个服务退出了(4.5),冒号后面是原因,`start.sh` 会自动重启。反复出现 out of memory 就调小 `KV_TOKENS` 或 `MAX_SEQS`;开图片时调小 `MAX_PIXELS` |
| worker 日志里有 `replica sequence ended without a final response` | 客户端断开或取消了请求,不是错误(0.0.2 里这一行是 `Normal response channel closed`,级别是 ERROR) |
| 用 `GPUS` 选的卡和实际占用的卡不一样 | 0.0.2 的问题:CUDA 默认编号和 `nvidia-smi` 不同。0.0.4 的脚本已经设了 `CUDA_DEVICE_ORDER=PCI_BUS_ID` |
| 启动后卡在 NCCL 初始化 | `NCCL_DEBUG=INFO ./start.sh` 看日志;确认 4 张卡之间 NVLink 正常(`nvidia-smi topo -m` 应显示 NV1 / NV2) |
| 日志里有 `startup stuck` | 启动超过 `STARTUP_TIMEOUT` 秒没就绪,`start.sh` 停掉了整组进程(4.5)。先看 `logs/worker-*.log` 停在哪一步;启动本来就慢(冷启动、主机内存紧张)就调大 `STARTUP_TIMEOUT` |
| `/health` 返回 503,或日志里有 `has not moved for` | 引擎卡在同一步超过 `STALL_REPORT` 秒(4.5);到 `STALL_STOP` 秒会自动退出并重启。把当时的 `logs/serve.log` 和 `logs/worker-*.log` 一起留下来 |
| 请求超时 | 256K 提示词单路首 token 约 40 s,4 路同时约 150 s,客户端超时要设得更长 |
| 只看到思考没有回答 | 调大 `max_tokens`(见第 5 节) |

反馈问题时请附上:`VERSION` 文件内容、`logs/serve.log`、`logs/worker-*.log`、`./check-env.sh` 的输出。

## 9. 已知限制

- 只适配 V100(SM70),其他显卡不能用。Swift 只支持 4 卡:专用 kernel 的形状按每卡 4 路设计,换成 8 卡按代码会在加载专家权重时报错,细节见 `TP-SIZE-AUDIT.md`。其他模型的通用模式不限制卡数,验证过的见 1.2。
- 默认只有文本输入输出;用 `model-text` 目录时带图片的请求会失败。图片输入要 `VISION=1` 的目录,支持单请求多图;已报告的外部复测范围与容量边界见第 4.4 节,尚未测出多图数量或图片请求并发的最大值。视频没有验证。
- 视觉塔没有张量并行,4 张卡各有一份,各自编码同一张图。
- 某张卡出错时整个服务重启(4.5),正在处理的请求都会失败。
- 没有 MTP 推测解码。
- GGUF 路径(第 11 节)的已知限制单独列在 11.6:27B 的 196,608 和 261,120 token 提示词失败、解码和并发速度明显低于 Swift NVFP4、Flash-Next GGUF 没有视觉塔。
- speed 档把 KV 缓存改为 f16,权重仍是 NVFP4。历史 KL 观测不是当前 S256 的误差门槛;温度零和固定种子也不保证开放式输出逐字一致。
- `mistralrs --version` 显示的是上游代码库版本 0.9.4，发布标签为 `v0.1.3`。

## 10. 文件

| 文件 | 说明 |
|---|---|
| `bin/mistralrs` | 服务程序(静态内含 V100 kernel,不需要 nvcc) |
| `start.sh` / `stop.sh` | 启动(带出错自动重启) / 停止 |
| `check-env.sh` | 环境检查 |
| `prepare-model.sh` | Swift:生成 `model-text`(纯文本)或 `model-vision`(`VISION=1`,带图片)目录;GGUF:生成 `model-gguf` 目录(11.2);其他模型:只检查 |
| `GGUF-SHA256SUMS` | 两个 GGUF 模型的权重、视觉投影器和 27B 配置文件的 sha256,`VERIFY=1 ./prepare-model.sh` 用它校验 |
| `smoke-test.sh` | 发一个请求验证服务 |
| `env.sh` | 脚本共用的路径、库设置和模型架构识别 |
| `TP-SIZE-AUDIT.md` | Swift 专用优化和卡数的关系(读代码的结果) |
| `glm5-serve/` | GLM-5.3-Flash NVFP4 的 8 卡启动器、配置样例和运维说明(第 13 节) |
| `VERSION` | 版本、源码提交、构建信息、校验和 |
| `SHA256SUMS` | 包内文件校验:`sha256sum -c SHA256SUMS` |
| `LICENSE` | mistral.rs 的 MIT 许可证;NVIDIA 库和模型权重各有自己的许可证 |

## 11. GGUF Qwen: Alpha 1 I8G64 vision profiles

0.0.5 把 GGUF 量化模型的 V100 路径放进了发布包:权重解码用 IQ / K-quant 的张量核 kernel,预填用张量核分块 GEMM,专家路径有 I8 / F16 拷贝。这一路径还在继续优化,所以这是阶段性版本:能用、有实测数字,但解码速度和并发明显低于 Swift NVFP4 的专门优化路径,已知问题列在 11.6。

### 11.1 支持哪些 GGUF

| 模型 | 文件 | 架构 | 范围 |
|---|---|---|---|
| Qwen3.8-27B GSQ-RCO IQ3_S + 视觉塔 | `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf`(11,771,546,784 B)、`mmproj-Qwen3.8-27B-BF16.gguf`(931,146,528 B)、原模型 7 个配置文件(11.2) | `qwen35` 稠密,64 层(16 层注意力 + 48 层 GDN) | 4 卡 TP4,文本和图片输入 |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_S | `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`(54,817,524,224 B), `-00002-of-00002.gguf`(28,800,138,432 B) | `qwen4exp` MoE, 512 experts, top-10 | TP4 native I8G64 vision with the separately declared Swift-derived projector |

- 来源是 Hugging Face 的 `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`(提交 `d562806dbafa`)和 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`(提交 `ed59f92082b1`,目录 `IQ3_S`)。包里的 `GGUF-SHA256SUMS` 是这几个文件的完整 sha256。权重受上游许可证约束,请自行遵守。
- 其他 GGUF 文件(别的量化档、别的模型)没测过:`start.sh` 默认拒绝,`ALLOW_UNTESTED_GGUF=1` 可以强行尝试,不保证能用。
- 27B 的 GGUF 同一文件里混了 8 种量化格式(IQ3_S、IQ4_XS、IQ3_XXS、IQ2_S、IQ2_XS、IQ2_XXS、Q4_K、Q2_K,外加 BF16 小张量),所以脚本不设 `MISTRALRS_V100_GGUF_IQ_TYPES`,让全部稠密格式走张量核 kernel。

### 11.2 准备模型目录

27B 需要原模型 `Qwen/Qwen3.8-27B`(提交 `1d4bf0f2ff60`)的配置文件,因为 GGUF 里没有视觉处理器的配置。这 7 个小文件(共 12.8 MB)放在 GGUF 目录的 `base/` 子目录里,sha256 在 `GGUF-SHA256SUMS`:

| 文件 | 大小(B) | 必需 |
|---|---|---|
| `config.json` | 4,312 | 是 |
| `tokenizer.json` | 12,809,320 | 是 |
| `preprocessor_config.json` | 390 | 是 |
| `tokenizer_config.json` | 17,928 | 否 |
| `video_preprocessor_config.json` | 385 | 否 |
| `generation_config.json` | 202 | 否 |
| `chat_template.jinja` | 8,952 | 否 |

`tokenizer.json` 的词表(248,077 项)比 GGUF 模型的(248,320 项)少,服务启动时会打一行警告并改用 GGUF 内嵌的分词器,同时忽略 `generation_config.json`,这是预期行为。

```bash
# Dense: matching 27B GGUF, BF16 projector and original base/ processor/config.
VERIFY=1 ./prepare-model.sh /path/to/gguf-27b /path/to/model-27b
GPUS=0,1,2,3 MODEL_DIR=/path/to/model-27b CACHE_TYPE=i8g64 \
MISTRALRS_CUDA_GRAPHS=0 MAX_SEQS=1 PREFIX_CACHE_N=0 MAX_SEQ_LEN=262144 \
KV_MB=9500 ./start.sh --daemon

# Flash: two requested GGUF shards plus an explicitly supplied compatible tower.
FLASH_MMPROJ=/path/to/mmproj-Swift-derived-Flash-Next-BF16.gguf
VERIFY=1 GGUF_MMPROJ="$FLASH_MMPROJ" GGUF_MMPROJ_PROVENANCE=swift-derived \
./prepare-model.sh /path/to/gguf-flash-next /path/to/model-fn
ulimit -l unlimited
GPUS=0,1,2,3 MODEL_DIR=/path/to/model-fn CACHE_TYPE=i8g64 \
MISTRALRS_V100_FLASH_PREFILL=1 MISTRALRS_CUDA_GRAPHS=1 MAX_SEQS=1 \
PREFIX_CACHE_N=0 MAX_SEQ_LEN=262144 KV_MB=4096 ./start.sh --daemon
```

`prepare-model.sh` 不复制文件,只在目标目录里放符号链接(所以容器里模型路径要和宿主机一致)。启动时间取决于磁盘:27B 约 50 秒(页缓存热),Flash-Next 冷启动要读 84 GB。

Flash preparation requires `GGUF_MMPROJ_PROVENANCE=swift-derived` when an
external projector is explicitly supplied. It checks only the GGUF component
header and compatible Flash tower geometry, including output width 2560;
a 27B output width 5120 is rejected. It links the projector under the explicit
`mmproj-Swift-derived-Flash-Next-BF16.gguf` alias. It does not download, export,
copy model weights or borrow a language-model config from Swift. Source and
destination directories must differ. Without the explicit projector parameter,
Flash preparation keeps the text-only behavior and does not silently attach a
tower discovered beside the language model.

The retained successful v2 derived artifact has SHA256
`f1d3e0b55d6a0e1c9030eb620f101dbceb4fd566233061d591364890816756ef`.
Its 333 original BF16 visual tensors reconstruct byte-exactly through 334 GGUF
tensors. This v2 hash is included under its explicit alias in
`GGUF-SHA256SUMS`. Official Qwen visual-weight identity remains unproved. A
matching shape is not a weight-identity check. `VERIFY=1` validates only entries present
in `GGUF-SHA256SUMS`; an unlisted projector is explicitly reported unverified,
even when its header is compatible. Check the selected artifact's own retained
checksum/provenance receipt separately. The derived model weights have their
own source terms and are not included in the software archives.

### 11.3 `start.sh` 对 GGUF 做了什么

`start.sh` 看 `MODEL_DIR` 里有没有 `*.gguf` 来识别 GGUF,再读第一个文件的 `general.architecture` 选 27B(`qwen35`)还是 Flash-Next(`qwen4exp`)。`DRY_RUN=1 ./start.sh` 只打印环境和命令。

| Setting | Dense 27B | Flash-Next MoE |
| --- | --- | --- |
| Language weights | `-f MODEL.gguf` | `-f SHARD1;SHARD2` |
| Vision argv | `--mmproj PROJECTOR --tok-model-id MODEL_DIR` with matching 27B configs | `--mmproj PROJECTOR` only; base config/tokenizer/processor are synthesized from GGUF metadata |
| Unchanged script KV default | `CACHE_TYPE=native` | `CACHE_TYPE=native` |
| Primary I8 selection | Explicit `CACHE_TYPE=i8g64`, f16 compute | Explicit `CACHE_TYPE=i8g64`, f16 compute |
| Graph policy | Explicit I8 defaults to eager/CG0; incompatible graph enablement fails before CLI | Existing QSA graph policy; record actual graph mode separately |
| Flash prefill | Keep dense flash prefill enabled | I8 and raw-tail-enabled auto default to `MISTRALRS_V100_FLASH_PREFILL=1`; explicit zero fails before CLI |
| Auto behavior | Existing auto/native defaults remain F16 | Raw-tail-enabled auto selects I8 when eligible; raw-tail-disabled auto keeps native behavior |
| Pool budget | Default `KV_MB=9500` MiB/GPU | Default `KV_MB=7600`; actual primary benchmark explicitly used 4096 MiB/GPU |
| Request limit | Script default `MAX_SEQ_LEN=132096`; primary run explicitly used 262144 | `MAX_SEQ_LEN=262144` |
| Sequence/prefix defaults | `MAX_SEQS=4`, `PREFIX_CACHE_N=0`; primary run explicitly used one sequence | Same |
| Model policy | `MISTRALRS_V100_QWEN35_DENSE_VOCAB_TP=1`; no restricted `GGUF_IQ_TYPES` list | Existing expert-format allowlist and `MISTRALRS_V100_PLE_MAP=1` |

Common GGUF settings remain f16 compute, paged attention, IQ tensorcore GEMV,
tiled prefill, reference Q8, push all-reduce and NCCL. Native Flash keeps its
historical flash-prefill-zero default; the I8-specific requirement does not
change the native default. Dense I8 retains the existing generic backend's
graph-capture rejection. Do not force capture or weaken kernel eligibility.

- **不要把 Flash-Next 的环境套给 27B**:27B 的稠密张量里有 IQ2_XS / IQ2_XXS,不在 Flash-Next 的格式列表里,漏掉它们会让这些张量走"反量化再 cuBLAS"的慢路径(单步多花约 9 ms);27B 也不要设 `MISTRALRS_V100_FLASH_PREFILL=0`(关掉闪存预填后 64K 提示词要 450 秒)。
- 其余 `GPUS`、`LISTEN_HOST`、`LISTEN_PORT`、`MAX_SEQS`、`MAX_SEQ_LEN`、`RESTART`、`STARTUP_TIMEOUT`、`CPU_LIST`、`LOG_DIR`、`EXTRA_ARGS` 的含义和 4.2 相同;GGUF 不用 `PROFILE`、`KV_TOKENS`、`KV_AUTO`。
- 27B 默认思考模式:回答前先写 `reasoning_content`,`max_tokens` 太小会只看到思考。请求里加 `"enable_thinking": false` 可以关掉(`smoke-test.sh` 就这样做)。

### 11.4 Historical F16 memory observations

| 项 | 27B 稠密 + 视觉塔 | Flash-Next |
|---|---|---|
| 权重文件 | 11.77 GB + 0.93 GB | 83.6 GB(含嵌入表) |
| 默认 KV 池(每卡,f16) | 9500 MiB(约 592,000 token) | 7600 MiB(约 610,000 token) |
| 每卡显存峰值(4 路并发 128K,默认池,`--max-seqs 4`) | 20.1 GB | 27.7 GB |
| 宿主机内存 | 页缓存读 12.7 GB | 建议 128 GB 以上;每个 rank 锁页嵌入表,`ulimit -l` 要 unlimited |

两个模型的矩阵测量都用默认池和 `--max-seqs 4`。Flash-Next 在 4 路 128K 时每卡峰值接近 28 GB,所以不要在不减小 KV 池的情况下提高 `MAX_SEQS`;27B 有约 12 GB 余量,`KV_MB` 和 `MAX_SEQS` 可以再调大,没有测过。27B 的视觉塔(27 层 ViT)每张卡各有一份,图片请求的临时显存随图片面积增长,本版没有给图片大小设上限,大图可能让显卡显存不够。

The table above is historical F16, four-sequence evidence. The completed
single-stream I8 primary runs log U8 storage and 8448 accounted bytes/token/GPU
for dense, or 7104 for Flash including QSA auxiliary storage. F16 scale planes
are included. Pool payload, active blocks, sampled GPU totals and CUDA reserved
memory are different measurements. Recurrent state, image embeddings, model
weights and expert/PLE storage are separate from KV. These Qwen profiles keep
KV in GPU VRAM; a host-resident weight table is not RAM/SSD KV offload.

### 11.5 Historical F16 speed observations (TP4)

下面的历史数字来自早期同机 F16 KV 矩阵测试:同一台机器、默认参数、f16 KV、自然语言文本、输出 256 token、各上下文各起一次服务;解码速率取全体请求同时解码的窗口。27B 的测量带着视觉塔但请求是纯文本。数字是合并版 `f2` 的测量,带解码图修复的 Beta 最终产物尚未重复这些性能测量。

| 项 | 27B 稠密 + 视觉塔 | Flash-Next(纯文本) |
|---|---|---|
| 解码 单流 16K / 128K | 68.6 / 50.3 tok/s(优化前 36.8 / 30.9) | 82.1 / 80.1 tok/s(优化前 79.4 / 77.4) |
| 解码 4 路并发聚合 16K / 128K | 186.2 / 98.5 tok/s(优化前 71.8 / 53.3) | 182.0 / 174.6 tok/s(优化前 164.6 / 147.5) |
| 首字延迟 16K / 32K / 64K / 128K,单流 | 5.18 / 12.29 / 32.71 / 96.32 s | 2.38 / 4.22 / 9.59 / 17.54 s |
| 首字延迟 16K / 128K,4 路同时 | 18.41 / 354.95 s | 8.52 / 62.64 s |
| 首字延迟 256K,单流 | 见 11.6 | 33.58 s(2026-10-23 的构建,16,384 分块;最终构建没有复测) |

Those historical F16 timings are not Alpha I8 results. Use the independent current benchmark record below; do not mix GGUF results with the Swift NVFP4 tables.

### 11.6 已知限制

- **27B 的 196,608 和 261,120 token 提示词在解码图修复(`9a4821dca`)之前会失败**(预填末尾产出越界 token id,服务报错),229,376 通过。根因已经找到并修复,本 Beta 没有重新验收修复版在这两个长度上的表现,复测通过之前不要依赖 27B 的 190K 以上上下文;默认 `MAX_SEQ_LEN` 是 132096。
- 27B 在解码图修复之前,把整套请求序列连着发给同一个服务会崩溃(32K 四路并发时非法地址);验证用的是每个上下文起一次服务。
- 27B 的解码和并发速度明显低于同类 GGUF 在其他引擎上的公开数据,也低于 Swift NVFP4 路径;27B 的预填很慢(128K 单流 96 秒)。Flash-Next 的并发聚合在 8K 输入下也低于 Swift。这一路径还在优化。
- The requested Flash language GGUF has no embedded vision tower. The current native vision result uses the explicitly declared Swift-derived compatible projector; official visual-weight identity, arbitrary image sizes and video remain unqualified.
- No MTP/DFlash qualification is added. The two primary Qwen GGUF profiles use I8G64 KV, but this is approximate activation-cache quantization, not bitwise F16 numerical equivalence or a model-weight format change.
- 质量门:27B 没有对参考实现做 KL 比较,只做了贪心文本一致性回归;Flash-Next 做过对 F16 路径逐字节一致的长提示词回归验证。
- 某张卡出错时整个服务退出并按 4.5 重启,这一点和 Swift 相同。
- 只适配 V100(SM70)。GGUF 路径只在 4 卡 TP4 上验证,1 / 2 / 8 卡没有测。


### 11.7 Current native I8G64 vision evidence

The dense I8G64 eager profile and Flash I8G64 QSA graph profile each completed
all twelve actual image requests plus a correct final caption and normal EOS.
Each target has three repetitions and 256 output tokens. The first requested
8192-input target actually used 8390 positions because image/template overhead
was not yet calibrated; 16384, 32768 and 131072 matched their targets. Input
counts include the template and image expansion. The largest measured input
is 131072, not proof of a maximum-context or concurrent capacity limit.

Dense I8 eager and the retained F16 graph control differ in binary and graph mode; their difference cannot be attributed solely to KV quantization. A native matrix does not qualify a subsequently built portable package. The separate full40 DeepSeek native matrix passed with its own model-specific KV. The original G1/G2 failures remain disclosed and 8.5 ms/token is not achieved.


## 12. DeepSeek-V4.1 IQ2_XXS

`start-dsv41.sh` starts the full 40-layer model in the foreground on four V100
32GB GPUs. Its default model layout retains the Beta-qualified TP4 profile, including the vision tower:
fast attention and FFN, single-token decode graphs, standard memory,
host experts from layer 0, a 288-slot device-managed expert cache, and 64-token
prefill chunks. The maximum model length is 33,792 tokens, the sequence limit
is 8, and prefix caching is disabled. The expert cache copies the original
encoded weights without further quantization. These settings do not guarantee
that arbitrary concurrent requests fit in memory.

The package contains no weights. Use the four IQ2_XXS model shards, the matching
Engram GGUF sidecar, and the matching vision projector. The sidecar must keep
the filename recorded in `deepseek41.engram.file` and sit next to the first
model shard. Pass only the four model shards in `SHARDS`; Engram is opened
separately by the loader. No model preparation or model download is performed.
Bash 4 or newer and Python 3 are required. The implementation was tested on a
host with about 250 GiB RAM; host experts need pinned memory and Engram uses the
host page cache. The loader checks its pinned-memory budget before loading.

```bash
SHARDS='/models/dsv41/model-00001-of-00004.gguf;/models/dsv41/model-00002-of-00004.gguf;/models/dsv41/model-00003-of-00004.gguf;/models/dsv41/model-00004-of-00004.gguf' \
MMPROJ='/models/dsv41/mmproj.gguf' \
GPUS=0,1,2,3 ./start-dsv41.sh
```

The filenames above are examples; use the actual shard and projector names.
The launcher reads `general.architecture=deepseek41` and the Engram filename
from the first shard before starting. The model loader validates the checkpoint
contents. `MMPROJ` is required for this profile even for text-only requests;
it avoids relying on automatic projector discovery. Image inputs were checked
with 448 x 448 color samples; arbitrary image sizes and video are not qualified.

Optional variables are `BIN`, `GPUS`, `LISTEN_HOST` (default `127.0.0.1`),
`LISTEN_PORT` (default `1234`), and `LOG_DIR` (default `logs-dsv41` in the
package). `GPUS` takes exactly four distinct physical GPU indices and defaults
to `0,1,2,3`, independently of inherited `CUDA_VISIBLE_DEVICES`. `DRY_RUN=1`
prints the command after checking the local model files. Use a second terminal
for HTTP requests; press Ctrl-C in the launch terminal to stop the service.
This launcher has no restart loop. A TP rank fault stops the group; the CLI
exit status is preserved. `stop.sh` and the restart settings of `start.sh`
belong to the other package flows.

For a short text smoke after `/health` answers:

```bash
LISTEN_PORT=1234 ./smoke-test.sh
```

The source integration has passed full40 serving, text and image smoke, streaming,
cancellation, concurrency, and a single-needle 32K retrieval check in documented
configurations. The final Beta package qualification is listed in the release
validation record. It does not claim the 8.5 ms/token performance target or broad
quality qualification. Natural-route four-layer numerical failures are retained
in the source evidence. Multirow graph capture is disabled; non-single-token
calls stay eager. PP2xTP2 has separate service evidence and is not exposed by
this launcher or claimed bit-exact to TP4. Eight-GPU execution, speculative
decoding, larger contexts, DSML tool generation and broad multimodal evaluation
remain outside this Beta's qualification. See `docs/src/content/docs/guides/perf/deepseek41-v100.md` for DeepSeek-V4.1 runtime controls.


### 12.1 Alpha process policy and explicit layout

The Alpha launcher defaults to `DSV41_DISABLE_THP=1`. The included Python
wrapper sets and verifies Linux `PR_SET_THP_DISABLE` before executing the CLI;
its policy is inherited by TP workers. This changes only the model process
and its descendants, not the host's global transparent-huge-page settings.
Set `DSV41_DISABLE_THP=0` to opt out. The wrapper fails before model execution
if the requested policy cannot be applied or verified.

An owned startup profile on a fragmented host found 99.96% of sampled CPU
stacks in anonymous huge-page faults and synchronous memory compaction.
With process THP disabled, weight packing and copying became the leading
sampled work. These startup samples are not an inference speed result or a
controlled startup speedup ratio; file-cache states differed. The 320-slot
configuration then reached a real CUDA allocation failure, preserved as a
failed startup with no inference rows. A fresh 304-slot configuration became
ready in 155.19 seconds and its requested matrix is running.

The following variables select the explicit layout; defaults are shown:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DSV41_MEMORY` | `standard` | `standard` or `compact` working storage |
| `DSV41_HOST_EXPERTS_FROM` | `0` | First layer with host expert weight storage |
| `DSV41_HOST_CACHE_SLOTS` | `288` | Device expert cache slots per host-backed layer and TP rank |
| `DSV41_MAX_MODEL_LEN` | `33792` | Configured input plus output context limit |
| `DSV41_MAX_SEQS` | `8` | Maximum active sequences |
| `DSV41_DISABLE_THP` | `1` | Process-local THP disable, or `0` to opt out |

The new native single-stream matrix uses this explicit profile:

```bash
SHARDS='/models/dsv41/model-00001-of-00004.gguf;/models/dsv41/model-00002-of-00004.gguf;/models/dsv41/model-00003-of-00004.gguf;/models/dsv41/model-00004-of-00004.gguf' \
MMPROJ='/models/dsv41/mmproj.gguf' \
DSV41_MEMORY=compact DSV41_HOST_EXPERTS_FROM=1 DSV41_HOST_CACHE_SLOTS=304 \
DSV41_MAX_MODEL_LEN=132096 DSV41_MAX_SEQS=1 DSV41_DISABLE_THP=1 \
GPUS=0,1,2,3 ./start-dsv41.sh
```

A slot holds the encoded gate/up/down weight slices for an expert on that
rank. Reducing the slot count keeps all original experts and their weight
precision; it reduces device cache capacity and can increase host-to-device
refills. These weight slots are separate from KV activation storage. The DS
cache uses model-specific F16 window/source/index tensors after prescribed
low-precision round trips, with F32 compressor carry; generic I8G64 is not connected. KV metadata requires both
`DSV41_KV_OBSERVE=1` and `RUST_LOG=warn,mistralrs=info,dsv41_kv=info` and
accounts for logical StateBook-owned tensors, not the physical CUDA allocator.
The 132096 limit is configured capacity, not an experimentally established
hardware maximum. Current per-model results and prior startup failures are in
the independent Alpha benchmark record linked in section 11.7.


## 13. GLM-5.3-Flash NVFP4(8 卡)

0.0.6 新增。8 张 V100-SXM2-32GB 分成两个流水线阶段:阶段 0 = GPU 0-3(前 24 层、嵌入与 TP4 切分的 24 层视觉塔,对外提供 HTTP),阶段 1 = GPU 4-7(其余层和输出头,不占视觉显存)。每个阶段是 4 个张量并行 rank,必须在同一个 NVLink 岛上。支持文本和图片输入(不支持视频);包里不含权重。

启动器、配置样例和完整运维说明在 `glm5-serve/`(`glm5-serve/README.md`),它不走 `start.sh`,也没有自动重启:

```bash
cd glm5-serve
cp glm5-serve.env.example glm5-serve.env
# 编辑 glm5-serve.env：填入 BIN（mistralrs 路径）、MODEL_DIR（GLM-5.3-Flash NVFP4 目录）与 DFlash2 drafter 路径；
# 按本机情况设置 LIB_DIRS、CPU_LIST、LISTEN_HOST、LISTEN_PORT

# v0.1.3 最佳启动参数 · 档位 A（首推 8 卡 HTP8 + 2M ColdLatentTier KV 池 + TP4 W8 DFlash2 + PLD）：
# 直接使用 glm5-serve.env.example 默认参数即可启动：
./glm5-serve.sh start

# 档位 B（PP2xTP4 生产档：BOUNDARY=25 + gpu_cache=2048 + kda_state=f32 + PLD + TP4 W8 DFlash2）：
TOPOLOGY=pp2 BOUNDARY=25 GLM5_HIERARCHICAL_TP8=0 SERVED_MODEL_NAME=GLM-5.3-Flash \
GLM5_PP_MULTI_SPEC_MAX_SLOTS=8 GLM5_SPEC_TREE=off GLM5_MIXED_PREFILL_ROWS=4096 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,gpu_cache=2048,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph,kda_state=f32" \
MISTRALRS_ADAPTIVE_SPEC_K=1 MISTRALRS_MAX_THINK_TOKENS=2048 \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./glm5-serve.sh start

./glm5-serve.sh status --deep    # 进程、/health、KV 池、显存，并发一个 4 token 的请求
./glm5-serve.sh stop
```

### 13.1 DeepSeek-V4.1-Flash MXFP4 8 卡 HTP8 启动（v0.1.3 Wave 3C）

针对 HuggingFace `MXFP4` 格式的 `DeepSeek-V4.1-Flash`（含 REAP 剪枝模型），直接使用 `scripts/v100/start-dsv41-mxfp4.sh`：

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-MXFP4 \
BIN=/path/to/mistralrs \
DSV41_ENGRAM_SHARED_CACHE_GIB=64 \
LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./start-dsv41-mxfp4.sh
```

默认开启 8 卡 HTP8、`64 GiB` 跨进程 `/dev/shm` 共享 Engram `RowCache`、`PairHandoff` 双岛预填去重、`IO_WORKERS=16`、`ScaleMmap mlock`、交错预填与 `B=2..8` 批解码注意力，支持 `256K × 8` 并发推理。

引擎选项通过 `GLM5_NEXT`(即 `--glm5-next`,逗号分隔的 `key=value`)传入,常用的几项:

| 键 | 默认 | 含义 |
|---|---|---|
| `kv` | `i8g64` | KV 格式,`i8g64` 或 `f16` |
| `gpu_cache` | `auto` | 前缀缓存的显存层,`auto` 或 MiB;`0` 关闭 |
| `ram_cache` | `4096` | 前缀缓存的主机内存层,每个 rank 的 MiB;`0` 关闭。显存层放不下的块降级到这里,命中时成批传回显卡 |
| `prompt_ids` | `replicated` | 提示词只在第一个 rank 分词,token 下发给其余 rank;`local` = 每个 rank 自己分词(0.0.6 之前的行为) |
| `chunk` / `chunk_shared` | `4096` / `1024` | 预填块行数;有别的序列在解码时用小块 |
| `load` | `direct` | 权重加载器;`reference` 是较慢的对照路径 |

本包在开发机上的实跑(2026-11-12,8 x V100,包内二进制、包内库和 `glm5-serve.sh`,默认选项,每项一次):

| 项目 | 结果 |
|---|---|
| 启动到就绪(权重已在页缓存) | 64 秒、50 秒(两次加载) |
| KV 池 | 1,756,482 个位置 |
| 单流解码 | 每 token 11.92 ms |
| 4 路并发解码(各 1K 提示、256 token) | 每流每 token 14.38 ms,合计 273 tok/s,输出与单流相同 |
| 16K / 32K / 64K / 128K / 256K 依次发送(后一个与前一个共用开头一段,部分命中) | 2.6 / 3.1 / 5.3 / 11.5 / 21.7 秒 |
| 同一提示词再次请求 | 0.035 / 0.064 / 0.121 / 0.223 / 0.435 秒 |
| 杀掉阶段 1 的一个 rank | 0.6 秒后整组以退出码 70 退出,显存释放 |

更早的开发构建(2026-11-12 上午,源码树的原生构建,合入服务端批解码和新预填内核之前;KV I8G64,最大长度 262,400,贪心解码,每个配置跑一次):

| 项目 | 结果 |
|---|---|
| 就绪时间(权重已在页缓存) | 44 到 54 秒 |
| KV 池 | 约 170 万个位置(阶段 0 每位置 3552 B) |
| 冷提示词首 token,前缀缓存关,16K / 32K / 64K / 128K / 256K | 2.9 / 5.0 / 9.6 / 19.1 / 39.3 秒 |
| 同样五个提示词依次发送、缓存开(后一个与前一个共用开头一段,部分命中) | 2.9 / 3.3 / 5.6 / 12.1 / 22.8 秒 |
| 同一提示词再次请求(前缀命中,默认 `gpu_cache=auto`) | 0.055 / 0.058 / 0.162 / 0.253 / 0.583 秒 |
| 同上,只开主机内存层(`gpu_cache=0,ram_cache=15360`) | 0.055 / 0.081 / 0.149 / 0.319 / 0.58 秒 |
| 单流解码 | 每 token 11.9 ms(84 tok/s) |
| 4 路并发解码 | 每流每 token 29.7 ms,合计 133 tok/s |
| 每张卡显存峰值 | 26.4 到 28.2 GB |

已知情况:

- 一个 rank 出错时 8 个进程在几秒内全部以退出码 70 退出,显存释放,需要手动再 `start`。导出 `MISTRALRS_ENGINE_STALL_REPORT_S` 和 `MISTRALRS_ENGINE_STALL_STOP_S`(秒)可以打开引擎卡死监视;开发机上把一个 rank 停住后,120 秒的限制让两个阶段在 122 秒时退出。
- 多路长提示词同时解码时,输出 token 与单路运行不保证逐个一致(批内行数不同,数值路径不同)。
- 2K 参考提示词的贪心输出与离线参考驱动不同:本包在第 30 步(共 32 步),更早的开发构建在第 9 步,原因未定位。新内核改变了求和顺序,本包与更早构建的输出在长生成里也会分叉(1K 提示词在第 38 个 token)。
- 推测解码(DFlash2 草稿模型)有代码和测试,不在本包的验收范围内。
- 冷页缓存下首次加载要把约 182 GB 的模型文件读进内存,期间会挤占主机上其他服务的页缓存;主机空闲内存碎片化时保持 `THP=off`(默认)。

完整验收表见发布说明。
