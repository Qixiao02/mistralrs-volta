<div align="center">

<img src="res/volta/banner.svg" alt="mistralrs-volta v0.1.5：Tesla V100 (SM70) 专属高速推理引擎，GLM-5.3 4x500K 冷层解码 7.66x (104.2 tok/s)、Qwen3.8 4 卡 8M (16x512K) Host-KV + INT8 索引与 482K 捞针 63 tok/s、PP2 跨段 vote_min 死锁根治" width="100%">

<br/>

**让无 FP8 / BF16 硬件的 Tesla V100 原生高速运行 256K–1M 超长上下文 NVFP4 / MXFP4 大模型**

基于 [mistral.rs](https://github.com/EricLBuehler/mistral.rs) · 三旗舰主力：**GLM-5.3-Flash NVFP4**（`v0.1.5` `PP2/HTP8 + 2.1 KiB 池级冷存 7.66×`）· **Qwen3.8-Flash-Next NVFP4**（4 卡 **`8M (16×512K)` Host-KV + INT8 索引 + MTP4** / 8 卡 `HTP8+MTP5`）· **DeepSeek-V4.1-Flash MXFP4**（8 卡 `HTP8` Wave 3C）

[![Version](https://img.shields.io/badge/version-v0.1.5-A6E22E?style=flat-square)](https://github.com/Qixiao02/mistralrs-volta/releases/tag/v0.1.5)
![GPU](https://img.shields.io/badge/GPU-Tesla%20V100%20SM70-76B900?style=flat-square&logo=nvidia&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%2B%20NCCL-22D3EE?style=flat-square)
![API](https://img.shields.io/badge/API-OpenAI%20%7C%20Responses%20%7C%20Claude-38BDF8?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-3DA639?style=flat-square)

<br/>

<img src="res/volta/stats.svg" alt="v0.1.5 核心性能对比：GLM-5.3 4x500K 冷层解码 7.66x 至 104.2 tok/s、HTP8 48.4 tok/s (3.7x)；Qwen3.8 4 卡 TP4 8M (16x512K) Host-KV + INT8 索引仅占 3,537 MB/卡 (-46.9% HBM)、482K 捞针精确命中 @ 63.0 tok/s、16x16K 251.5 (+23%)、16x64K 209.4 tok/s (2.62x)；PP2 共享前缀跨冷层 4/4 全过零 vote_min 零 DMAR" width="100%">

<sub>注：卡片内均为同机实测前后对比；`v0.1.5` 双旗舰 Host-KV `16×512K` 与 Issue #1 回归、`v0.1.4` Wave 4+5、`v0.1.3` HTP8 / DSv4.1f Wave 3C 数据完整出处与口径见 <a href="res/volta/DATA-SOURCES.md">数据来源清单</a>。</sub>

<br/><br/>

<img src="res/volta/tech.svg" alt="v0.1.5 十大核心能力：NVFP4 重排 (-40% ALU)、2.1 KiB 池级异步 LRU、Qwen 8M Host-KV、INT8 136B 稀疏索引、INT4G16 + 前向 DAG、512K QSA 零截断、B=16 MTP4 / 8+8 投机、/dev/shm 4x 去重、KDA/GDN 批量 R4I8、PP2 抗死锁零崩溃" width="100%">

<br/>

[30 秒选型](#-30-秒选型指南) · [快速开始与最佳参数](#-快速开始) · [v0.1.5 Host-KV 与核心特性](#-v015-host-kv-16512k-全栈与-sm70-核心技术特性) · [实测性能](#-实测性能) · [内存 KV 与 L2 LRU](#4-i8g64-kv-显存节省与主机内存host-ram缓存配置全解) · [架构与代码](#-架构与代码地图) · [已知边界](#-已知边界) · [文档索引](#-文档索引)

</div>

---

## 🎯 30 秒选型指南

本项目聚焦三款在 Tesla V100（SM70）上完成全栈内核重铸、8 卡 Hierarchical TP8（HTP8）与多环境混沌验证的旗舰大模型，开箱提供兼容 OpenAI（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）的 HTTP 服务、`--served-model-name`、`continuous_usage_stats` / 真实 `cached_tokens`、Schema 流式工具调用与内置 Web UI（`/ui`）：

<p align="center"><img src="res/volta/models.svg" alt="旗舰模型架构：GLM-5.3-Flash NVFP4、Qwen3.8-Flash-Next NVFP4 与 DeepSeek-V4.1-Flash MXFP4" width="100%"></p>

| 维度 | 🟢 GLM-5.3-Flash NVFP4（含 `Sage-S2.1-Flash` W4A16） | 🔵 Qwen3.8-Flash-Next NVFP4（含 `Swift-1.5` / `RadixArk`） | 🟣 DeepSeek-V4.1-Flash MXFP4（含 REAP 剪枝 / GGUF） |
| --- | --- | --- | --- |
| **硬件拓扑** | **8 × V100-SXM2-32GB**（**`v0.1.5` `HTP8+INT4G16`** 或 **`PP2 B23/B24 + 2M 池级冷存`**） | **4 × V100**（`TP4 + MTP4` + **`v0.1.5` `8M` Host-KV**）或 **8 × V100**（`HTP8 + MTP5`） | **8 × V100-SXM2-32GB**（**`v0.1.3+` Wave 3C `HTP8`**；另支持 4 卡 GGUF） |
| **模型结构** | 45 层（34 KDA + 11 DSA MLA），288 专家 MoE，~195 GB + DFlash2 | 48 层（12 QSA + 36 GDN）+ 512 专家 + FP8 PLE + `MTP4/MTP5` | 40 层（稀疏 MQA + 压缩索引 + mHC）+ HF `MXFP4` 专家 + `FP8 Engram` |
| **输入模态** | 文本 + 图片（24 层视觉编码器 TP 切分） | 文本为主，支持视觉塔扩展（`VISION=1`） | 文本 + 视觉扩展（mmproj ViT） |
| **生成速度 `[M]`** | `v0.1.5`：`4×500K` 冷层解码 **PP2 `104.2`**（**`7.66×`**）/ **HTP8 `48.4`**（**`3.7×`**）；热池短文 **`200–210`**、`128K` **`142–161`**、`B=8` **`286–293`**（跨岛 NVLink 节点可达 `380–450+`），支持 **`B=16`** | 纯 HBM `TP4+MTP4`：`B=1` **`212–248`**、`B=8` **`859.5`**；**`v0.1.5` 4 卡 `8M` Host-KV**：**`482K` `63.0`**、`16×16K` **`251.5`**（`+23%`）、`16×64K` **`209.4 tok/s`**（`2.62×`） | 真实代码语料纯并发解码：`B=1` **`59.3–61.3`**、`B=4` **`101.9–121.6`**、`B=8` **`154.2–162.2 tok/s`**（`256K × 8` **`119.0 tok/s`**, `8/8 PASS`） |
| **预填 / 首字 `[M]`** | `HTP8` `16K` **`6,456`** / `48K` **`6,135`**（`3.33×`）/ `128K` **`5,907`**；`PP2` `128K` **`6,673`**（`20.5 s`）；`4×500K` 总墙钟 **`532.9 s`**（`-19.5%`）；热恢复 **`0.24–0.58 s`** | 16K 8 路冷预填 **`7,982.2 tok/s`** · `B=1` TTFT **`163 ms`** · 128K **`9,092 tok/s`** · **`v0.1.5` 482K 75% 深度大海捞针 `1/1` 精确命中** | 真实代码语料（`cached=0`）：`16K` **`4,517–4,764`**、`32K` **`5,044–5,125`**、`128K` **`3,006`**、`256K` **`2,525 tok/s`** |
| **显存与扩展** | **`v0.1.5` 池级 2M–8M 冷热分层 + `/dev/shm` 同岛去重（`4×500K` 仅占 `2.9 GiB`）+ 分片 `kpool`** + `B=16` 批量 `LeapQuant` | **`v0.1.5` `ColdQsaTier` + `INT8` 136B `block_keys`（4 卡 `8M` 仅 `3,537 MB/卡`，省 46.9%）** + 自适应 `auto` GPU Pool LRU + `2-head /dev/shm` 去重 | **64 GiB 跨进程 `/dev/shm` 共享 Engram `RowCache`** + `PairHandoff` + `256K×8` 峰值 `29.7 GiB` |
| **适合场景** | 8 卡超长多子代理（`4×125K` 至 `4×500K`）、代码编辑、工具调用与图文服务 | 4 卡/8 卡高吞吐 Agent、代码补全、长文档高频前缀复用与超低尾延迟 | 8 卡 DeepSeek-V4.1 MXFP4（含 REAP 剪枝）超长代码库分析与多并发推理 |

> **选型提示**：同架构且采用标准 NVIDIA ModelOpt `NVFP4` / `W4A16_NVFP4`（每 16 个值一组 `E4M3` scale）或标准 HF `MXFP4`（每 32 个值一组 `E8M0` scale）的模型均可原生适配；第三方自定义压缩格式（如 `csf_32x2_v1` 或 `MXFP8` 稠密壳）需先离线解包为标准格式再加载。

---

## 🚀 快速开始

### 1. 预编译便携包安装（推荐）与源码构建

- **硬件与系统**：Linux x86_64（`glibc >= 2.35`，Ubuntu 22.04 / 24.04，CPU 支持 AVX2 / `x86-64-v3`），4 × 或 8 × NVIDIA Tesla V100-SXM2-32GB（驱动 `>= 525`，建议 `ulimit -l unlimited`）
- **方式 A：下载 GitHub Releases 预编译 `.tar.gz` 便携包（推荐，免编译）**

在 [Releases `v0.1.5`](https://github.com/Qixiao02/mistralrs-volta/releases/tag/v0.1.5) 提供两个归档与校验文件（包内脚本全部规范为 LF 换行）：
- `mistralrs-v100-0.1.5-linux-x86_64.tar.gz`（~72 MB）：便携版 `bin/mistralrs`（SM70 专属 + `x86-64-v3` 兼容，含 `v0.1.5` Host-KV `16×512K` 双旗舰全栈与 Issue #1 根治修复）及全套 V100 启动/运维脚本（`start.sh`、`start-dsv41-mxfp4.sh`、`glm5-serve/` 等）；
- `mistralrs-v100-0.1.5-cuda12-libs.tar.gz`（~935 MB，可选）：内置未修改的 NVIDIA CUDA 12.8 运行库（`cudart` / `cuBLAS` / `cuBLASLt` / `cuRAND`）与 NCCL 2.27.5；若宿主机已装 CUDA 12.x + NCCL 2.x 或已保留 `v0.1.3/v0.1.4` 同名 `lib/` 目录可直接复用，若缺库或系统为 CUDA 11/13 则解压叠加到同一目录即可（不修改系统库）。

```bash
VER=0.1.5
BASE="https://github.com/Qixiao02/mistralrs-volta/releases/download/v${VER}"
# 国内网络若直连缓慢，可替换为镜像前缀：
# BASE="https://gh-proxy.com/https://github.com/Qixiao02/mistralrs-volta/releases/download/v${VER}"

# 1) 下载核心包与校验清单（宿主机缺 CUDA 12.x / NCCL 2.x 时一并下载 cuda12-libs）
curl -fLO "${BASE}/mistralrs-v100-${VER}-linux-x86_64.tar.gz"
curl -fLO "${BASE}/SHA256SUMS.txt"
# 可选（若宿主机缺 CUDA 12.8 / NCCL 2.27.5 运行库）：
curl -fLO "${BASE}/mistralrs-v100-${VER}-cuda12-libs.tar.gz"

# 2) 校验 SHA-256 并解压（两个 tar 包均展开到同一目录 mistralrs-v100-0.1.5/）
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf "mistralrs-v100-${VER}-linux-x86_64.tar.gz"
# 可选：叠加 CUDA 12.8 + NCCL 2.27.5 运行库到 mistralrs-v100-0.1.5/lib/
tar -xzf "mistralrs-v100-${VER}-cuda12-libs.tar.gz"

# 3) 自检环境并启动（脚本会自动优先加载包内 bin/mistralrs 与 lib/）
cd "mistralrs-v100-${VER}"
./check-env.sh
```

> 解压后目录内直接包含 `bin/mistralrs`、`start.sh`（Qwen3.8 TP4/TP8/HTP8）、`start-dsv41-mxfp4.sh`（DeepSeek-V4.1 MXFP4 HTP8）和 `glm5-serve/glm5-serve.sh`（GLM-5.3 HTP8/PP2），无需额外安装依赖。

- **方式 B：从源码构建**（CUDA 12.x，实测 12.8.93 含 `nvcc` + NCCL 2.27.5 + Rust stable）

```bash
# 编译只启用 V100 (sm_70) 内核的二进制；默认针对本机 CPU，可按需切换 portable 脚本
cargo build --release -p mistralrs-cli --bin mistralrs --features "cuda v100 nccl"
```

如需构建跨机便携二进制（`x86-64-v3`），可在编译命令前设置 `RUSTFLAGS="-C target-cpu=x86-64-v3"` 并随目标环境的 CUDA 12.x / NCCL 运行时库分发。

---

### 2. GLM-5.3-Flash NVFP4（`v0.1.4` 旗舰 `HTP8 + INT4G16 + 弹性 2M KV` & `PP2×TP4 BOUNDARY=23 + 2M ColdTier`）

`glm5-serve.sh` 支持单阶 8 卡层级张量并行（**`v0.1.4` 全能首推 `TOPOLOGY=tp8` + `GLM5_HIERARCHICAL_TP8=1` + `MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4`**）与双岛两阶流水（**`TOPOLOGY=pp2, BOUNDARY=23, GLM5_PP_ADAPTIVE_CHUNK=1, kda_state=leapquant`**，支持纯 HBM 极速预填或叠加 2M `ColdLatentTier` 支撑 **`4×500K`（2.1M）极限多子代理并发**）。详细参数见 [glm5-serve 运维手册](scripts/v100/glm5-serve/README.md) 与 [glm5-serve.env.example](scripts/v100/glm5-serve/glm5-serve.env.example)：

```bash
cd scripts/v100/glm5-serve
cp glm5-serve.env.example glm5-serve.env   # 填写 BIN、MODEL_DIR 与 DFlash2 drafter 路径

# 【v0.1.4 旗舰全能 Profile A（8 卡 HTP8 + INT4G16 + 弹性 2M ColdLatentTier + DFlash2）】
# 48K 预填 6,135 / 128K 5,886-5,907 tok/s；短文解码 200-210 / 48K 147-173 / 128K 142-161 tok/s；
# 4x125K (544K) 与 4x500K (2.1M) 并发全过零崩溃（跑单路 500K-1M 时将 MAX_MODEL_LEN 设为 550000 或 1048576）
# glm5-serve.env.example 已默认预填以下全套最佳参数，可直接 ./glm5-serve.sh start：
TOPOLOGY=tp8 GPUS_TP8=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
SERVED_MODEL_NAME=GLM-5.3-Flash-HTP8-DFlash2 MAX_MODEL_LEN=262400 MAX_SEQS=8 \
MIMALLOC_PURGE_DELAY=0 MISTRALRS_V100_LOAD_THREADS=8 TOKIO_WORKER_THREADS=16 \
MISTRALRS_V100_PUSH_ALLREDUCE=1 MISTRALRS_V100_P2P_RS_AG=1 MISTRALRS_V100_P2P_RS_HC_COMBINE=0 \
GLM5_HIERARCHICAL_TP8=1 GLM5_MLA_DCP2=0 MISTRALRS_V100_ISLAND_ALLREDUCE=1 \
MISTRALRS_V100_ISLAND_AR_COMPRESS=1 MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4 \
GLM5_COMM_OVERLAP=1 GLM5_SHARDED_MHC=1 GLM5_MHC_FUSED_ZC_PROXY=0 GLM5_MOE_W2_ATOMIC_FREE=1 \
GLM5_MLA_PREFILL_BQ=auto GLM5_DENSE_W8=all GLM5_EP2_INTERLEAVE=1 GLM5_SPEC_TREE=off MISTRALRS_GLM5_SPEC_AHEAD=1 \
MISTRALRS_ADAPTIVE_SPEC_K=0 GLM5_ADAPTIVE_SPEC_K_MID=5 GLM5_ADAPTIVE_SPEC_K_LARGE=3 \
GLM5_ACTIVE_HOT_KV_TOKENS=32768 GLM5_ACTIVE_COLD_RAM_MIB=16384 GLM5_ACTIVE_MAX_HOT_SEQS=8 \
GLM5_COLD_PREFILL_SUBTILE=256 GLM5_COLD_STAGE_DMA=1 \
MISTRALRS_POOL_WASH_FRAG_MIB=1280 MISTRALRS_POOL_WASH_AVAIL_MIB=2048 MISTRALRS_POOL_WASH_HARD_AVAIL_MIB=1024 \
MISTRALRS_VRAM_ADMISSION_MARGIN_MIB=768 MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,chunk=8192,chunk_shared=4096,kv_tokens=2097152,headroom=1536,gpu_cache=0,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,dense_w8=all,index_decode=sharded,kda_step=pinned,kda_state=f32,kda_ckpt=r4i8,pld=auto,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,drafter_exec=graph,spec_k=7" \
./glm5-serve.sh start

# 【Profile B（双岛 PP2×TP4 纯 HBM 极速预填档）】：BOUNDARY=23 + 自适应短块 + 批量 leapquant
# 128K 预填 6,673 tok/s（历史新高）、MIXED_B4 5,016 tok/s（+26.6%）、多省 +1.0 GiB/卡显存
TOPOLOGY=pp2 BOUNDARY=23 GLM5_HIERARCHICAL_TP8=0 SERVED_MODEL_NAME=GLM-5.3-Flash-PP2TP4-DFlash2 \
GLM5_PP_MULTI_SPEC_MAX_SLOTS=8 GLM5_SPEC_TREE=off GLM5_MIXED_PREFILL_ROWS=4096 GLM5_PP_ADAPTIVE_CHUNK=1 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,gpu_cache=2048,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph" \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./glm5-serve.sh start

# 【Profile C（PP2×TP4 + 2M ColdLatentTier 极限超长并发档）】：4×500K（2.1M）零告警、比 HTP8 快 58%
TOPOLOGY=pp2 BOUNDARY=23 MAX_MODEL_LEN=550000 GLM5_HIERARCHICAL_TP8=0 \
SERVED_MODEL_NAME=GLM-5.3-Flash-PP2TP4-DFlash2 GLM5_PP_MULTI_SPEC_MAX_SLOTS=8 GLM5_SPEC_TREE=off \
GLM5_MIXED_PREFILL_ROWS=4096 GLM5_PP_ADAPTIVE_CHUNK=1 \
GLM5_ACTIVE_HOT_KV_TOKENS=32768 GLM5_ACTIVE_COLD_RAM_MIB=16384 GLM5_ACTIVE_MAX_HOT_SEQS=8 \
GLM5_COLD_PREFILL_SUBTILE=256 GLM5_COLD_STAGE_DMA=1 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,kv_tokens=2097152,headroom=1536,gpu_cache=0,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph" \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./glm5-serve.sh start
```

常用运维与对话测试命令：

```bash
./glm5-serve.sh status --deep    # 退出码 0 表示健康；--deep 会真实执行一次 4 token 探针请求
./glm5-serve.sh stop             # 整组优雅退出并回收全部 8 张卡显存与共享内存

curl http://127.0.0.1:8196/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "GLM-5.3-Flash-HTP8-DFlash2",
  "messages": [{"role": "user", "content": "用三句话总结 Transformer 与线性注意力的分工"}],
  "max_tokens": 1024
}'
```

> **提示**：HTP8 最佳档通过 `GLM5_ACTIVE_HOT_KV_TOKENS=32768` + `GLM5_ACTIVE_COLD_RAM_MIB=16384` 将 8 卡有效 KV 池拉升至 **2,097,152（2M）positions**，并按并发数自动分档 `spec_k`（`B=1..2 -> 7`、`B=3..4 -> 5`、`B=5..8 -> 3`），同时兼顾高并发 256K 稳定性与极致单流响应速度。

---

### 3. Qwen3.8-Flash-Next NVFP4（`v0.1.3` 一键 `TP4 / TP8 / HTP8 + MTP5` 启动）

`v0.1.3` 在 [scripts/v100/start.sh](scripts/v100/start.sh) 中内置 `TOPOLOGY=auto|tp4|tp8|htp8` 自动选档，统一开启严模式 VT-d 安全配置（`MISTRALRS_V100_PLE_MAP=0`）、`GDN_FAST_RING`、`DENSE_W8`、`SHARDED_VERIFY_HEAD` 与 4 层显存洗牌守护：

| 拓扑 | 卡数 (`GPUS`) | KV 池 (`--pa-context-len`) | 前缀缓存 | 分块 / 批上限 | 投机解码 | 适用场景与关键特性 |
| --- | --- | ---: | ---: | --- | --- | --- |
| **`tp4`**（4 卡默认） | `0,1,2,3` | `163840`（视觉 `131072`） | `12` | `20480` | `MTP4` | 4 卡单岛 NVLink；`shortest-remaining` 调度，留足 ~6.8 GiB/卡余量 |
| **`tp8`**（8 卡扁平） | `0..7` | `262144`（视觉 `196608`） | `16` | `8192` | `MTP4` | 全 NVSwitch 8 卡或扁平 TP8 对照（`NCCL_P2P_LEVEL=NVL`） |
| **`htp8`**（**8 卡默认**） | `0..7` | `262144`（视觉 `196608`） | `16` | `8192` | **`MTP5 + EMA`** | **双 4 卡岛旗舰档**：`QWEN_HIERARCHICAL_TP8=1`、`hybrid_ep2`、`MTP5_EMA=1`（~14.2 GiB/卡余量） |

```bash
ulimit -l unlimited
cd scripts/v100

# 方式 A：推荐通过 start.sh 按拓扑自动应用 v0.1.3 最佳参数
TOPOLOGY=htp8 GPUS=0,1,2,3,4,5,6,7 MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
  BIN=../../target/release/mistralrs LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 ./start.sh --daemon

# 4 卡单岛最佳启动（TP4 + MTP4）：
TOPOLOGY=tp4 GPUS=0,1,2,3 MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
  BIN=../../target/release/mistralrs LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 ./start.sh --daemon

# 方式 B：直接调用 mistralrs serve（4 卡 TP4 + MTP4 + 16 GiB L1/L2 LRU 示例）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=8 \
MISTRALRS_V100=1 MISTRALRS_CUDA_GRAPHS=1 MISTRALRS_V100_PLE_MAP=0 \
MISTRALRS_V100_GDN_LEAPQUANT=1 MISTRALRS_V100_GDN_FAST_RING=1 \
MISTRALRS_V100_DENSE_W8=1 MISTRALRS_V100_PUSH_ALLREDUCE=1 \
MISTRALRS_PAGED_SWAP_MIB=16384 MISTRALRS_PAGED_L2_CACHE_MIB=16384 \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./target/release/mistralrs serve --host 0.0.0.0 -p 8196 \
  -m /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --served-model-name Qwen3.8-Next-Flash --dtype f16 --pa-cache-type i8g64 \
  --pa-context-len 163840 --max-seq-len 131072 --max-batch-size 8 --max-seqs 8 \
  --prefix-cache-n 12 --max-num-batched-tokens 20480 --max-prefill-chunk-tokens 20480 \
  --mtp --mtp-n-predict 4
```

> **提示**：`--prefix-cache-n` 必须大于 `0`（推荐 `12` / `16`），统一 `L1+L2 LRU`（Paged KV + QSA + 36 层 GDN）才会激活；思考内容返回在 `reasoning_content`，正文在 `content`；Web 界面位于 `http://127.0.0.1:8196/ui`。

---

### 4. DeepSeek-V4.1-Flash MXFP4（`v0.1.3` Wave 3C 8 卡 `HTP8 + 64 GiB 共享 Engram`）

针对 HuggingFace `MXFP4`（含 REAP 剪枝模型），`v0.1.3` 提供一键脚本 [scripts/v100/start-dsv41-mxfp4.sh](scripts/v100/start-dsv41-mxfp4.sh)，默认激活 **64 GiB 跨进程 `/dev/shm` 共享 Engram `RowCache`**、`PairHandoff` 预填双岛去重读、`IO_WORKERS=16`、`ScaleMmap mlock`、交错预填与 `B=2..8` 批解码注意力：

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-MXFP4 \
BIN=./target/release/mistralrs \
SERVED_MODEL_NAME=DeepSeek-V4.1-Flash-MXFP4 \
DSV41_ENGRAM_SHARED_CACHE_GIB=64 \
LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./scripts/v100/start-dsv41-mxfp4.sh
```

> **提示**：64 GiB 跨进程共享 Engram 缓存由 8 个 rank 通过 `/dev/shm` 共享同一份物理内存（总占主机内存 64 GiB，而非 8×64 GiB），主机内存较小时可按需调小 `DSV41_ENGRAM_SHARED_CACHE_GIB=16` 或 `32`。

<details>
<summary><b>展开：v0.1.3 核心开关一览表</b></summary>

#### 核心开关一览（v0.1.3）

| 变量 / 参数 | 作用说明 | 默认 / 推荐值 |
| --- | --- | --- |
| `TOPOLOGY=tp8` + `GLM5_HIERARCHICAL_TP8=1` | GLM-5.3 `v0.1.3` 8 卡层级张量并行（岛内 NVLink Push AR + 跨岛压缩 `IslandAR` + `NCCL_P2P_LEVEL=NVL` 防严格 IOMMU 故障） | **GLM-5.3 推荐首选** |
| `GLM5_ACTIVE_HOT_KV_TOKENS` / `COLD_RAM_MIB` / `MAX_HOT_SEQS` | GLM-5.3 2M 分层 `ColdLatentTier` 共享锁页冷层（32K 热窗 × 8 槽 + 16 GiB/rank 主机冷池，解锁 `kv_tokens=2097152`） | `32768` / `16384` / `8` |
| `GLM5_ADAPTIVE_SPEC_K_MID / LARGE` | GLM-5.3 HTP8 批大小自适应 DFlash2 草稿长度（`B=1..2 -> 7`，`B=3..4 -> 5`，`B=5..8 -> 3`） | `5` / `3`（配合 `MISTRALRS_ADAPTIVE_SPEC_K=0`） |
| `TOPOLOGY=tp4 \| tp8 \| htp8`（Qwen3.8） | `start.sh` 自动选档：`tp4`（MTP4）、`tp8`（扁平 8 卡）、`htp8`（8 卡双岛默认，开启 `MTP5 + EMA` + `hybrid_ep2`） | 4 卡 `tp4` / 8 卡 `htp8` |
| `MISTRALRS_V100_MTP5_EMA=1` + `--mtp-n-predict 5` | Qwen3.8 8 卡 HTP8 启用 5 步 GPU `MtpChainGraph`、EMA 迟滞控制与 `WARPS=6` QSA | Qwen3.8 `htp8` 默认开启 |
| `DSV41_HIERARCHICAL_TP8=1` + `DSV41_ENGRAM_SHARED_CACHE_GIB=64` | DeepSeek-V4.1 MXFP4 8 卡 HTP8 + 64 GiB 跨进程 `/dev/shm` 共享 Engram 缓存 + `DSV41_ENGRAM_PAIR_SPLIT=1` 双岛去重 | DSv4.1f Wave 3C 推荐开启 |
| `MISTRALRS_V100_DSV41_BATCHED_DECODE=1` + `INTERLEAVED_PREFILL=1` | DeepSeek-V4.1 `B=2..8` 批解码注意力（Q/K/V/O/Compressor/Indexer）与交错预填 | DSv4.1f Wave 3C 推荐开启 |
| `kv=i8g64` / `--pa-cache-type i8g64` | 分组 INT8 KV 缓存（每 64 个元素共享 1 个 f16 缩放），显存节省约 **1.84×** | 全模型默认开启 |
| `MISTRALRS_POOL_WASH_*` & `MISTRALRS_VRAM_ADMISSION_MARGIN_MIB` | 4 层显存崩溃守护：true-free VRAM 准入校验 + 锁步池清洗 + 超订休眠保护 | `FRAG=1280, AVAIL=2048, HARD=1024, MARGIN=768` |
| `MISTRALRS_ENGINE_STALL_REPORT_S / STOP_S` | 步进卡死超时后 `/health` 返回 `503`，超时达阈值整组退出码 `70` | `120` / `600` |

完整启动脚本与历史参数说明见 [部署脚本手册](scripts/v100/README.md)。

</details>

---

## ✨ v0.1.5 Host-KV 16×512K 全栈与 SM70 核心技术特性

从 `v0.0.8` 演进至 `v0.1.4 -> v0.1.5`，我们在 Wave 4+5 SM70 全栈重铸基础上，于 **`v0.1.5`** 彻底打通 **双旗舰超长上下文 Host-KV `16×512K` 全栈架构**：GLM-5.3 改用 `2,112 B` 池级异步冷层 DMA + `192 MiB` LRU + 跨层预取 + `/dev/shm` 去重，将 `4×500K` 冷层解码提速 **`7.66×`**；Qwen3.8 在 4 卡 V100 上首次通过 `ColdQsaTier` + `INT8 136 B` `block_keys`（省 `46.9%` HBM）+ 自适应 GPU Pool LRU 原生解锁 **`8M`（`16×512K`）+ `MTP4`** 并修复 256K 截断；同时根治 GitHub Issue #1 报告的 PP2 跨段 `vote_min` 死锁与 `.env`/CRLF 运维坑：

### v0.0.8 -> v0.1.5 核心工程演进

| 里程碑与模块 | 核心工程落地内容 | 实测收益 `[M]` |
| --- | --- | --- |
| **`v0.1.5` Host-KV `16×512K` 全栈（GLM-5.3 + Qwen3.8）与 Issue #1 根治** | **GLM-5.3 池级冷存与 `B=16`**：淘汰 540 KiB 整块同步 DMA 与串行 `B=1` 冷层回退，落地 `2,112 B`（4-token 池）异步 `copy_stream` gather + `192 MiB` 池 LRU + 跨 3 层 KDA+MoE 层前预取 + `/dev/shm` 同岛去重（`GLM5_COLD_SHM_DEDUP=1`）+ 4 路岛内分片 `kpool` + `B=16 (8+8)` 投机；**Qwen3.8 4 卡 `8M` Host-KV**：全新 `ColdQsaTier`（`MISTRALRS_V100_QSA_HOST_KV=1`、`2-head` `/dev/shm` 去重、TP4 NVLink 组播、`MISTRALRS_V100_QSA_HOST_CACHE_MIB=auto` 自适应 LRU + `128` 行单趟 + 16 路去重预取 + 持久 scratch、可选 `CPU_ATTN=1`）、**`INT8` 136B `block_keys`**（`MISTRALRS_V100_QSA_INDEX_I8=1`）+ 共享前缀去重 + 512K `qsa_grouped`/`qsa_indexer`/`qsa_topk_long` 零截断 + `B=16` MTP/MoE/GDN 放顶；**Issue #1 根治**：消除 PP2 `build_prefetched_multi_mb0`/`supports_tree_spec_slot` 跨段未投票 `has_evicted_cold_blocks()` 死锁、补齐 `Glm5NextStageModel::available_pass_bytes()`、暴露 `MISTRALRS_VOTE_MIN_TIMEOUT_S`，修复 `glm5-serve.sh` `.env` 覆盖顺序与 `.gitattributes` 全脚本 LF | **GLM-5.3 `4×500K`（`2.10M`）**：PP2 冷层解码 **`13.6 -> 104.2 tok/s`**（**`7.66×`**）、总墙钟 `662.3 -> 532.9 s`（`-19.5%`）、`/dev/shm` 峰值仅 **`2,944 MiB`**；HTP8 冷层 **`13.1 -> 48.4 tok/s`**（**`3.7×`**）；`4/4` 捞针、`PARITY=f83659b79a46`、`B=16` 全过；**Qwen3.8 4 卡 TP4 `8M` + `MTP4`**：`INDEX_I8=1` 仅占 **`3,537 MB/卡`**（省 **`46.9%`**）、**482K 75% 深度（~362K）大海捞针 `1/1` 精确命中 @ `63.0 tok/s`**、`1K` `B=8->16` **`226.4 -> 272.9` (`+20.5%`)**、`16K` **`204.5 -> 251.5` (`+23.0%`)**、`64K` **`188.8 -> 209.4 tok/s`**（`+10.9%`，消除振荡提速 **`2.62×`**）；**PP2 共享前缀跨冷层回归 `4/4 HIT`、`0 vote_min / 0 exit 70 / 0 DMAR`** |
| **`v0.1.4` GLM-5.3 Wave 4 + Wave 5 全栈重铸与 2.1M 并发验证** | **SM70 共享算子**：NVFP4 加载期原位双射重排（`GLM5_NVFP4_FAST_PACK=1`，`-40%` INT32 解码指令、零额外显存）、`[router; shared_gate; shared_up]` 单 GEMM 融合 + 直写 `shared_down`、`kda_chunk_prepare_ptx_kernel` 全 PTX `mma.m8n8k4`（`<=48 KiB` SMEM, 2 CTAs/SM）、批量/ragged `kda_state=leapquant` (`B=1..64`)；**长文解码断崖根治**：修复 `ColdLatentTier` 弹性热池上限（单流 ~277K 零冷块驱逐 + `VerifyGraph` 激活）、切换剩余 `has_cold_tier()` 门控、tiered `compact_tree_kernel`、MLA 块基址外提、`SingleVerifyKsAdapter` 与 `GLM5_INDEX_DECODE_ISLAND_TP4=1`；**通信与 PP2 流水**：`INT4G16` 跨岛预填压缩（`-16.7%` PCIe 流量，100% bit-exact）、纯前向 DAG `add_stream + ev_add_done` 尾段重叠、共享代理线程 1/8-CTA mHC ZC Proxy、`PP2 BOUNDARY=23` + `GLM5_PP_ADAPTIVE_CHUNK=1` + 连续预填流水 | **双岛无跨岛 NVLink 8×V100 真实代码库语料**：HTP8 `48K` 预填 **`6,135 tok/s`**（**`3.33×`** vs `v0.1.3`）、`128K` **`5,886–5,907 tok/s`**、短文 **`200–210 tok/s`**、`48K/128K` 解码 **`147–173 / 142–161 tok/s`**（**`4.6×`**）、`B=8` **`292.7 tok/s`**；PP2 `128K` 预填 **`6,673 tok/s`**、`MIXED_B4` **`5,016 tok/s`**（`+26.6%`）；**`4×125K`（`544K`）与 `4×500K`（`2.10M`）三套配置 `24/24` 通过、`24/24` 捞针全中、`0 DMAR / 0 Xid`** |
| **`v0.1.3` 三旗舰统一 HTP8、2M KV 池与 DSv4.1f Wave 3C** | **GLM-5.3 HTP8**：INT5/INT6 压缩跨岛 `IslandAR`、无原子 `W2`、`dense_w8=all`、DFlash2 跨岛 `/dev/shm` 同步 + **共享 `ColdLatentTier` 2M KV 池**；**DSv4.1f Wave 3A–3C**：HF `MXFP4` + `FP8 Engram`、**64 GiB 跨进程 `/dev/shm` 共享 Engram 缓存**、`PairHandoff` 预填去重、`ScaleMmap mlock`、4-band 无原子 `W2`、`F16 P2P Attn AR`、`B=2..8` 批解码注意力与前缀感知 CED；**Qwen3.8**：`MTP5 + EMA`、`WARPS=6` QSA 与 `TP4/TP8/HTP8` 一键选档；**基础层**：4 层显存崩溃守护、通用 8 卡拓扑发现与真实 `cached_tokens`/纳秒步进指标 | **GLM HTP8**：冷预填 **`7,064 tok/s`**、`B=1` **`189–282`**、`B=8` **`411–421 tok/s`**、**`2,097,152` KV（8×256K）**；**DSv4.1f 真实代码语料**：`16K–32K` 冷预填 **`4,517–5,125 tok/s`**（最高 `5.54×`）、`B=8` 解码 **`154–162 tok/s`**（`+59.5%`）、**`256K×8` `8/8 PASS`**（峰值 `29.7 GiB`）；全线 **`0 DMAR / 0 Xid`** |
| **`v0.1.2` 全链路稳定性与抗挂死加固** | 加固引擎调度/抢占与客户端断连清理、GLM-5.3/PP2 runner IPC 报错传递、PagedAttention L1+L2 LRU 与 QSA/GDN 生命周期校验、`glm5_embed::supports_head_norm` 越界保护、`MISTRALRS_V100=0` LeapQuant 状态解包门控、`/v1/messages/count_tokens`、`top_logprobs` 边界校验与后台 `/v1/responses` 取消 | CPU `2,492 + 166` 全过；V100 CUDA **`53/53`** (`V100=1`) + **`5/5`** (`V100=0`) + **`18/18`** 3× TP4 复测全过；8 卡 6 波混沌压测 **`14.541 s` `ok: true`**（`0` panic / `exit 70` / `CUDA_ERROR` / 新增 `Xid`） |
| **`v0.1.1` 分组检查点热修** | 统一 `HostCheckpoint` 为分组块布局并补齐 `parse_layout` 校验，消除 `gpu_cache=2048` 并发长序列溢出降级后命中直接恢复路径导致的 `invalid host KDA recurrent dims -> exit 70` | `host_checkpoint_grouped_layout_*` 与 `v100_cuda_interleaved_layers_*` 双模式验证通过 |
| **GLM-5.3 Waves 1A–2A & `BOUNDARY=25` 调优 (`v0.1.0`)** | **1A**：`MultiVerifyGraph` 补全 `B=1..8` 含奇数（`3,5,7`）LRU 消除图颠簸；**1B**：`SPARSE_TOPK=128` 零溢出选词 + `pack_sampled_drafter_out_kernel` 合并混采 D2H；**1C**：单趟中段 KDA/MLA 检查点（`midchunk=5,120`）、Mempool 保护与 `ColdLatentTier` `latent_store(1,1)` 修复；**2A**：跨请求 `WarmNextPrompt` 流水超前；主力档调整为 `BOUNDARY=25, gpu_cache=2048, kda_state=f32` | 8 路 `T=0.6` 并发预填 **`5,881.7–5,897.7 tok/s`**（HTTP 峰 **`7,000–7,223`**）；`B=8` 公共 **`451.1–473.2`**（HTTP 峰 **`556–600`**）、E2E **`379.9–393.9`**（**`+45.7%~+51.0%`**）；**P99 ITL `109.0 -> 62.6–63.1 ms` (`-42%`)** |
| **Qwen3.8 Waves 5–10 与统一 L1+L2 LRU (`v0.1.0`)** | 打穿 `MAX_TOKENS=8` / `GEMV_MAX_ROUTES=200` / 4 步 CPU 同步 / `35.75 MiB` 全词表 AllGather 四重悬崖：`hc_mix.cu` `M<=64` 融合 `AR+HC+Norm`、`v100_dense_tc.cuh` K128 + `B=2..6` 修复、8 行分组 MoE、5-Query QSA 共享 KV、`GDN_FAST_RING`、4 步 GPU `MtpChainGraph`、零重捕 `32,768` 图桶 + `6 ms` 聚批、跨 KV/QSA/GDN `L2PrefixCache` | `EnvC` `B=1` **`212.3`**（`+43%`）/ **`226.3`**（`+30%`）、`B=4` **`592.6 tok/s`**（`+76%`）；L2 恢复 **`627` 块 (`20,064 tok`)**；16K `T=0.6` 对标 `1Cat 1.5.4`：**`B=1` `247.8` (峰 `274.6`)、`B=8` 公共 `859.5` / E2E `672.6 tok/s`**，零运行时图重捕 |
| **`LeapQuant-R4I8` & 静态 `MultiVerifyGraph` (`v0.0.9`)** | Rank-4 FP16 + 逐通道 INT8 压缩 34 层 KDA 与 36 层 GDN（`2.56×`）；GLM `MultiVerifyGraph` + `MultiDrafterGraphs` + Two-Gear `<think>`（`16->32` 行）；Qwen 首开 `CudaMtpSparseAccumulator`；`--served-model-name`、`cached_tokens` 与 `ToolChoice::Required` | 消除 ~1,400 次主机核启动；GLM `B=8` Greedy 峰 **`552–619.6 tok/s`**；`ColdLatentTier` 与混沌风暴全稳态守护 |
| **`PinnedSlabArena` 零 OOM & `ColdLatentTier` (`v0.0.8`)** | 进程级 `2 MiB / 4 KiB` 锁页 DMA（`MADV_NOHUGEPAGE` + `CUevent`）；`gpu_cache=0,ram_cache=auto` 释放 ~5.2 GiB/卡；`pld=auto` + `tool_json_draft`；Strict-IOMMU 安全 `TOPOLOGY=tp8` | ~70K 命中 **`0.242 s` (`302,569.6 tok/s`)**；4 路 `334,448 tok` 0 OOM；`pld=auto` 代码编辑 **`204.32 tok/s`** (`2.43×`) |

### 核心 SM70 技术特性概览

围绕 Tesla V100（SM70）的物理硬件约束与多并发投机推理数据流瓶颈，本项目在架构、算子与调度层实现了以下核心能力：

| 技术方向 | 解决的核心瓶颈 | 核心机制与关键实现 |
| --- | --- | --- |
| **1. 双岛层级 HTP8 与异步 PP2 流水** | 双岛 PCIe 仅 12 GB/s、严格 IOMMU 跨桥 `DMAR`、切分失衡 | 岛内 NVLink Push AR + 跨岛压缩 `IslandAR`（8-lane sub-warp + sys fence）；PP2 `split = 23 / 25` + `CopyLane/RecvLane` |
| **2. 行无关验证、TP4 W8 DFlash2 与 MTP5** | cuBLAS 随 `M` 漂移致投机分叉；草稿显存占用高；4 步同步开销 | `glm5_dense.cu` 固定蝶形树 `0 ulp`、DFlash2 跨岛 `/dev/shm` 同步、`pld=auto`、`MtpChainGraph` + `MTP5_EMA` |
| **3. 寄存器内 `mma.m8n8k4` 算子栈** | SM70 超 128 reg/thread 腰斩驻留；原子写 W2 争用 | NVFP4/MXFP4 位移反量化、4-band 无原子 `W2`、64-row 寄存器复用、QSA 5/8-Query 并集 |
| **4. `I8G64` KV、2M 分层冷池与共享 Engram** | 长对话并发吃光 32 GiB；Engram 双岛重复磁盘读 | `__byte_perm(0x80)` 解包、共享 `ColdLatentTier` 2M KV（`8×256K`）、64 GiB `/dev/shm` 共享 Engram + `PairHandoff` |
| **5. 4 MiB Push AR、分片直读与批解码** | 16 MiB 块 4 段同步；256 s 全量加载；`B=4/8` 解码退化 | 4 MiB 1-Shot Push AR、`pread` 字节直读 (`51–83 s`)、DSv4.1 `B=2..8` 批解码注意力 + 交错预填 |
| **6. `PinnedSlab`、统一 L1+L2 LRU 与显存守护** | 高并发长序列碎片 OOM、Qwen L1 逐出重算 | `2 MiB/4 KiB` 锁页 Slab、统一 KV/QSA/GDN `L2PrefixCache`、4 层显存崩溃守护与锁步池清洗 |

<details>
<summary><b>展开：v0.1.3 / v0.1.2 / v0.1.1 / v0.1.0 验证门禁与历史发布摘要</b></summary>

#### v0.1.3（2026-12-01）

- **三旗舰统一 HTP8 & 实机验证**：
  - **GLM-5.3-Flash HTP8 + 2M ColdTier + DFlash2**：8×V100 就绪 `83–103 s`，8 卡均匀空余 `~5.4 GiB/卡`，`2,097,152` 分层 KV 位置（支持 `8×256K`），冷预填 `8K 7,064 / 16K 6,914 tok/s`，DFlash2 `B=1 189–282 / B=8 411–421 tok/s`，`0 DMAR / 0 Xid`。
  - **DeepSeek-V4.1-Flash MXFP4 HTP8 Wave 3C**：8×V100 真实代码语料（`52.48 MiB`, `3,114` 源码文件, `cached=0`）完成 `1 / 4 / 8` 并发 × `16K–256K` 全矩阵验收：`16K` 冷预填 `4,517–4,764 tok/s`、`32K` `5,044–5,125 tok/s`、`256K×8` 并发解码 `8/8 PASS`（峰值显存 `29,705 MiB`，`/dev/shm` 0 泄露，`0 DMAR / 0 Xid`）。
  - **代码质量与单测**：`cargo fmt --all -- --check`、`cargo check --workspace --tests` 通过；`deepseek41` lib `440 passed`、`dsml` `14 passed`、`deepseek41_vision` `4 passed`。

#### v0.1.2 构建与验证门禁

- **全量门禁实测**：`cargo fmt --all -- --check` / `cargo check --workspace --tests` 通过；CPU `prefix_cache` `17/17` 通过（全量 `mistralrs-core` `2492` + `mistralrs-server-core` `166` + `7` doc-tests）；V100-SXM2-32GB 真卡 CUDA 单测 **`53/53`** (`MISTRALRS_V100=1`, `158.92 s`) + **`5/5`** (`MISTRALRS_V100=0`, `3.31 s`) + 3× TP4 复测 **`18/18`**。
- **8 卡 `GLM-5.3-Flash` 实机混沌压测**：6 波端到端混沌压测总耗时 **`14.541 s`**（`ok: true`，含 `api_contracts`、`concurrent_agentic`、`midstream_abort`、`slow_reader_backpressure`、`cache_eviction_pressure` ×16、`final_sanity` `greedy_deterministic: true`），`0` panic / `exit 70` / `CUDA_ERROR` / 新增 `NVRM: Xid`。

#### v0.1.1（2026-11-22）

- 修复并发长序列溢出降级后 `HostCheckpoint` 分组布局与直接恢复交错布局不一致引发的 `invalid host KDA recurrent dims` -> 整组 `exit 70` 问题。

#### v0.1.0 构建与验证门禁

- **自动化门禁实测**：`cargo check --tests` / `cargo fmt` 全绿；CPU 单元测试（`spec_multi` 11/11、`mid_boundary_checkpoint` 1/1、`lookahead_tests` 19/19、`l2_prefix_cache` 5/5）与 SM70 CUDA 单测（`shard_topk128`、`mid_chunk_checkpoint`、`cross_prompt_warm_next_*`）全过；容器 `glibc 2.35`（Ubuntu 22.04）与 Ubuntu 24.04 运行验证全过。
- **四环境实机边界与混沌验收**：**`21/21 PASS`**（`EnvA_PP2xTP4` `9/9`、`EnvA_Submodes` `4/4`、`EnvB_TP8` `2/2`、`EnvC_Qwen38_TP4_MTP4_L1L2` `6/6`），全套 **`0` panic / `0` OOM / `0` illegal-address / `0` `DMAR` 故障**。

#### v0.0.9（2026-11-18）

- 引入 `LeapQuant-R4I8` 循环状态压缩（2.56×）、`MultiVerifyGraph` + `MultiDrafterGraphs` + `prefetched_multi` + Two-Gear `<think>`（`B=8` Greedy 峰 **`552–619.6 tok/s`**、Stoch `412–454 tok/s`）、`Qwen3.8` `CudaMtpSparseAccumulator`、`--served-model-name`、`cached_tokens` 与 `ToolChoice::Required`。

#### v0.0.8（2026-11-14）

- 引入 `PinnedSlabArena` Host-First 彻底根治长文高并发显存溢出（~70K 命中 `0.242 s`，4 路 `334K` 0 OOM）、`pld=auto` + DFlash2 混合推测（`204.32 tok/s`）、`tool_json_draft`、`ColdLatentTier` 512K–1M 与 Strict-IOMMU 安全 `TOPOLOGY=tp8`。

#### v0.0.7 & v0.0.6（2026-11-12）

- `v0.0.7`：TP4 W8 DFlash2 `DrafterMegaGraph`（178.1 tok/s）、`SwappedSlot` / `SwappedPagedStore` 16 GiB 换出、4 MiB Push AR 与流式工具调用；`v0.0.6`：首次接入 GLM-5.3 8 卡 PP2×TP4 服务、73 s 直读与 `prompt_ids=replicated` 0.58 s 恢复。

#### v0.0.4（2026-10-18）

- 完成 Qwen3.8-Flash-Next P1/P2/P3 长上下文预填、4K/32K/128K/256K 共 **16/16 大海捞针精确检索全过**。

</details>

---

## 📊 实测性能

> 阅读口径约定：每张图/表均标注模型、硬件、版本、配置与测量链路（**"HTTP 服务"**为经过 `mistralrs serve` 与调度器的端到端请求，**"测试驱动"**为内核直接驱动的矩阵压测）。所有对比均为同机实测**优化前后自身对照**，详尽出处见 [DATA-SOURCES.md](res/volta/DATA-SOURCES.md)。

### 1. GLM-5.3-Flash NVFP4（8 × V100：`HTP8` 与 `PP2×TP4`）

硬件：8 × V100-SXM2-32GB（双 4 卡 NVLink 岛，岛间 PCIe）· 架构：45 层（34 KDA + 11 DSA MLA，前 3 层稠密，288 专家 top-8）· 默认 KV：`I8G64`。

#### 🔹 `v0.1.5` 双旗舰 Host-KV `16×512K` 与 Issue #1 回归实测（8×V100 GLM-5.3 + 4×V100 Qwen3.8）

<p align="center"><img src="res/volta/v015-host-kv.svg" alt="v0.1.5 Host-KV 16x512K 双旗舰实测：GLM-5.3 4x500K 冷层解码 PP2 104.2 tok/s (7.66x)、HTP8 48.4 tok/s (3.7x)；Qwen3.8 4 卡 TP4 8M 池 INT8 索引 3,537 MB/卡 (-46.9%)、482K 捞针 63.0 tok/s、16x16K 251.5 (+23%)、16x64K 209.4 tok/s (2.62x)" width="100%"></p>

| `v0.1.5` 实测场景（真实源码语料，`DMAR=0 / Xid=0`） | 优化前基线 | **`v0.1.5` 实测** | 提升 / 校验 |
| --- | ---: | ---: | --- |
| **GLM-5.3 PP2 (`B23+leapquant+2M`) `4×500K` 冷层解码 / 墙钟** | `13.6 tok/s` / `662.3 s` | **`104.2 tok/s`** / **`532.9 s`** | **`7.66×` 解码** / `-19.5%` 墙钟 · SHM 峰值 `2,944 MiB` · `4/4 HIT` |
| **GLM-5.3 HTP8 (`+2M ColdTier`) `4×500K` 冷层解码** | `13.1 tok/s` | **`48.4` / `43.4 tok/s`** | **`3.3–3.7×` 解码** · SHM 峰值 `5,632 MiB` · `4/4 HIT` · `B=16 OK` |
| **GLM-5.3 PP2 Issue #1 回归（`4×50.7K` 共享前缀跨冷窗）** | *(v0.1.4 `vote_min` 30s)* | **`4/4 OK` · `58.04 s` (`54.7 tok/s`)** | **`4/4 HIT`** · `PARITY=f83659b79a46` · **`0 vote_min / 0 exit 70`** |
| **Qwen3.8 4 卡 TP4 `8M` (`16×512K`) + `MTP4` HBM 预算** | `6,657 MB` *(FP16 超限)* | **`3,537 MB/卡`** (`INDEX_I8=1`) | **`-46.9%` HBM**（`-3.12 GB/卡`），原生解锁 4 卡 `8M` 池 |
| **Qwen3.8 4 卡 `482K` 75% 深度（~362K）大海捞针** | *(旧版 256K 截断)* | **`1/1` 精确命中 · `63.0 tok/s`** | Host-KV 512K 零截断 · `max_shm 6,820 MiB` (`14.1 GiB/1M`) |
| **Qwen3.8 4 卡 Host-KV `B=8 -> B=16` (`1K` / `16K` / `64K`)** | `64K B=16` `79.9` *(振荡)* | **`272.9` (`+20.5%`) / `251.5` (`+23.0%`) / `209.4` (`+10.9%`)** | `auto 2368 MiB` LRU + 128 行单趟：`16×64K` 暴涨 **`2.62×`**、`16/16 HIT` |

#### 🔹 `v0.1.4` Wave 4 + Wave 5 双模式真实代码库语料与 `4×500K`（2.1M）极限并发实测

硬件：双岛 8 × V100-SXM2-32GB（2×4 NVLink2 岛，**两岛之间无跨岛 NVLink**、单条共享 PCIe Gen3 x16、开启严格 VT-d IOMMU；带跨岛 NVLink 的 DGX-1 / Cube-Mesh 节点会自动启用纯 NVLink 跨岛融合路径，高并发解码吞吐更高）。全套实测均以多样真实代码库语料（`cached=0`、贪婪 `T=0.0`）验证 **`DMAR_DELTA=0`、`XID_DELTA=0`、bit-exact `PARITY=f83659b79a46`**：

| `v0.1.4` 实测场景（真实源码语料，`cached=0`） | `v0.1.3` HTP8 基线 | **`v0.1.4` HTP8 (`+INT4G16`)** | **`v0.1.4` PP2 (`B23 + leapquant`)** | 说明 |
| --- | ---: | ---: | ---: | --- |
| **`16K` 暖态预填** | `6,085.7 tok/s` | **`6,456.4 tok/s`** (`+6.1%`) | `5,747.4 tok/s` (`+3.3%` vs B25) | `INT4G16` + `ADAPTIVE_CHUNK=1` |
| **`48K` 预填 / 解码 (128ct)** | `1,844.3` / — | **`6,134.5`** (**`3.33×`**) / **`147.0–153.6`** *(后半 **`172.8`**)* | **`6,438.7 tok/s`** / `90.5–122.8` | 弹性热池修复彻底消除 33.8K 断崖 |
| **`128K`（136.6K）预填 / 解码** | *(10s stall)* | **`5,886.1–5,906.8`** / **`142.1–148.3`** *(后半 **`161.4`**, **`4.62×`**)* | **`6,673.2 tok/s`** (`20.45s` 新高) | 岛内 TP4 索引 + 弹性 HBM 全热 |
| **`MIXED_B4`（1 短 + 3×15K 长）** | `3,722.0 tok/s` | **`5,117–5,121 tok/s`** (`+37.6%`) | **`5,015.8 tok/s`** (`+26.6%`) | PP2 连续预填突发流水 + 混跑投机 |
| **`B=1` 短文解码 / `B=8` 并发解码** | `81.9–127.4` / — | **`200.3–202.5`** *(后半 **`210.3`**)* / **`285.9–292.7`** | `108.9–163.7` / **`251.9`** *(warm `+13.8%`)* | `ZC_PROXY=1` 达 `292.7 decwin` |
| **`4×125K` 并发（`544,272 tok`, 0 错峰）** | — | **`4/4 OK` · `4/4 捞针` · `110.9s` (`166.5` 尾解码)** | **`4/4 OK` · `4/4 捞针` · `122.0s` (`147.0` 尾解码)** | 最低空闲显存 `3,140–3,208 MiB` |
| **`4×500K` 极限并发（`2,100,470 tok`, `MAX_MODEL_LEN=550000`）** | — | **`4/4 OK` · `4/4 捞针` · `1,045.3s` (`min_free 2,332 MiB`)** | **+2M ColdTier：`4/4 OK` · `4/4 捞针` · `662.3s` (`min_free 2,438 MiB`, `0 WARN`)** | 纯 HBM PP2 亦 `4/4 OK` (`528.2s`, 准入限流+休眠零崩溃) |

<p align="center"><img src="res/volta/glm-v014-wave5.svg" alt="GLM-5.3-Flash NVFP4 v0.1.4 Wave 4+5 性能跃升与 4x500K (2.1M) 极限并发：48K 预填 3.33x、128K 解码 4.62x 至 148-161 tok/s、短文 202-210 tok/s，4x500K 2.1M 三套配置 24/24 全过零崩溃" width="100%"></p>

#### 🔹 `v0.1.3` 8 卡 Hierarchical TP8（HTP8）+ 2M 分层 `ColdLatentTier` 实测

在 `v0.1.3` 首推档（`TOPOLOGY=tp8, GLM5_HIERARCHICAL_TP8=1, MISTRALRS_V100_ISLAND_AR_COMPRESS=1, GLM5_DENSE_W8=all, kv_tokens=2097152, GLM5_ACTIVE_HOT_KV_TOKENS=32768, GLM5_ACTIVE_COLD_RAM_MIB=16384`）下实机验证（`DMAR_DELTA=0, XID_DELTA=0`）：

| `v0.1.3` HTP8 实测项（8 × V100） | 实测指标 `[M]` | 说明 |
| --- | --- | --- |
| **冷预填吞吐（单阶 HTP8）** | 8K **`7,064 tok/s`** · 16K **`6,914 tok/s`** · 32K **`6,410 tok/s`** · 46K **`6,349 tok/s`** | INT5/INT6 跨岛压缩 AR + 无原子 W2 + 2Q×16H MLA |
| **DFlash2 投机解码（`T=0.0` & `T=0.6`）** | `B=1` **`189–231 tok/s`**（代码冒烟 **`282.2 tok/s`**）· `B=4` **`268–303 tok/s`** · `B=8` **`411–421 tok/s`** | 跨岛 `/dev/shm` 草稿同步 + 批自适应 `spec_k` (`7/5/3`) |
| **2M 分层 KV 池与显存均衡** | **`2,097,152` positions**（`8×256K` 满额并发）· 8 卡均匀占用 **`27.1 GiB / 卡`**（空余 ~5.4 GiB） | `SharedDevicemapColdArena` 共享锁页冷层，就绪 `83–103 s` |

#### 🔹 `v0.1.0` Waves 1A–2A 8 路并发与四环境混沌实测 (`PP2×TP4 BOUNDARY=25`)

在 `v0.1.0` 生产推荐档（`BOUNDARY=25, gpu_cache=2048, kda_state=f32, GLM5_SPEC_TREE=off, pld=auto + DFlash2`）下的同机端到端 HTTP 实测与边界混沌验收：

| `v0.1.0` 实测场景（8 × V100 HTTP 端到端） | 关键测量指标 `[M]` | 相比基线提升 / 边界状态 |
| --- | --- | --- |
| **8 路并发 (`T=0.6, top_p=0.95`)** | 8 路预填 **`5,881.7–5,897.7 tok/s`**（线上 HTTP 峰 **`7,000–7,223 tok/s`**）· `B=1` **`125–135.6 tok/s`** | 跨请求 `WarmNextPrompt` + 单趟中段检查点 |
| **`B=8` 并发 Decode 公共窗口 & 峰值 (`T=0.6`)** | `B=8` 公共窗口 **`451.1–473.2 tok/s`** · 引擎峰值 **`518.8–524.6`** · 线上 HTTP 峰 **`556–600 tok/s`** | `v0.0.9` Greedy 峰 **`552–619.6 tok/s`** |
| **`B=8` 全程 E2E 与 P99 词间尾延迟 (`T=0.6`)** | `B=8` E2E **`379.9–393.9 tok/s`**（基线 `260.8 tok/s`）· **P99 ITL `62.6–63.1 ms`**（基线 `109.0 ms`） | **E2E `+45.7% ~ +51.0%`** · **P99 ITL `-42%`** |
| **`EnvA` (`9/9`)：奇偶斜坡、混采、30x 风暴与 244K** | 就绪 `56.2 s` (`min_free=6,962 MiB`)；风暴后 `B=8` Greedy **`517.4`** / `T=0.6` **`494.5 tok/s`**；`128K` `20.6 s` / `244K` `40.9 s` (`min_free=3,080 MiB`) | `gpu_cache=2048` 溢流 `237,920 -> L2 14,336 tok`；`dmar_delta=0` |
| **`EnvA_Submodes` (`4/4`) & `EnvB_TP8` (`2/2`)** | `ColdLatentTier(16K)` `20,392`-tok **`HTTP 200`** · `MAX_THINK=48` 通过 · `TP8 NVL` `64.2 s` 就绪 + 超限 `HTTP 400` | `21/21` 全环境 **0 OOM / 0 panic / 0 DMAR** |

#### 🔹 `v0.0.8` 双拓扑 HTTP 端到端实测对照（`PP2×TP4` vs `TP8`, Host-First `gpu_cache=0`）

同一 8 × V100 主机上开启纯 Host-First（`BOUNDARY=23, gpu_cache=0, ram_cache=auto`）的双拓扑特性对比：

| 实测指标（`v0.0.8` HTTP 端到端） | `PP2×TP4`（`TOPOLOGY=pp2, BOUNDARY=23`） | `TP8`（`TOPOLOGY=tp8, NCCL_P2P_LEVEL=NVL`） | 选型建议与说明 |
| --- | --- | --- | --- |
| **整机启动至 READY**（8 ranks + ViT + DFlash2） | **51 s**（冷盘直读 73 s） | **77 s**（`0.1.0` 实测 64.2 s） | `PP2×TP4` 切分与初始化更快 |
| **每卡空余显存**（`kv_tokens=524288, gpu_cache=0`） | Stage 0 **9.11 GiB** / Stage 1 **5.59 GiB** | 8 卡均匀 **7.12 GiB / 卡** | Host-First 释放 ~5.2 GiB/卡 |
| **`B=1` 开放生成 / 代码编辑 (`pld=auto` + DFlash2)** | 开放 **83.89** / 代码 **192.11 tok/s** | 开放 **83.98** / 代码 **204.32 tok/s (`2.43×`)** | `TP8` 单阶单流代码峰值最高 |
| **`ToolChoice::Auto` Schema 工具调用** | **166.67 tok/s**（`0.373 s`） | **171.72 tok/s**（`0.357 s`） | `tool_json_draft` 确定性合成 JSON |
| **`B=4` 并发投机 / HTTP 冷预填 (`~70K`)** | **213.75 tok/s** / **3,820.1–4,092.2 tok/s** | 200.48 tok/s / 2,327.0 tok/s | 高并发与长预填优先推荐 `PP2×TP4` |
| **~70K 锁页缓存热命中**（部分 / 精确） | **32,095.6**（`2.280 s`）/ **302,569.6 tok/s**（`0.242 s`） | **23,693.4** / **250,499.1 tok/s**（`0.286 s`） | `PinnedSlabArena` 亚秒级恢复 |
| **Issue #5 超长并发压测与硬件安全** | 单流 `256K`（`70.3 s`）/ 4 路 **`334,448 tok`**（`80.6 s`）**0 OOM** | 全套 **0 `DMAR` 硬件拦截故障** | 超限干净返回 `HTTP 400` |

#### 🔹 DFlash2 推测解码：HTTP 服务与四类提示矩阵对照

Stage 1 启用 **TP4 W8 草稿模型 + 单图 Mega-Graph**：纯 DFlash2（`spec_k=7`）单流 HTTP 达 **178.1 tok/s**，叠加 `pld=auto` 后代码编辑达 **192.11–204.32 tok/s**（草稿显存 **~562 MiB/卡**，释放 ~1.63 GiB/卡）。推荐配合 `MISTRALRS_ADAPTIVE_SPEC_K=1` 自适应调档。

<p align="center"><img src="res/volta/glm-dflash2.svg" alt="GLM-5.3-Flash NVFP4 v0.1.0 DFlash2 与 PLD 推测解码实测：HTTP 单流 B=1 135.6、ToolChoice Schema 171.7、纯 DFlash2 178.1、PLD+DFlash2 代码 192.1 到 204.3 tok/s；GSM8K k=7 达 164.1 tok/s (2.04x)、math 162.6 (2.03x)、coding 149.2 (1.80x)、mixed k=3 为 98.0 (1.18x)" width="100%"></p>

<details>
<summary><b>展开：DFlash2 推测解码完整实测表（k=3 / 5 / 7，接受长度与轮次耗时）</b></summary>

测试驱动矩阵测量（与单流贪心输出 72/72 逐字一致）；`tok/s` 为整组墙钟吞吐，每轮 ms 为单轮（起草 + 验证）中位数：

| 提示集 | `k` | 推测吞吐 (tok/s) | 非推测基线 `b1` | 加速比 | 每轮耗时 (ms) | 平均接受长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed`（开放混合） | 3 | 98.0 | 83.3 | **1.18x** | 24.37 | 2.43 |
| `mixed`（开放混合） | 5 | 90.3 | 83.3 | 1.08x | 28.88 | 2.64 |
| `mixed`（开放混合） | 7 | 81.3 | 83.3 | 0.98x | 32.92 | 2.70 |
| `coding`（代码生成） | 3 | 134.9 | 82.9 | 1.63x | 24.46 | 3.38 |
| `coding`（代码生成） | 5 | 148.3 | 82.9 | 1.79x | 29.04 | 4.41 |
| `coding`（代码生成） | 7 | 149.2 | 82.9 | **1.80x** | 33.08 | 5.05 |
| `math`（数学推理） | 3 | 139.3 | 80.3 | 1.74x | 24.74 | 3.70 |
| `math`（数学推理） | 5 | 153.8 | 80.3 | 1.92x | 29.38 | 4.85 |
| `math`（数学推理） | 7 | 162.6 | 80.3 | **2.03x** | 33.42 | 5.85 |
| `gsm`（GSM8K） | 3 | 139.3 | 80.6 | 1.73x | 24.70 | 3.67 |
| `gsm`（GSM8K） | 5 | 157.3 | 80.6 | 1.95x | 29.30 | 4.92 |
| `gsm`（GSM8K） | 7 | 164.1 | 80.6 | **2.04x** | 33.27 | 5.83 |

</details>

#### 🔹 `v0.1.0` 全链路解锁、长文预填与 256K 前缀缓存对照

`v0.1.0` 在 `PP2×TP4`（`BOUNDARY=25`）下将 HTTP 8 路并发解码 E2E 推至 **393.9 tok/s（+51.0%）**、公共窗口 **473.2 tok/s**、HTTP 峰值 **600 tok/s**、P99 ITL **62.6 ms（-42%）**，8 路 HTTP 预填达 **5,898–7,223 tok/s**；在非推测稀疏 MLA 1K–256K 稳态对照中单流仅微降至 `78.3 tok/s`、`2 × 2` 微批达 `279.7 tok/s`；256K 热前缀恢复首字仅 **0.58 s**（较冷算 `39.25 s` 快 **67.7×**），`v0.1.0` `EnvA` `36K` 首字 `5.24 s -> 0.39 s -> 0.09 s`。

<p align="center"><img src="res/volta/glm-decode.svg" alt="GLM-5.3-Flash NVFP4 v0.1.0 解码吞吐演进与 256K 稳态：左 HTTP B=8 E2E 260.8 升至 393.9 (+51%)、公共 473.2、HTTP 峰 600、Greedy 峰 619.6 tok/s，P99 降 42% 至 62.6 ms；右 1K-256K 非推测单流 84.8 到 78.3 tok/s、4 并发 214.9 到 194.7、2x2 微批 279.7 到 260.9" width="100%"></p>

<p align="center">
  <img src="res/volta/glm-prefill.svg" alt="GLM-5.3-Flash NVFP4 v0.1.0 预填吞吐实测：左 HTTP 从 v0.0.8 2,327/4,092 升至 v0.1.0 8路稳态 5,898 与峰值 7,223 tok/s（EnvA 128K 20.6s / 244K 40.9s）；右 PP2xTP4 内核三代矩阵 4x64K 7,978、4x256K 7,340 tok/s" width="100%">
  <br/><br/>
  <img src="res/volta/glm-ttft.svg" alt="GLM-5.3-Flash NVFP4 v0.1.0 前缀缓存首 token 延迟：v0.1.0 EnvA 36K 5.24 -> 0.39 -> 0.09 s；v0.0.8 70K Host-First 0.242 s (302.6K tok/s)；256K 冷算 39.25 s -> local 1.423 s -> replicated 0.58 s (快 67.7x)" width="100%">
</p>

<details>
<summary><b>展开：1K–256K 常规解码矩阵、预填三轮对照、256K 热恢复与启动实测完整明细表</b></summary>

#### 1) 1K–256K 常规解码矩阵（测试驱动，CUDA Graph 贪心，无推测）

| 上下文 | 单流 (tok/s) | 4 并发合计 (tok/s) | 4 并发 2 组微批合计 (tok/s) |
| --- | ---: | ---: | ---: |
| 1K | 84.8 (11.79 ms) | 214.9 (18.61 ms) | **279.7 (14.30 ms)** |
| 8K | 82.2 (12.16 ms) | 208.2 (19.21 ms) | 270.8 (14.77 ms) |
| 32K | 80.3 (12.45 ms) | 204.6 (19.55 ms) | 265.6 (15.06 ms) |
| 128K | 79.3 (12.61 ms) | 200.1 (19.99 ms) | **260.9 (15.33 ms)** |
| 256K | **78.3 (12.77 ms)** | **194.7 (20.54 ms)** | — |

#### 2) 预填吞吐三轮演进（tok/s，括号内为墙钟毫秒，测试驱动，`I8G64` KV）

| 批配置 | `opt=baseline` | 融合算子与分片索引 | 跨岛双槽 `P0+P1+RecvLane` |
| --- | ---: | ---: | ---: |
| 1 × 8K | 4,108 (1,994) | 4,842 (1,692) | **6,113 (1,340)** |
| 1 × 32K | 5,315 (6,165) | 5,977 (5,482) | **7,217 (4,540)** |
| 1 × 128K | 5,250 (24,967) | 6,424 (20,403) | **7,681 (17,064)** |
| 1 × 256K | 4,711 (55,650) | 6,264 (41,851) | **7,439 (35,241)** |
| 4 × 64K | 5,528 (47,418) | 6,514 (40,245) | **7,978 (32,860)** |
| 4 × 128K | 4,820 (108,774) | 6,491 (80,775) | **7,847 (66,815)** |
| 4 × 256K | 3,907 (268,385) | 6,122 (171,284) | **7,340 (142,862)** |

#### 3) HTTP 256K 前缀缓存热命中 & 8 卡直读启动实测

| 提示长度 | 冷请求 | 主机层 `local` | 主机层 `replicated` | 单阶段 KV 恢复（批传前 -> 后） |
| --- | ---: | ---: | ---: | ---: |
| 16K | 2.88 s | 0.112 s | **0.055 s** | 21 ms -> **14 ms** |
| 64K | 9.56 s | 0.360 s | **0.149 s** | 85 ms -> **25–27 ms** |
| 256K | 39.25 s | 1.423 s | **0.580 s** | 202 ms -> **103–111 ms** |

- **8 卡就绪耗时**：`load=reference` 整张读取 **`256 s`**（RSS `62–70.6 GiB`）-> `load=direct` 冷盘直读 **`73 s`**（RSS `1.35–2.17 GiB`，减 97%）-> 暖页含 ViT+DFlash2 **`51 s`** (`PP2`)。

</details>

---

### 2. Qwen3.8-Flash-Next NVFP4（4 × V100 `TP4 + MTP4 + L1/L2 LRU`）

#### 🔹 `v0.1.0` Waves 5–10 与 `L1+L2 LRU` 全链路实测（对照 `v0.0.9` 与 `1Cat 1.5.4-dev`）

在 `4 × V100-SXM2-32GB`（`TP4 + MTP4 + GDN LeapQuant` + 统一 `L1+L2 LRU`）上，`v0.1.0` 彻底打破 `MAX_TOKENS=8`、`GEMV_MAX_ROUTES=200` 与 `MTP4` 同步悬崖：

1. **四卡生产边界验收 (`EnvC_Qwen38_TP4_MTP4_L1L2_v010`, `L2=4096 MiB`, `--prefix-cache-n 16`) `[M]`**：
   - `B=1` 贪心解码：**`212.3 tok/s`**（相对 `v0.0.9` `148.5 tok/s` **`+43%`**）
   - `B=1` 随机采样 (`T=0.7`)：**`226.3 tok/s`**（相对 `v0.0.9` `174.1 tok/s` **`+30%`**）
   - `B=4` 混合贪心+随机并发：**`592.6 tok/s`**（相对 `v0.0.9` `337.2 tok/s` **`+76%`**）
   - `32K` / `96K` TTFT：**`3.90 s` / `11.28 s`**（原 `4.18 s` / `13.65 s`）；`L1+L2 LRU` 实测 `demotions=5, hits=0->1, promoted=0->627 blocks (20,064 tokens), l2_entries=6`；`ToolChoice::Required` 与 `16x` 断连风暴全过。

2. **Wave 8 -> Wave 10A -> Wave 10B 对标 `1Cat-vllm-1.5.4-Dev`（同机对照，`16K`, `T=0.6`, `MTP4`, `L2=16384 MiB`）`[M]`**：

| 实测指标（`T=0.6`, 16K, MTP4） | Wave 8 基线 | Wave 10A (纯 Rust 数据流) | Wave 10B (`+v100_dense_tc.cuh`) | `1Cat-vllm-1.5.4-Dev` |
| --- | ---: | ---: | ---: | ---: |
| **Stage 1 冷预填充聚合吞吐** | `7,870.4 tok/s` (`15.33 s`) | `7,967.4 tok/s` (`15.15 s`) | **`7,982.2 tok/s` (`15.12 s`)** | `4,814.5 tok/s` |
| **Stage 2 `B=1` TTFT / Chunk P50–P99** | `235.1 ms` · `17.4/18.2 ms` | `188.2 ms` · `16.4/17.1 ms` | **`163.0 ms` · `16.3/16.9 ms`** | `923 ms` · `15.3/19.6 ms` |
| **Stage 2 `B=1` Avg / E2E / Peak 2s** | `222.8 / 217.3 / 251.3 tok/s` | **`247.8 / 242.4 / 274.6 tok/s`** | `231.5 / 227.4 / 264.6 tok/s` | `258.4 / 231.5 / 283.5 tok/s` |
| **Stage 3 `B=8` TTFT avg / max** | `1.75 s / 2.43 s` | `0.91 s / 1.13 s` | **`0.90 s / 1.10 s`** | `1.42 s / 2.03 s` |
| **Stage 3 `B=8` 公共窗口解码吞吐** | `797.3 tok/s` (`14.70 s`) | **`859.5 tok/s` (`14.25 s`)** | `848.3 tok/s` (`14.40 s`) | `807.6 tok/s` |
| **Stage 3 `B=8` 全程端到端 (`16,384 tok`)** | `591.2 tok/s` (`27.71 s`) | `654.1 tok/s` (`25.05 s`) | **`672.6 tok/s` (`24.36 s`)** | `654.5 tok/s` (`25.03 s`) |
| **Stage 3 `B=8` 单流 min / avg / max & P99** | `81.0 / 100.5 / 128.2` · `36.8 ms` | `85.0 / 108.5 / 138.2` · **`34.7 ms`** | **`87.9 / 110.9 / 138.3`** · `34.8 ms` | `86.3 / 103.7 / 127.8` · `44.2 ms` |
| **短请求 `B=1 / B=2 / B=4 / B=8` 步长中位** | `16.43 / 22.06 / 25.54 / 29.85 ms` | `15.96 / 20.91 / 23.95 / 28.05 ms` | **`15.49 / 18.83 / 22.22 / 28.32 ms`** | — |

> 运行态 Prometheus 核验：Wave 10A（`capture=16`, `replay=1446`, `sparse_gpu_verify == speculative_drafts == 5814`）与 Wave 10B（`capture=16`, `replay=1482`, `sparse_gpu_verify == speculative_drafts == 5852`）均达成 **0 次运行时图重捕** 与 **100% GPU 分片稀疏验证命中**。

<p align="center"><img src="res/volta/swift-compare.svg" alt="Qwen3.8-Flash-Next NVFP4 v0.1.0 Waves 8-10B 同机对标 1Cat-vllm-1.5.4-Dev：冷预填 7,982.2 vs 4,814.5 (+65.8%)、B=1 TTFT 163 ms vs 923 ms (-82.3%)、B=8 公共 859.5 vs 807.6 (+6.4%)、B=8 全程 E2E 672.6 vs 654.5 tok/s、P99 Chunk 34.7 vs 44.2 ms，零运行时图重捕" width="100%"></p>

#### 🔹 `EnvC` 全链路跃升与 32K–256K 超长上下文基线（`16/16` 大海捞针全过）

<p align="center"><img src="res/volta/perf.svg" alt="Qwen3.8-Flash-Next NVFP4 v0.1.0 EnvC 跃升与 256K 基线：左 EnvC v0.0.9 至 v0.1.0 B=1 Greedy 148.5->212.3 (+43%), Stoch 174.1->226.3 (+30%), B=4 337.2->592.6 (+76%)，L2 恢复 627 块；右 32K-256K 冷预填 8,475 至 9,092 tok/s，非推测解码 110.72 至 103.31 tok/s，16/16 检索全过" width="100%"></p>

<details>
<summary><b>展开：Qwen3.8-Flash-Next 非推测 8K–256K 基线表与 16/16 检索记录</b></summary>

测试模型：`Swift-1.5-Qwen3.8-Flash-Next-NVFP4`（TP4，关闭 MTP，4 路 PLE + QSA 64K 稀疏路由，P3 native 实测基线）：

| 上下文规模 | 冷提示词输入 (tokens) | 端到端首字 TTFT | 有效预填速度 | 自然文本暖前缀双轮均值 Decode |
| --- | ---: | ---: | ---: | ---: |
| **8K** | 8,192 | — | — | **110.72 tok/s**（110.69 / 110.74） |
| **32K** | 32,528 | 3.8381 s | **8,475.0 tok/s** | 109.2 tok/s（预填同轮观测） |
| **64K** | 65,528 | 7.2424 s | **9,047.9 tok/s** | 107.7 tok/s（预填同轮观测） |
| **128K** | 126,978 | 13.9663 s | **9,091.8 tok/s** | **106.90 tok/s**（106.92 / 106.88） |
| **256K** | 261,028 / 260,095 | 29.2787 s | **8,915.3 tok/s** | **103.31 tok/s**（103.11 / 103.51，仅降 **6.7%**） |

- **超长精度**：4K / 32K / 128K / 256K 四个深度共 **16/16 大海捞针精确检索全部通过**。

</details>

---

### 3. DeepSeek-V4.1-Flash MXFP4（`v0.1.3` Wave 3C 8 × V100 HTP8 真实语料全矩阵）

测试模型：`DeepSeek-V4.1-Flash-1017-REAP256-MXFP4`（8 × V100-SXM2-32GB，HTP8 + `64 GiB` 跨进程 `/dev/shm` 共享 Engram `RowCache` + `PairHandoff` 预填双岛去重 + `ScaleMmap mlock` + `B=2..8` 批解码注意力 + 交错预填），使用 3,114 个真实代码库文件构造的多样冷语料（`52.48 MiB`，`cached=0`，全矩阵 `DMAR_DELTA=0`、`XID_DELTA=0`、0 服务端报错、`/dev/shm` 0 泄露）：

| 上下文规模 | 真实冷预填 `C=1 / C=4 / C=8` (`tok/s`) | 纯并发解码 `B=1 / B=4 / B=8` (`tok/s`, `max_tokens=256`) | 峰值显存 / 状态 |
| --- | ---: | ---: | --- |
| **16K** | **`4,517` / `4,764` / `4,722`** | **`59.3` / `116.0` / `154.2`** | `8/8 PASS` |
| **32K** | **`5,044` / `5,125` / `2,718`** | — | `8/8 PASS` |
| **64K** | **`1,814–2,301` / `2,225` / `2,245`** | **`60.1` / `121.6` / `162.2`** | `8/8 PASS` |
| **128K** | **`3,006`** (`C=1`) | **`61.1` / `121.3` / `155.4`** | `8/8 PASS` |
| **256K** | **`2,525`** (`C=1`) | **`61.3` / `101.9` / `119.0`** | **`256K×8` `8/8 PASS`（峰值 `29,705 MiB`）** |

---

### 4. `I8G64` KV 显存节省与主机内存（Host-RAM）缓存配置全解

V100 没有硬件 FP8，常规 `FP16` KV 会在长对话并发时迅速吃光 32 GiB 显存。`mistralrs-volta` 默认启用自研 `I8G64` 分组 INT8 KV（显存压缩比 **1.84×**）、`LeapQuant-R4I8` 循环状态压缩（**2.56×**），并通过 **`PinnedSlabArena` 统一 L1+L2 LRU（KV + QSA + GDN）** 与 **`ColdLatentTier` 冷热分层**彻底突破单机 32 GiB 限制：

| 主力模型 | 常规 FP16 KV（单卡/token） | **`I8G64` INT8 KV（单卡/token）** | 循环状态 / 压缩 | GPU 实测容量 / 空余 | 主机内存协同机制 |
| --- | ---: | ---: | --- | --- | --- |
| **GLM-5.3-Flash NVFP4**（Stage 1 紧卡 / Stage 0 / TP8） | 6,528 B | **3,552 B**（Stage 0 为 `2,960 B`，TP8 为 `6,512 B`） | 34 层 KDA (`f32` 主力冲吞吐 / `LeapQuant-R4I8` **2.56×** 省显存) | 最大 **~171 万**槽；`v0.1.0` `min_free=6,962 MiB` | `PinnedSlabArena` (`gpu_cache=2048` 溢流 / `0` Host-First) + `SwappedSlot` + `ColdLatentTier`（512K–1M） |
| **Qwen3.8-Flash-Next NVFP4**（纯文本） | 13,056 B | **7,104 B** | 36 层 GDN (`GDN_FAST_RING` `B<=16` 无损 6 槽 / `LeapQuant-R4I8` **2.56×**) | **~105 万**（可同时驻留 **4 × 256K**） | **`L1+L2 LRU` (`l2_prefix_cache.rs`: 跨 Paged KV + QSA + GDN 升降级)** + `SwappedPagedStore` |

#### 🔹 如何设置 KV / 状态卸载与 L2 LRU 主机内存池？

1. **GLM-5.3-Flash NVFP4（8 卡 `PP2×TP4` 或 `TP8`）**：
   - **推荐主力档**：使用 **`BOUNDARY=25` + `gpu_cache=2048,ram_cache=auto,kda_state=f32`**——在 GPU 侧保留 `2,048` 块 L1 热点池，溢出部分与冷前缀自动经 `PinnedSlabArena` 无损降级/恢复到主机 RAM；极紧多路 `256K` 负载时切至 **`BOUNDARY=23` + `gpu_cache=0,kda_state=leapquant,kda_ckpt=r4i8`**。当单序列超过 `264K`（或设 `GLM5_ACTIVE_HOT_KV_TOKENS`）时，`ColdLatentTier` 自动把冷潜变量块映射至主机 `DEVICEMAP` 支撑 **512K–1M** 上下文。
2. **Qwen3.8-Flash-Next NVFP4（4 卡 TP4）**：
   - **`MISTRALRS_PAGED_SWAP_MIB=16384`** 控制 Paged KV + 36 层 GDN 抢占换出整机 4 卡总额（等效 4 GiB/卡，设 `0` 关闭）；
   - **`MISTRALRS_PAGED_L2_CACHE_MIB=16384`（或 `4096`）+ `--prefix-cache-n 16`** 开启统一 **L1 GPU + L2 Host-RAM LRU 前缀缓存**（切记 `--prefix-cache-n` 必须 `&gt; 0`，否则 L1+L2 前缀缓存均不激活！）。

#### 🔹 容量换算与主机恢复实测

<details>
<summary><b>展开：GLM-5.3 与 Qwen3.8 Host-RAM 配额容量换算表及 PCIe 恢复带宽实测</b></summary>

1. **GLM-5.3-Flash（Stage 1 最紧卡每 1K token 块 `3.47 MiB`，每 `16K` 附带约 `17.43 MiB` KDA/Ring 断点，均摊约 `4.56 MiB / 1K tokens / rank`）**

| `ram_cache`（每 rank） | 8 卡总内存 | 实用可缓存上下文（含断点） | 相当于完整 **256K** 前缀 |
| --- | ---: | ---: | ---: |
| `1024`（1 GiB / rank） | 8 GiB | **~224K tokens** | ≈ 1 份完整 256K |
| `4096`（4 GiB / rank） | 32 GiB | **~899K tokens** | ≈ 3–4 份完整 256K |
| `16384`（16 GiB / rank） | 128 GiB | **~3.60M tokens** | **≈ 14–18 份**完整 256K |

> 注：并发爆池休眠 `SwappedSlot` 下每 `1K tokens` 仅占 `0.87 MiB / rank` + 固定 KDA 状态（`f32` 或经 `LeapQuant-R4I8` 压缩 2.56×）；`gpu_cache=2048` 溢出实测稳定承接 `237,920 tok`（L2 恢复 `14,336 tok`、`min_free=3,600 MiB`）。

2. **Qwen3.8-Flash-Next（`I8G64` Paged KV 单卡 `7,104 B / tok`；换出 36 层 GDN 状态约 `28 MiB / 卡 / 序列`）**

| `MISTRALRS_PAGED_SWAP_MIB` / `L2_CACHE_MIB` | 等效每卡 | 4 卡总池 | 说明 / 实测效果 |
| --- | ---: | ---: | --- |
| `4096` | 1 GiB / 卡 | 4 GiB | 约 144K 换出；`EnvC` 开启 `--prefix-cache-n 16` 下实测 L2 恢复 **`627` 块 (`20,064 tok`)** |
| `16384`（推荐） | 4 GiB / 卡 | 16 GiB | 可无损换出 2 路完整 256K；Wave 10A/10B 16K 压测全流程零重捕复现 |
| `32768` / `65536` | 8 / 16 GiB / 卡 | 32 / 64 GiB | 支持 4–9 路完整 256K 会话无损休眠或大规模多轮前缀热复用 |

3. **主机内存恢复速度 `[M]`**：四卡共用 PCIe 上行 **~12 GB/s**（每 rank `2.6–3.1 GB/s`，单卡独传 `5 GB/s`），GLM-5.3 `256K` 批量恢复仅 **103–111 ms**、端到端 TTFT **`0.58 s`**（冷算 `39.25 s`），`~70K` Host-First 精确命中 **`0.242 s` (`302,569.6 tok/s`)**。

</details>

---

## 🔧 架构与代码地图

<p align="center"><img src="res/volta/arch.svg" alt="mistralrs-volta v0.1.0 架构图：客户端经 OpenAI/Claude 接口进入 mistralrs serve 6ms 波次聚批、L1/L2 LRU DMA 与全图自推进中枢，下发至 4 卡 TP4+MTP4（Qwen3.8 Waves 5-10）或 8 卡 PP2xTP4/TP8（GLM-5.3 Waves 1A-2A）" width="100%"></p>

以下核心模块均针对 Tesla V100（SM70）重写并在当前 `v0.1.5` 发布分支源码树核对路径：

| 模块职责 | 核心设计 | 源码位置 |
| --- | --- | --- |
| **NVFP4 / MXFP4 / MoE & W8 TC 算子** | `mma.m8n8k4` 寄存器解码、4-band 无原子 `W2`、8 行分组 MoE、`B=16` 800 路由与 K128 Dense TC | [`nvfp4.rs`](mistralrs-quant/src/v100/nvfp4.rs) · [`v100_dense_tc.cuh`](mistralrs-quant/kernels/v100/v100_dense_tc.cuh) |
| **`MtpChainGraph` (MTP4/5) & `DFlash2`** | Qwen `B=16` 80 行图 / `MTP5_EMA`；GLM `pld=auto` + `B=16 (8+8)` 跨岛同步全图 | [`builtin_mtp.rs`](mistralrs-core/src/speculative/builtin_mtp.rs) · [`driver.rs`](mistralrs-core/src/speculative/driver.rs) · [`spec_multi.rs`](mistralrs-core/src/models/glm5_next/spec_multi.rs) |
| **HTP8 压缩 `IslandAR` & 融合 `AR+HC`** | `INT4G16` 跨岛压缩 AR、4 MiB NVLink Push AR、`hc_mix.cu` 融合 `AR+HC+Norm` 与前向 DAG 重叠 | [`island_allreduce.rs`](mistralrs-quant/src/v100/island_allreduce.rs) · [`push_allreduce.rs`](mistralrs-quant/src/v100/push_allreduce.rs) · [`hc_mix.cu`](mistralrs-core/src/cuda/v100/hc_mix.cu) · [`comm_overlap.rs`](mistralrs-core/src/v100/comm_overlap.rs) |
| **池级 `ColdLatentTier` & Qwen `ColdQsaTier`** | GLM `2.1 KiB` 池级异步 LRU + `/dev/shm` 去重 + 分片 `kpool`；Qwen `8M` Host-KV + 2-head SHM + 自适应 LRU | [`cold_tier.rs`](mistralrs-core/src/models/glm5_next/mla/cold_tier.rs) · [`qsa_cold_tier.rs`](mistralrs-core/src/v100/qsa_cold_tier.rs) · [`qsa_cold_tier.cu`](mistralrs-core/src/cuda/v100/qsa_cold_tier.cu) |
| **DeepSeek-V4.1 MXFP4 & 共享 Engram** | 64 GiB `/dev/shm` 共享 Engram `RowCache`、`PairHandoff`、`B=2..8` 批解码与前缀感知 CED | [`hf_engram.rs`](mistralrs-core/src/models/deepseek41/hf_engram.rs) · [`deepseek41/`](mistralrs-core/src/pipeline/deepseek41/) |
| **稀疏注意力、`LeapQuant` 与直读加载** | QSA 分组 TC 核、`LeapQuant-R4I8` (`2.56×`)、`pp_scaled` 异步信箱与按需字节直读 | [`qsa_grouped.cu`](mistralrs-core/src/cuda/v100/qsa_grouped.cu) · [`kda.rs`](mistralrs-core/src/models/glm5_next/kda.rs) · [`direct_load.rs`](mistralrs-core/src/models/glm5_next/direct_load.rs) |
| **Schema 草稿、显存守护与视觉** | `ToolChoice::Required`、4 层显存崩溃守护、`503`/exit 70 看门狗与 24 层视觉 | [`tool_json_draft.rs`](mistralrs-core/src/pipeline/glm5_next_hf/tool_json_draft.rs) · [`stall.rs`](mistralrs-core/src/engine/stall.rs) · [`qwen3_vl/`](mistralrs-core/src/vision_models/qwen3_vl/) |

> **开源致谢与源码来源**：绝大多数 V100（SM70）CUDA 内核与 Rust 调度/通信/内存系统为本项目自研重写；少数内核与适配文件参考并改编自 `1Cat-vLLM` 及其上游社区工程（`flash-attention-v100`、`v100-skinny`、`sglang-V100`）与 `llama.cpp`，所有来源与许可证均严格保留于代码文件头与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 🚧 已知边界

以下为客观工程约束与实测口径边界，生产部署前请务必确认：

**硬件与拓扑**：
- 仅面向 **NVIDIA Tesla V100（SM70）** 构建，不兼容无 `mma.m8n8k4` 或非同代架构硬件；`Qwen3.8-Flash-Next` 支持 **4 卡 TP4** 与 **8 卡 TP8 / HTP8**，`GLM-5.3-Flash` 与 `DeepSeek-V4.1-Flash MXFP4` 面向 **8 卡双岛 HTP8 / PP2×TP4**。
- 在开启严格模式 Intel VT-d IOMMU（未加 `iommu=pt`）的双桥主机上，跨根桥 PCIe BAR1 P2P 会触发 `DMAR` 硬件故障；`glm5-serve.sh` 与 `start.sh` 在 8 卡模式下默认设置 `NCCL_P2P_LEVEL=NVL` 并通过岛内 NVLink Push AR + 跨岛主机/压缩 `IslandAR` 彻底规避跨桥 `DMAR`（实测全线 `DMAR_DELTA=0`）。

**GLM-5.3-Flash NVFP4（`v0.1.3`）**：
- 支持**文本与图片**输入（`image_url`），暂不支持视频；多条长 prompt 并发解码时受归约与分块排序影响，不保证逐 token 与单流绝对一致。
- 零改动原生加载共享 `Glm5NextForConditionalGeneration` 架构的 NVIDIA ModelOpt `NVFP4` / `W4A16_NVFP4` 权重（如 `GLM-5.3-Flash` 与标准 `W4A16_NVFP4` 导出的 `Sage-S2.1-Flash`）；使用 `csf_32x2_v1` 或 `MXFP8` 稠密壳的第三方容器需先离线解包为标准 `F8_E4M3` + `BF16`。
- 启用 2M 分层 `ColdLatentTier` 时需保持 `GLM5_MLA_DCP2=0` 与主机可用内存充足（建议 >=160 GiB）；当 GPU KV 池与主机换页预算同时耗尽时，超限到达请求将干净排队或返回 `HTTP 400` 拒绝服务，防止 8 卡崩组。

**Qwen3.8-Flash-Next NVFP4 & DeepSeek-V4.1-Flash MXFP4**：
- Qwen3.8 4 卡推荐 `TOPOLOGY=tp4`（`MTP4`），8 卡双岛推荐 `TOPOLOGY=htp8`（`MTP5 + EMA`）；启用统一前缀缓存请务必传递 **`--prefix-cache-n > 0`**。开启视觉编码器（`VISION=1`）时视频输入未验证；256K 超长开放式输出在温度 `0` 下仍可能因长程累积浮点序出现末段微小差异。
- DeepSeek-V4.1-Flash `v0.1.3` 重点验证了 **HF MXFP4 8 卡 HTP8 Wave 3C**（含 64 GiB `/dev/shm` 共享 Engram 与 `256K×8` 并发）；历史 4 卡 IQ2_XXS GGUF 路径沿用早期 `start-dsv41.sh` 边界结论。

**引擎守护说明**：
- 卡死监视器可拦截“步数完全停滞”并触发 `/health 503` 与整组退出码 `70`，默认阈值 `120 s / 600 s` 建议按业务最大多图/冷预填步长调大。

---

## 📦 版本演进

<p align="center"><img src="res/volta/versions.svg" alt="版本演进线：v0.0.1-v0.0.6 双旗舰基线 -> v0.0.7-v0.0.9 DFlash2 与 LeapQuant -> v0.1.0-v0.1.2 Waves 与抗挂死加固 -> v0.1.3 三旗舰统一 8 卡 HTP8 -> v0.1.4 Wave 4+5 全栈重铸 -> v0.1.5 当前：Host-KV 16x512K 双旗舰全栈 (GLM 500K 冷层 7.66x、Qwen 4 卡 8M 池 482K 捞针 63 tok/s、Issue #1 跨段死锁根治)" width="100%"></p>

> 发布版本号按语义化版本 `v0.x.y` 维护；底层 Rust CLI crate 沿用上游 `0.9.4`。

---

## 📚 文档索引

| 类别 | 推荐入口 | 内容简介 |
| --- | --- | --- |
| **GLM-5.3-Flash 运维手册** | [scripts/v100/glm5-serve/README.md](scripts/v100/glm5-serve/README.md) · [glm5-serve.env.example](scripts/v100/glm5-serve/glm5-serve.env.example) | `v0.1.5` 8 卡 `HTP8 + INT4G16` 与 `PP2×TP4 (B23/B24/B25 + 2M 池级冷存)` 一键启停配置、前缀恢复与排障 |
| **Qwen3.8 / DSv4.1 启动脚本** | [scripts/v100/README.md](scripts/v100/README.md) · [start.sh](scripts/v100/start.sh) · [start-dsv41-mxfp4.sh](scripts/v100/start-dsv41-mxfp4.sh) · [start-dsv41.sh](scripts/v100/start-dsv41.sh) | Qwen3.8 `TP4/TP8/HTP8` 与 DeepSeek-V4.1 MXFP4 Wave 3C / GGUF 启动脚本与参数手册 |
| **V100 性能与配置指南** | [v100-long-context.md](docs/src/content/docs/guides/perf/v100-long-context.md) · [deepseek41-v100.md](docs/src/content/docs/guides/perf/deepseek41-v100.md) · [ple-overlays.md](docs/src/content/docs/guides/customize/ple-overlays.md) | SM70 长上下文参数开关、DeepSeek-V4.1 运行选项与 PLE 行覆写格式说明 |
| **口径说明与开源声明** | [DATA-SOURCES.md](res/volta/DATA-SOURCES.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE) | README 图表各项指标的硬件配置与实测口径、第三方代码版权声明与 MIT 许可证 |

---

## 📄 许可证

与上游 `mistral.rs` 相同，采用 **MIT License**，详见 [LICENSE](LICENSE)（Copyright (c) 2024 Eric Buehler）及 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型权重与 NVIDIA CUDA / NCCL 运行时库各自适用其独立许可证。

<div align="center">
<sub>上游项目：<a href="https://github.com/EricLBuehler/mistral.rs">EricLBuehler/mistral.rs</a></sub>
</div>
