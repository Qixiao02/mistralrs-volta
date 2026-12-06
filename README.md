<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/hero-light.svg">
  <img alt="mistralrs-volta v0.1.6" src="res/volta/hero-dark.svg" width="100%">
</picture>

<br/>

[![Release](https://img.shields.io/github/v/release/Qixiao02/mistralrs-volta?style=flat-square&color=16a34a)](https://github.com/Qixiao02/mistralrs-volta/releases/latest)
![GPU](https://img.shields.io/badge/GPU-Tesla%20V100%20SM70-1e293b?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-12.x%20%2B%20NCCL-1e293b?style=flat-square)
![API](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic-1e293b?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-1e293b?style=flat-square)

[快速开始](#快速开始) · [性能实测](#性能实测) · [最佳运行参数](#最佳运行参数) · [部署注意](#部署注意) · [完整基准](docs/BENCHMARKS.md) · [更新日志](CHANGELOG.md)

</div>

---

## 支持模型

基于 [mistral.rs](https://github.com/EricLBuehler/mistral.rs) 针对 **NVIDIA Tesla V100（SM70）** 重写 NVFP4 / 块级 FP8 算子、SM70 DFlash2 投机链、双岛通信与超长上下文分层缓存，提供兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）的 HTTP 服务及内置 Web UI（`/ui`）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-models-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-models-light.svg">
  <img alt="支持旗舰模型总览（v0.1.6 · 2×/4×/8× V100-32GB）" src="res/volta/tbl-models-dark.svg" width="100%">
</picture>

---

## 快速开始

> 运行环境：Linux x86_64（`glibc >= 2.35`，AVX2）、2× / 4× / 8× Tesla V100-32GB、NVIDIA 驱动 `>= 525`。

```bash
VER=0.1.6
BASE="https://github.com/Qixiao02/mistralrs-volta/releases/download/v${VER}"
# 国内网络可改用镜像加速：
# BASE="https://gh-proxy.com/${BASE}"

curl -fLO "${BASE}/mistralrs-v100-${VER}-linux-x86_64.tar.gz"
curl -fLO "${BASE}/SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf "mistralrs-v100-${VER}-linux-x86_64.tar.gz" && cd "mistralrs-v100-${VER}"
./check-env.sh
```

> 宿主机若缺少 CUDA 12.x / NCCL 2.x 运行库，可复用 [`v0.1.5` 的 `mistralrs-v100-0.1.5-cuda12-libs.tar.gz`](https://github.com/Qixiao02/mistralrs-volta/releases/tag/v0.1.5) 解压覆盖到 `mistralrs-v100-0.1.6/`（`tar -xzf mistralrs-v100-0.1.5-cuda12-libs.tar.gz --strip-components=1 -C mistralrs-v100-0.1.6`，不改动系统库）。

<details>
<summary>从源码编译（需要 CUDA 12.x + NCCL + Rust stable）</summary>

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" \
cargo build --release -p mistralrs-cli --bin mistralrs --features "cuda v100 nccl"
```

</details>

---

## 性能实测

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/bench-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/bench-light.svg">
  <img alt="mistralrs-volta v0.1.6 V100-32GB 三旗舰实测概览" src="res/volta/bench-dark.svg" width="100%">
</picture>

### GLM-5.3-Flash（8× V100-SXM2-32GB，真实源码语料 `cached=0`）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/glm5-charts-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/glm5-charts-light.svg">
  <img alt="GLM-5.3-Flash 8× V100 预填吞吐与 500K 冷层跃迁实测" src="res/volta/glm5-charts-dark.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-glm5-bench-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-glm5-bench-light.svg">
  <img alt="GLM-5.3-Flash 8× V100 实测曲线与总表" src="res/volta/tbl-glm5-bench-dark.svg" width="100%">
</picture>

### Qwen3.8-Flash-Next（4× TP4 / 8× HTP8 · SM70 DFlash2 block8 + 8M–32M Host-KV）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/qwen38-charts-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/qwen38-charts-light.svg">
  <img alt="Qwen3.8-Flash-Next DFlash2 HTP8 跃迁与 8M Host-KV 实测" src="res/volta/qwen38-charts-dark.svg" width="100%">
</picture>

#### 纯 HBM 极速档（SM70 `DFlash2 block8` + 8 卡对称 `HTP8`，≤256K 池）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-qwen38-hbm-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-qwen38-hbm-light.svg">
  <img alt="Qwen3.8-Flash-Next 纯 HBM 极速档实测曲线与总表" src="res/volta/tbl-qwen38-hbm-dark.svg" width="100%">
</picture>

#### 4 卡 8M（`16×512K`）Host-KV 档（`HOST_KV=1 + INDEX_I8=1 + auto LRU`）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-qwen38-hostkv-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-qwen38-hostkv-light.svg">
  <img alt="Qwen3.8-Flash-Next 4 卡 8M Host-KV 曲线与实测" src="res/volta/tbl-qwen38-hostkv-dark.svg" width="100%">
</picture>

### Qwen4-35B-A3B（2×/4×/8× V100 · 原生 FP8 / NVFP4 + DFlash2 + `T>0` GPU 异步链 + 1M HBM）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/qwen4-35b-charts-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/qwen4-35b-charts-light.svg">
  <img alt="Qwen4-35B-A3B Wave 3.6 全栈与 2/4/8 卡拓扑扩展实测" src="res/volta/qwen4-35b-charts-dark.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-qwen4-35b-bench-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-qwen4-35b-bench-light.svg">
  <img alt="Qwen4-35B-A3B 全拓扑实测曲线与矩阵" src="res/volta/tbl-qwen4-35b-bench-dark.svg" width="100%">
</picture>

> **关键消融与内核收益**：DFlash2 4-stream HC 聚合从 `tap=mean` 升级为 **`tap=mix`**（按层可学习 `hc_mix` 权重加权）后，同机实测 GSM8K `AL 4.34 -> 6.02 (+1.68)`（`436.0 -> 620.4 tok/s`）、HumanEval `AL 3.68 -> 5.00 (+1.32)`（`375.7 -> 511.3 tok/s`）；新增 **`T>0` 稀疏 GPU 异步验证→备草稿→草稿链**（零 `D2H` 中断），`T=0.6` 相比同步校验再提 **`+8.2%`**；4 卡 `target_graph (b=1, r=8)` 压至 **`7.34 ms`**（NVFP4）/ **`7.99 ms`**（FP8），325/325 项 SM70 真卡单测全绿。

### 8M 显存账本与 1K → 500K 超长上下文走势

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/memory-scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/memory-scaling-light.svg">
  <img alt="4 卡 8M 稀疏索引显存红线与 1K 到 500K 零断崖解码走势" src="res/volta/memory-scaling-dark.svg" width="100%">
</picture>

> 全线实测 `DMAR=0`、`Xid=0`、`PARITY=f83659b79a46` 逐位一致。完整分项与口径见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与 [DATA-SOURCES.md](res/volta/DATA-SOURCES.md)。

---

## 最佳运行参数

### 1. GLM-5.3-Flash（8× V100，通过 `glm5-serve/glm5-serve.env` 配置后运行 `./glm5-serve.sh start`）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-glm5-profiles-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-glm5-profiles-light.svg">
  <img alt="GLM-5.3-Flash 最佳运行档位速选" src="res/volta/tbl-glm5-profiles-dark.svg" width="100%">
</picture>

<details>
<summary><b>展开查看 GLM-5.3 Profile A / B / C 完整最佳参数（可直接写入 <code>glm5-serve.env</code>）</b></summary>

#### Profile A：8 卡 HTP8 + INT4G16 + 2M 池级冷存（默认全能）
```bash
TOPOLOGY=tp8
GPUS_TP8=0,1,2,3,4,5,6,7
MAX_MODEL_LEN=262400             # 需跑单路 500K 时改为 550000
MAX_SEQS=8                       # 需 B=16 时改为 16
GLM5_HIERARCHICAL_TP8=1
GLM5_MLA_DCP2=0
MISTRALRS_V100_PUSH_ALLREDUCE=1
MISTRALRS_V100_P2P_RS_AG=1
MISTRALRS_V100_P2P_RS_HC_COMBINE=0
MISTRALRS_V100_ISLAND_ALLREDUCE=1
MISTRALRS_V100_ISLAND_AR_COMPRESS=1
MISTRALRS_V100_ISLAND_AR_PREFILL_BITS=4
GLM5_COMM_OVERLAP=1
GLM5_SHARDED_MHC=1
GLM5_MHC_FUSED_ZC_PROXY=0        # B=8 吞吐优先可设 1（约 +2–3%）
GLM5_MOE_W2_ATOMIC_FREE=1
GLM5_DENSE_W8=all
GLM5_EP2_INTERLEAVE=1
GLM5_SPEC_TREE=off
MISTRALRS_GLM5_SPEC_AHEAD=1
GLM5_ACTIVE_HOT_KV_TOKENS=32768
GLM5_ACTIVE_COLD_RAM_MIB=16384
GLM5_ACTIVE_MAX_HOT_SEQS=8       # 跑 B=16 时改为 16
GLM5_COLD_SHM_DEDUP=1
GLM5_COLD_POOL_CACHE_MIB=192
GLM5_COLD_PREFILL_SUBTILE=256
GLM5_COLD_STAGE_DMA=1
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,chunk=8192,chunk_shared=4096,kv_tokens=2097152,headroom=1536,gpu_cache=0,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,dense_w8=all,index_decode=sharded,kda_step=pinned,kda_state=f32,kda_ckpt=r4i8,pld=auto,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,drafter_exec=graph,spec_k=7"
```

#### Profile B：8 卡 PP2×TP4 纯 HBM 极速预填与稳态并发（推荐 125 GB 内存机）
```bash
TOPOLOGY=pp2
BOUNDARY=24                      # 24 两段近平衡，25 Stage 1 更宽裕（切勿降到 21/22）
GPUS_STAGE0=0,1,2,3
GPUS_STAGE1=4,5,6,7
MAX_MODEL_LEN=262400
MAX_SEQS=8
GLM5_HIERARCHICAL_TP8=0
GLM5_PP_MULTI_SPEC_MAX_SLOTS=8   # 跑 B=16 时改为 16
GLM5_SPEC_TREE=off
GLM5_MIXED_PREFILL_ROWS=4096     # 若更看重压低 ITL p99 改为 2048
GLM5_PP_ADAPTIVE_CHUNK=1
GLM5_ACTIVE_HOT_KV_TOKENS=0      # 显式关闭冷层，避免与 gpu_cache=2048 叠加
GLM5_ACTIVE_COLD_RAM_MIB=0
MISTRALRS_VOTE_MIN_TIMEOUT_S=60
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=2048,gpu_cache=2048,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph"
```

#### Profile C：8 卡 PP2×TP4 + 2M 池级冷存（`4×500K` 超长多子代理最强档）
```bash
TOPOLOGY=pp2
BOUNDARY=23                      # 需更高 Stage 1 余量可改为 24
GPUS_STAGE0=0,1,2,3
GPUS_STAGE1=4,5,6,7
MAX_MODEL_LEN=550000
MAX_SEQS=8                       # 支持到 16
GLM5_HIERARCHICAL_TP8=0
GLM5_PP_MULTI_SPEC_MAX_SLOTS=8   # 跑 B=16 时改为 16
GLM5_SPEC_TREE=off
GLM5_MIXED_PREFILL_ROWS=4096
GLM5_PP_ADAPTIVE_CHUNK=1
GLM5_ACTIVE_HOT_KV_TOKENS=32768
GLM5_ACTIVE_COLD_RAM_MIB=16384
GLM5_ACTIVE_MAX_HOT_SEQS=8
GLM5_COLD_SHM_DEDUP=1
GLM5_COLD_POOL_CACHE_MIB=192
GLM5_COLD_PREFILL_SUBTILE=256
GLM5_COLD_STAGE_DMA=1
MISTRALRS_VOTE_MIN_TIMEOUT_S=60
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,kv_tokens=2097152,headroom=1536,gpu_cache=0,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph"
```

</details>

### 2. Qwen3.8-Flash-Next（4× / 8× V100，通过 `./start.sh` 启动）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-qwen38-profiles-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-qwen38-profiles-light.svg">
  <img alt="Qwen3.8-Flash-Next 最佳运行档位速选" src="res/volta/tbl-qwen38-profiles-dark.svg" width="100%">
</picture>

<details>
<summary><b>展开查看 Qwen3.8 四档完整最佳启动命令（直接复制运行）</b></summary>

#### 档位 A：4 卡 TP4 + SM70 DFlash2 block8（单流峰值 `433.5 tok/s`）
```bash
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
MTP_MODEL=/path/to/Qwen3.8-Flash-Next-DFlash2 \
TOPOLOGY=tp4 PROFILE=capacity GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
MAX_SEQS=8 MAX_BATCH_SIZE=8 PREFIX_CACHE_N=16 \
MISTRALRS_PAGED_L2_CACHE_MIB=16384 \
./start.sh --daemon
```

#### 档位 B：8 卡双岛 HTP8 + DFlash2 + FP16 KV + 对称 INT4G16/ZC_INT8（`B=8 1,031.6` · `128K 11,112`）
```bash
# 跨岛 NVLink 节点（如 PG503）若追求无损跨岛通信，可追加：
# MISTRALRS_V100_ISLAND_AR_COMPRESS=0 MISTRALRS_V100_ISLAND_AR_ZC_INT8=0
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
MTP_MODEL=/path/to/Qwen3.8-Flash-Next-DFlash2 \
TOPOLOGY=htp8 PROFILE=speed GPUS=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
PREFIX_CACHE_N=16 \
MISTRALRS_PAGED_L2_CACHE_MIB=16384 \
./start.sh --daemon
```

#### 档位 C：4 卡 TP4 + 8M（`16×512K`，上限 `32M`）Host-KV + INT8 索引（超长高并发）
```bash
# 注：若权重 config.json 原生上限为 262144，跑 512K 上下文需配置 YaRN factor=2.0
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
TOPOLOGY=tp4 GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
KV_TOKENS=8388608 MAX_SEQ_LEN=524288 \
MAX_SEQS=16 MAX_BATCH_SIZE=16 PREFIX_CACHE_N=16 \
PREFILL_CHUNK=8192 MAX_BATCHED_TOKENS=8192 \
MTP_ENABLE=1 MTP_N_PREDICT=4 \
MISTRALRS_CUDA_GRAPHS=0 \
MISTRALRS_V100_QSA_HOST_KV=1 \
MISTRALRS_V100_QSA_INDEX_I8=1 \
MISTRALRS_V100_QSA_HOST_CACHE_MIB=auto \
MISTRALRS_V100_QSA_CPU_ATTN=0 \
MISTRALRS_POOL_WASH_AVAIL_MIB=1024 \
./start.sh --daemon
```

#### 档位 D：无草稿权重兼容档（4 卡 `TP4 + MTP4` / 8 卡 `HTP8 + MTP5 + EMA`）
```bash
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
TOPOLOGY=tp4 GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
MAX_SEQS=8 MAX_BATCH_SIZE=8 PREFIX_CACHE_N=16 \
MTP_ENABLE=1 MTP_N_PREDICT=4 \
MISTRALRS_PAGED_L2_CACHE_MIB=16384 \
./start.sh --daemon
```

</details>

### 3. Qwen4-35B-A3B（2× / 4× / 8× V100，通过 `./start.sh` 一键启动）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/tbl-qwen4-profiles-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/tbl-qwen4-profiles-light.svg">
  <img alt="Qwen4-35B-A3B 最佳运行档位速选" src="res/volta/tbl-qwen4-profiles-dark.svg" width="100%">
</picture>

<details>
<summary><b>展开查看 Qwen4-35B-A3B 四档完整最佳启动命令（直接复制运行）</b></summary>

#### 档位 A：4 卡 TP4 FP8 1M + DFlash2（GSM8K `714.8` / 峰 `819.4` · `630K` 捞针 HIT）
```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
MTP_MODEL=/path/to/Qwen4-35B-A3B-Dflash2 \
TOPOLOGY=tp4 PROFILE=capacity GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./start.sh --daemon
```

#### 档位 B：4 卡 TP4 NVFP4 262K + DFlash2（仅 `17.4 GiB/卡` · `B=1 581` / `B=8 1,694`）
```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 \
MTP_MODEL=/path/to/Qwen4-35B-A3B-Dflash2 \
TOPOLOGY=tp4 PROFILE=speed GPUS=0,1,2,3 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./start.sh --daemon
```

#### 档位 C：2 卡 64GB TP2 FP8 1M + DFlash2（双卡纯 HBM 1M · `B=1 353` / `B=8 965`）
```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
MTP_MODEL=/path/to/Qwen4-35B-A3B-Dflash2 \
TOPOLOGY=tp2 PROFILE=capacity GPUS=0,1 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./start.sh --daemon
```

#### 档位 D：8 卡双岛 HTP8 + DFlash2（FP8 1M `capacity` 或 NVFP4 262K `speed`）
```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
MTP_MODEL=/path/to/Qwen4-35B-A3B-Dflash2 \
TOPOLOGY=htp8 PROFILE=capacity GPUS=0,1,2,3,4,5,6,7 LISTEN_HOST=0.0.0.0 LISTEN_PORT=8196 \
./start.sh --daemon
```

</details>

---

## 部署注意

1. **硬件范围**：仅支持 **NVIDIA Tesla V100（SM70）**，2 卡（Qwen4-35B-A3B）、4 卡或 8 卡部署；开启严格 VT-d IOMMU 的双桥主机由脚本默认 `NCCL_P2P_LEVEL=NVL` 规避跨桥 `DMAR`。
2. **权重格式**：原生加载标准 ModelOpt `NVFP4` 与 `[128,128]` 块级 `FP8` 权重；自定义压缩封装需先离线解包为标准格式。
3. **GLM-5.3 PP2 分界层**：PP2 场景推荐 `BOUNDARY=24` 或 `25` 拉平两段显存余量（切勿降到 `21/22`）；跨段屏障超时可通过 `MISTRALRS_VOTE_MIN_TIMEOUT_S` 调整。
4. **Qwen3.8 8M 模式**：4 卡 32GB 解锁 `8M (16×512K)` 时必须同时开启 `MISTRALRS_V100_QSA_HOST_KV=1` 与 `MISTRALRS_V100_QSA_INDEX_I8=1`（GPU Pool LRU 默认 `auto` 自动计算）。
5. **Qwen4-35B-A3B 2 卡 64GB 1M**：`start.sh` 检测到 2 卡 `tp2` 时自动设置 `MISTRALRS_V100_PLE_RESIDENT=0` 与 `MISTRALRS_V100_HC_W8=1`，无需额外配置即可稳跑 1M 纯 HBM 池（峰值 `31.5 GiB/卡`，0 OOM）。

---

## 特别致谢

- 特别感谢 **[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)** 在 Tesla V100（SM70）现代大模型推理工程、底层算子与性能基准上的开创性探索与开源贡献，本项目在 SM70 内核实践与工程对标中受益良多。
- 感谢上游 **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** 及社区相关 V100 开源项目（详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。

---

## 文档与许可

- **运维与调优**：[GLM-5.3 运维手册](scripts/v100/glm5-serve/README.md) · [Qwen3.8 脚本手册](scripts/v100/README.md) · [长上下文参数指南](docs/src/content/docs/guides/perf/v100-long-context.md)
- **数据与演进**：[完整基准](docs/BENCHMARKS.md) · [数据口径](res/volta/DATA-SOURCES.md) · [更新日志](CHANGELOG.md)
- **开源许可**：采用上游 [mistral.rs](https://github.com/EricLBuehler/mistral.rs) 的 [MIT License](LICENSE)，第三方内核声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
