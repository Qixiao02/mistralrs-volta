<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="res/volta/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="res/volta/hero-light.svg">
  <img alt="mistralrs-volta v0.1.5" src="res/volta/hero-dark.svg" width="100%">
</picture>

<br/>

[![Release](https://img.shields.io/github/v/release/Qixiao02/mistralrs-volta?style=flat-square&color=16a34a)](https://github.com/Qixiao02/mistralrs-volta/releases/latest)
![GPU](https://img.shields.io/badge/GPU-Tesla%20V100%20SM70-1e293b?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-12.x%20%2B%20NCCL-1e293b?style=flat-square)
![API](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic-1e293b?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-1e293b?style=flat-square)

[快速开始](#快速开始) · [性能实测](#性能实测) · [核心特性](#核心特性) · [部署注意](#部署注意) · [完整基准](docs/BENCHMARKS.md) · [更新日志](CHANGELOG.md)

</div>

---

## 支持模型

基于 [mistral.rs](https://github.com/EricLBuehler/mistral.rs) 针对 **NVIDIA Tesla V100（SM70）** 重写低比特算子、双岛通信与超长上下文分层缓存，提供兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）的 HTTP 服务及内置 Web UI（`/ui`）。

| 模型 | 推荐拓扑 | 上下文 / KV 池 | 核心实测速度（V100-SXM2-32GB） | 启动入口 |
| --- | --- | --- | --- | --- |
| **GLM-5.3-Flash** `NVFP4` | 8 卡 `HTP8` 或 `PP2×TP4` | `2M` 池级冷存（支持扩至 `8M`） | 短文 `200–210` · `128K` 预填 `6,673` / 解码 `161` · `4×500K` 冷层 **`104.2 tok/s`** | `glm5-serve/glm5-serve.sh` |
| **Qwen3.8-Flash-Next** `NVFP4` | 4 卡 `TP4+MTP4` 或 8 卡 `HTP8+MTP5` | 纯 HBM `256K` / Host-KV **`8M (16×512K)`** | 纯 HBM `B=8` **`859.5`** · Host-KV `482K` 捞针 **`63.0`** / `16×64K` **`209.4 tok/s`** | `start.sh` |
| **DeepSeek-V4.1-Flash** `MXFP4` | 8 卡 `HTP8` | `256K × 8` + 64 GiB 共享 Engram | `32K` 预填 `5,125` · `B=8` 解码 **`162.2`** · `256K×8` **`119.0 tok/s`** | `start-dsv41-mxfp4.sh` |

---

## 快速开始

> 运行环境：Linux x86_64（`glibc >= 2.35`，AVX2）、4× 或 8× Tesla V100-32GB、NVIDIA 驱动 `>= 525`。

### 1. 下载预编译包（免编译）

```bash
VER=0.1.5
BASE="https://github.com/Qixiao02/mistralrs-volta/releases/download/v${VER}"
# 国内网络可改用镜像加速：
# BASE="https://gh-proxy.com/${BASE}"

curl -fLO "${BASE}/mistralrs-v100-${VER}-linux-x86_64.tar.gz"
curl -fLO "${BASE}/SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf "mistralrs-v100-${VER}-linux-x86_64.tar.gz" && cd "mistralrs-v100-${VER}"
./check-env.sh
```

> 宿主机若缺少 CUDA 12.x / NCCL 2.x 运行库，可额外下载同版本的 `mistralrs-v100-0.1.5-cuda12-libs.tar.gz` 解压到同一目录（不改动系统库）。

### 2. 启动服务

```bash
# GLM-5.3-Flash（8 卡，先在 glm5-serve.env 填写模型与 DFlash2 路径）
cd glm5-serve && cp glm5-serve.env.example glm5-serve.env && ./glm5-serve.sh start

# Qwen3.8-Flash-Next（4 卡 TP4；需 8M Host-KV 时追加 MISTRALRS_V100_QSA_HOST_KV=1 MISTRALRS_V100_QSA_INDEX_I8=1）
MODEL_DIR=/path/to/Qwen3.8-NVFP4 TOPOLOGY=tp4 GPUS=0,1,2,3 ./start.sh --daemon

# DeepSeek-V4.1-Flash MXFP4（8 卡 HTP8）
MODEL_DIR=/path/to/DeepSeek-V4.1-MXFP4 ./start-dsv41-mxfp4.sh
```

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
  <img alt="mistralrs-volta v0.1.5 V100-32GB 实测概览" src="res/volta/bench-dark.svg" width="100%">
</picture>

| 模型与模式（V100-SXM2-32GB） | 预填吞吐 | 解码吞吐 | 极限并发与校验 |
| --- | --- | --- | --- |
| **GLM-5.3** `HTP8 + INT4G16` | `16K` `6,456` · `128K` `5,907 tok/s` | 短文 `200–210` · `128K` `148–161` · `B=8` `293` *(跨岛 NVLink 可达 `380+`)* | `4×500K (2.1M)` 冷层 `48.4` (`3.7×`) · `4/4` 捞针 |
| **GLM-5.3** `PP2 + 2M 池级冷存` | `128K` **`6,673 tok/s`** (`20.5 s`) | `4×500K` 冷层 **`104.2 tok/s`** (`7.66×`) · `B=8` `252–295` | `4×500K` `532.9 s` · `/dev/shm` 仅 `2.9 GiB` |
| **Qwen3.8** 4 卡 `TP4 + MTP4` | `16K×8` `7,982` · `128K` `9,092 tok/s` | 纯 HBM `B=8` **`859.5`** · Host-KV `16×16K` **`251.5`** / `16×64K` **`209.4`** | `8M` 索引仅 `3,537 MB/卡` · `482K` 捞针 `1/1` 命中 |
| **DeepSeek-V4.1** `MXFP4 HTP8` | `32K` `5,125` · `256K` `2,525 tok/s` | `B=1` `61.3` · `B=8` **`162.2`** · `256K×8` **`119.0 tok/s`** | `256K×8` `8/8 PASS` · 峰值 `29.7 GiB` |

> 全线实测 `DMAR=0`、`Xid=0`。完整配置口径与分项历史对比见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与 [DATA-SOURCES.md](res/volta/DATA-SOURCES.md)。

---

## 核心特性

- **SM70 原生低比特算子**：NVFP4 / MXFP4 加载期重排与寄存器内 `mma.m8n8k4` 解码、无原子 4-band MoE、PTX KDA/GDN `LeapQuant-R4I8`（循环状态显存降 `2.56×`）。
- **池级 Host-KV 分层引擎**：GLM-5.3 `2.1 KiB` 池级异步 DMA + `/dev/shm` 去重；Qwen3.8 `ColdQsaTier` + `INT8 136B` 稀疏索引（显存降 `46.9%`）+ 自适应 GPU Pool LRU。
- **双岛高稳通信与投机**：岛内 NVLink Push AR + 跨岛 `INT4G16` 压缩 AR（严格 VT-d IOMMU 下 `0 DMAR`）；DFlash2 `B=16` 与 Qwen `MtpChainGraph` 全图投机。

---

## 部署注意

1. **硬件范围**：仅支持 **NVIDIA Tesla V100（SM70）**，4 卡或 8 卡部署；开启严格 VT-d IOMMU 的双桥主机由脚本默认 `NCCL_P2P_LEVEL=NVL` 规避跨桥 `DMAR`。
2. **权重格式**：原生加载标准 ModelOpt `NVFP4` 与 HF `MXFP4` 权重；自定义压缩封装需先离线解包为标准格式。
3. **GLM-5.3 PP2 分界层**：PP2 模式推荐 `BOUNDARY=24` 或 `25` 拉平两段显存余量（切勿降到 `21/22`）；跨段屏障超时可通过 `MISTRALRS_VOTE_MIN_TIMEOUT_S` 调整。
4. **Qwen3.8 `8M` 模式**：4 卡 32GB 解锁 `8M (16×512K)` 时请同时开启 `MISTRALRS_V100_QSA_HOST_KV=1` 与 `MISTRALRS_V100_QSA_INDEX_I8=1`（缓存默认 `MISTRALRS_V100_QSA_HOST_CACHE_MIB=auto`）。

---

## 文档与许可

- **运维与调优**：[GLM-5.3 运维手册](scripts/v100/glm5-serve/README.md) · [Qwen3.8 / DSv4.1 脚本手册](scripts/v100/README.md) · [长上下文参数指南](docs/src/content/docs/guides/perf/v100-long-context.md)
- **数据与演进**：[完整基准](docs/BENCHMARKS.md) · [数据口径](res/volta/DATA-SOURCES.md) · [更新日志](CHANGELOG.md)
- **开源许可**：采用上游 [mistral.rs](https://github.com/EricLBuehler/mistral.rs) 的 [MIT License](LICENSE)，第三方内核声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
