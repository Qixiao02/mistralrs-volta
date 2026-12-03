# 完整基准与实测口径

本页汇总 `mistralrs-volta` 在 **NVIDIA Tesla V100-SXM2-32GB**（双 4 卡 NVLink2 岛、岛间 PCIe Gen3 x16、开启严格 VT-d IOMMU）上的详细实测数据与历史对照。更细粒度的指标口径、配置与原始记录见 [DATA-SOURCES.md](../res/volta/DATA-SOURCES.md)。

---

## 1. `v0.1.5` 双旗舰 Host-KV `16×512K` 实测

<p align="center"><img src="../res/volta/v015-host-kv.svg" alt="v0.1.5 Host-KV 16x512K 双旗舰实测" width="100%"></p>

| 模型与配置 | 优化前基线 | **`v0.1.5` 实测** | 提升与校验 |
| --- | ---: | ---: | --- |
| **GLM-5.3 PP2 (`B23+leapquant+2M`) `4×500K`** | 冷层 `13.6 tok/s` / 墙钟 `662.3 s` | **`104.2 tok/s`** / **`532.9 s`** | **`7.66×` 冷层解码** · `-19.5%` 墙钟 · SHM `2,944 MiB` · `4/4 HIT` |
| **GLM-5.3 HTP8 (`+2M ColdTier`) `4×500K`** | 冷层 `13.1 tok/s` | **`48.4` / `43.4 tok/s`** | **`3.3–3.7×` 冷层解码** · SHM `5,632 MiB` · `4/4 HIT` · `B=16 OK` |
| **GLM-5.3 PP2 共享前缀跨冷窗回归（`4×50.7K`）** | 跨段 `vote_min` 30s 超时 | **`4/4 OK` · `58.04 s` (`54.7 tok/s`)** | `4/4 HIT` · `PARITY=f83659b79a46` · `0 vote_min / 0 exit 70` |
| **Qwen3.8 4 卡 TP4 `8M` (`16×512K`) + `MTP4` 索引显存** | `6,657 MB` *(FP16 超限)* | **`3,537 MB/卡`** (`INDEX_I8=1`) | **`-46.9%` HBM**（`-3.12 GB/卡`），原生解锁 4 卡 `8M` |
| **Qwen3.8 4 卡 `482K` 75% 深度（~362K）大海捞针** | 旧版 256K 截断 | **`1/1` 精确命中 · `63.0 tok/s`** | 512K 零截断 · `max_shm 6,820 MiB` (`14.1 GiB/1M`) |
| **Qwen3.8 4 卡 Host-KV `B=8 -> B=16` (`1K` / `16K` / `64K`)** | `64K B=16` `79.9` *(定长 1536M 抖动)* | **`272.9 (+20.5%)` / `251.5 (+23.0%)` / `209.4 (+10.9%)`** | `auto 2368 MiB` LRU + 128 行单趟：**`16×64K` 提速 `2.62×`**、`16/16 HIT` |

- `CPU_ATTN=1` A/B：额外释放 `+1.4–1.8 GiB/卡` 显存（`5,406 MiB` 启动剩余），`1K` 解码 `46.3 -> 47.9 tok/s`、`16K B=8` `19.2 tok/s`，适合极致省显存应急，常规推荐默认 `CPU_ATTN=0`。
- 全线测试门禁：`957/957` host 单测 + `7/7` SM70 GPU 奇偶单测全绿，`DMAR=0`、`Xid=0`。

---

## 2. GLM-5.3-Flash NVFP4（8× V100，Wave 4+5 真实源码语料 `cached=0`）

<p align="center"><img src="../res/volta/glm-v014-wave5.svg" alt="GLM-5.3 Wave 4+5 与 4x500K 实测" width="100%"></p>

| 场景（双岛无跨岛 NVLink，严格 VT-d IOMMU） | `v0.1.3` HTP8 | **HTP8 (`+INT4G16`)** | **PP2 (`B23 + leapquant`)** |
| --- | ---: | ---: | ---: |
| **`16K` 暖态预填** | `6,085.7 tok/s` | **`6,456.4 tok/s`** (`+6.1%`) | `5,747.4 tok/s` |
| **`48K` 预填 / 解码** | `1,844.3` / — | **`6,134.5`** (`3.33×`) / **`147–173 tok/s`** | **`6,438.7 tok/s`** / `91–123` |
| **`128K` 预填 / 解码** | — | **`5,906.8`** / **`142–161 tok/s`** (`4.62×`) | **`6,673.2 tok/s`** (`20.45 s`) |
| **`MIXED_B4`（1 短 + 3×15K 长）** | `3,722.0 tok/s` | **`5,121 tok/s`** (`+37.6%`) | **`5,016 tok/s`** (`+26.6%`) |
| **`B=1` 短文 / `B=8` 并发解码** | `82–127` / — | **`200–210`** / **`286–293 tok/s`** *(跨岛 NVLink 节点可达 `380–450+`)* | `109–164` / **`252–295 tok/s`** |
| **`4×125K`（`544K`）并发** | — | `4/4 OK` · `110.9 s` (`166.5` 尾解码) | `4/4 OK` · `122.0 s` (`147.0` 尾解码) |

> 历史分段图表留档：[glm-prefill.svg](../res/volta/glm-prefill.svg) · [glm-decode.svg](../res/volta/glm-decode.svg) · [glm-ttft.svg](../res/volta/glm-ttft.svg) · [glm-dflash2.svg](../res/volta/glm-dflash2.svg)

---

## 3. Qwen3.8-Flash-Next NVFP4（4× V100 TP4+MTP4 / 8× HTP8+MTP5）

| 场景 | 实测指标 | 条件 |
| --- | --- | --- |
| **4 卡纯 HBM `TP4 + MTP4` (`16K, T=0.6, L2=16 GiB`)** | 冷预填 **`7,982.2`** · `B=1` TTFT **`163 ms`** / 均 **`247.8`** (峰 `274.6`) · `B=8` 公共 **`859.5`** / E2E **`672.6 tok/s`** | 零运行时图重捕（`capture=16`, `replay=1482`） |
| **4 卡 32K–256K 长文基线（非推测 `I8G64`）** | `128K` 预填 **`9,091.8 tok/s`** · 4K–256K **`16/16` 大海捞针全过** | `MAX_SEQS=4`, CUDA Graph |
| **4 卡 `8M` Host-KV + `INDEX_I8=1` (`v0.1.5`)** | `8,390,944 tok` 仅 `3,537 MB/卡` · `482K` 捞针 **`63.0 tok/s` (`1/1 HIT`)** · `16×16K` **`251.5`** · `16×64K` **`209.4 tok/s`** | `MISTRALRS_V100_QSA_HOST_KV=1`, `INDEX_I8=1`, `HOST_CACHE_MIB=auto` |

> 历史分段图表留档：[swift-compare.svg](../res/volta/swift-compare.svg) · [perf.svg](../res/volta/perf.svg) · [kv.svg](../res/volta/kv.svg)

---

## 4. DeepSeek-V4.1-Flash MXFP4（8× V100 HTP8 Wave 3C）

真实多样代码库语料（`52.48 MiB`、`3,114` 文件、`cached=0`、`DSV41_ENGRAM_SHARED_CACHE_GIB=64`、`PairHandoff`、`DMAR=0 / Xid=0`）：

| 上下文 | 冷预填 (`1 / 4 / 8` 并发) | 纯并发解码 (`B=1 / B=4 / B=8`, `max_tokens=256`) |
| --- | --- | --- |
| **16K** | `4,517 / 4,764 / 4,722 tok/s` | `59.3 / 116.0 / 154.2 tok/s` |
| **32K** | **`5,044 / 5,125 tok/s`** | — |
| **64K** | `1,814–2,301 / 2,225 / 2,245 tok/s` | `60.1 / 121.6` / **`162.2 tok/s`** |
| **128K** | `3,006 tok/s` | `61.1 / 121.3 / 155.4 tok/s` |
| **256K** | `2,525 tok/s` | `61.3 / 101.9` / **`119.0 tok/s`**（`8/8 PASS`，峰值 `29.7 GiB`） |
