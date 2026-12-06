# 完整基准与实测口径

本页汇总 `mistralrs-volta` 在 **NVIDIA Tesla V100-SXM2-32GB**（双 4 卡 NVLink2 岛、岛间 PCIe Gen3 x16、开启严格 VT-d IOMMU）上的详细实测数据与历史对照。更细粒度的指标口径、配置与原始记录见 [DATA-SOURCES.md](../res/volta/DATA-SOURCES.md)。

---

## 0. `v0.1.6` Qwen4-35B-A3B 全栈实测（FP8 / NVFP4 · 2×/4×/8× V100 · Wave 3.6）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../res/volta/qwen4-35b-charts-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../res/volta/qwen4-35b-charts-light.svg">
  <img alt="Qwen4-35B-A3B Wave 3.6 全栈与 2/4/8 卡扩展实测" src="../res/volta/qwen4-35b-charts-dark.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../res/volta/tbl-bench-qwen4-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../res/volta/tbl-bench-qwen4-light.svg">
  <img alt="v0.1.6 Qwen4-35B-A3B 全拓扑实测曲线与总表" src="../res/volta/tbl-bench-qwen4-dark.svg" width="100%">
</picture>

- **纯非投机基线（`--no-mtp`, `r=1`, 4 卡 TP4 `262K FP16`）**：FP8 `B=1 T=0.0` **`189.2`** / `T=0.6` **`189.9 tok/s`**（峰 `194.0`，`target_graph 4.93–5.07 ms / min 4.78 ms`）；NVFP4 `B=1 T=0.0` **`191.9`** / `T=0.6` **`191.2 tok/s`**（峰 `195.7`，`target_graph 4.93–4.99 ms / min 4.79 ms`）。
- **`tap=mix` 消融（同机同二进制）**：`tap=mean`（GSM8K `AL 4.34 / 436.0`，HE `AL 3.68 / 375.7`）→ **`tap=mix`**（GSM8K `AL 6.02 / 620.4` `+1.68 AL`，HE `AL 5.00 / 511.3` `+1.32 AL`）。
- **`T>0` 稀疏 GPU 异步链（`try_chain_sparse_b1`）**：4 卡 NVFP4 `T=0.6` `p99 8.74 -> 8.61 ms`（较关闭异步链 **`+8.2%`**），FP8 峰 `743.6 tok/s`。
- **超长上下文与单测门禁**：FP8 1M TP4 `630K` 大海捞针 **`1/1` 命中**（`42.06 s`，预填 `14,975.2 tok/s`，解码 `111.3 tok/s`）；Wave 3.6 SM70 真卡单测 **`325/325` 全绿**（`223` core + `72` quant + `30` 4-GPU NVLink P2P `hc_mix::tests::sharded`），全程 `DMAR=0`、`Xid=0`。

---

## 1. `v0.1.5` 双旗舰 Host-KV `16×512K` 实测

<p align="center"><img src="../res/volta/v015-host-kv.svg" alt="v0.1.5 Host-KV 16x512K 双旗舰实测" width="100%"></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../res/volta/tbl-bench-v015-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../res/volta/tbl-bench-v015-light.svg">
  <img alt="v0.1.5 双旗舰 Host-KV 16×512K 与稳定性回归实测" src="../res/volta/tbl-bench-v015-dark.svg" width="100%">
</picture>

- `CPU_ATTN=1` A/B：额外释放 `+1.4–1.8 GiB/卡` 显存（`5,406 MiB` 启动剩余），`1K` 解码 `46.3 -> 47.9 tok/s`、`16K B=8` `19.2 tok/s`，适合极致省显存应急，常规推荐默认 `CPU_ATTN=0`。
- 全线测试门禁：`957/957` host 单测 + `7/7` SM70 GPU 奇偶单测全绿，`DMAR=0`、`Xid=0`。

---

## 2. GLM-5.3-Flash NVFP4（8× V100，Wave 4+5 真实源码语料 `cached=0`）

<p align="center"><img src="../res/volta/glm-v014-wave5.svg" alt="GLM-5.3 Wave 4+5 与 4x500K 实测" width="100%"></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../res/volta/tbl-bench-glm5-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../res/volta/tbl-bench-glm5-light.svg">
  <img alt="GLM-5.3-Flash Wave 4+5 双模式曲线与对比" src="../res/volta/tbl-bench-glm5-dark.svg" width="100%">
</picture>

> 历史分段图表留档：[glm-prefill.svg](../res/volta/glm-prefill.svg) · [glm-decode.svg](../res/volta/glm-decode.svg) · [glm-ttft.svg](../res/volta/glm-ttft.svg) · [glm-dflash2.svg](../res/volta/glm-dflash2.svg)

---

## 3. Qwen3.8-Flash-Next NVFP4（`v0.1.6` SM70 DFlash2 block8 + 8 卡对称 HTP8 + 8M–32M Host-KV）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../res/volta/tbl-bench-qwen38-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../res/volta/tbl-bench-qwen38-light.svg">
  <img alt="Qwen3.8-Flash-Next NVFP4 演进曲线与完整实测" src="../res/volta/tbl-bench-qwen38-dark.svg" width="100%">
</picture>

> 历史分段图表留档：[swift-compare.svg](../res/volta/swift-compare.svg) · [perf.svg](../res/volta/perf.svg) · [kv.svg](../res/volta/kv.svg)
