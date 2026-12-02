# GLM-5.3-Flash NVFP4 服务运维页（v0.1.4 · 8 × V100，HTP8 / PP2 × TP4）

一条命令起服务、看状态、停服务。引擎是 `mistralrs serve`，对外是 OpenAI / Anthropic 兼容接口（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`，流式和非流式）。以下示例路径均为占位符，请按本机实际路径在 `glm5-serve.env` 中配置。

| 项目 | 内容 |
| --- | --- |
| 拓扑 | **`TOPOLOGY=tp8` + `GLM5_HIERARCHICAL_TP8=1`（v0.1.4 旗舰全能 HTP8 + `INT4G16`）**：单阶段 8 卡层级张量并行（岛内 NVLink Push AR + 跨岛 `INT4G16` 压缩 `IslandAR` + 前向 DAG `add_stream` 尾段重叠 + 弹性 2M `ColdLatentTier` + `GLM5_INDEX_DECODE_ISLAND_TP4=1`，默认 `NCCL_P2P_LEVEL=NVL` 防严格 VT-d IOMMU `DMAR`）；**`TOPOLOGY=pp2`（`BOUNDARY=23` + `GLM5_PP_ADAPTIVE_CHUNK=1` + `kda_state=leapquant`）**：双岛两阶流水（阶段 0 = GPU 0–3，阶段 1 = GPU 4–7），可按需叠加 2M `ColdLatentTier` 支撑 `4×500K`（2.1M）极限并发 |
| 入口 | `glm5-serve.sh`（本目录），同目录还要 `glm_chat_template.py`、`glm_no_thp.py` 和 `glm5-serve.env` |
| 实测 | `v0.1.4` 8×V100 双岛（无跨岛 NVLink + 严格 IOMMU）真实代码库语料实测：**HTP8 + INT4G16**：`16K` 暖态 **`6,456 tok/s`**、`48K` **`6,135 tok/s`**（`3.33×` vs `v0.1.3`）、`128K` **`5,886–5,907 tok/s`**、短文解码 **`200–210 tok/s`**、`48K/128K` 解码暴涨至 **`147–173 / 142–161 tok/s`**（`4.6×`）、`B=8` 达 **`286–293 tok/s`**（开 `GLM5_MHC_FUSED_ZC_PROXY=1`）；**PP2 `BOUNDARY=23 + leapquant`**：`128K` 预填 **`6,673 tok/s`**、`MIXED_B4` **`5,016 tok/s`**（`+26.6%`）；**超长 4 并发压测**：`HTP8 2M`、`PP2 纯 HBM`、`PP2 + 2M ColdTier` 三套配置在 `4×125K`（`544K`）与 `4×500K`（**`2.10M`**）均 **`24/24` 通过、`24/24` 大海捞针命中、零崩溃、`DMAR=0 / Xid=0`**（`PP2 + 2M ColdTier` 在 2.1M 下仅 `662 s`，比 HTP8 快 58%） |

## 1. 日常命令

```bash
cd scripts/v100/glm5-serve
cp glm5-serve.env.example glm5-serve.env   # 填入 BIN、MODEL_DIR 与 DFlash2 drafter 路径

# 档位 A（v0.1.4 旗舰全能推荐：8 卡 HTP8 + INT4G16 + 弹性 2M ColdLatentTier + DFlash2）：
# 直接使用新版 glm5-serve.env.example 中的默认配置即可一键启动（跑单路 500K-1M 时将 MAX_MODEL_LEN 设为 550000 或 1048576）：
./glm5-serve.sh start

# 档位 B（PP2×TP4 纯 HBM 极速预填档：BOUNDARY=23 + 自适应短块 + 批量 leapquant；可改 BOUNDARY=24/25 均衡两阶段显存，切勿降到 21/22）：
TOPOLOGY=pp2 BOUNDARY=23 GLM5_HIERARCHICAL_TP8=0 SERVED_MODEL_NAME=GLM-5.3-Flash-PP2TP4-DFlash2 \
GLM5_ACTIVE_HOT_KV_TOKENS=0 GLM5_ACTIVE_COLD_RAM_MIB=0 \
GLM5_PP_MULTI_SPEC_MAX_SLOTS=8 GLM5_SPEC_TREE=off GLM5_MIXED_PREFILL_ROWS=4096 GLM5_PP_ADAPTIVE_CHUNK=1 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,gpu_cache=2048,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph" \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./glm5-serve.sh start

# 档位 C（PP2×TP4 + 2M ColdLatentTier 极限超长并发档：4x500K / 2.1M 多子代理零告警稳态）：
TOPOLOGY=pp2 BOUNDARY=23 MAX_MODEL_LEN=550000 GLM5_HIERARCHICAL_TP8=0 \
SERVED_MODEL_NAME=GLM-5.3-Flash-PP2TP4-DFlash2 GLM5_PP_MULTI_SPEC_MAX_SLOTS=8 GLM5_SPEC_TREE=off \
GLM5_MIXED_PREFILL_ROWS=4096 GLM5_PP_ADAPTIVE_CHUNK=1 \
GLM5_ACTIVE_HOT_KV_TOKENS=32768 GLM5_ACTIVE_COLD_RAM_MIB=16384 GLM5_ACTIVE_MAX_HOT_SEQS=8 \
GLM5_COLD_PREFILL_SUBTILE=256 GLM5_COLD_STAGE_DMA=1 \
GLM5_NEXT="kv=i8g64,load=direct,decode=graph,handoff=sliced,chunk=4096,chunk_shared=4096,kv_tokens=2097152,headroom=1536,gpu_cache=0,ram_cache=auto,prompt_ids=replicated,reserve=4096,grow=on,state_reuse=on,rows=fast,moe_prefill=fused,kda_step=pinned,dense_w8=head,index_decode=sharded,pld=auto,kda_state=leapquant,kda_ckpt=r4i8,probe=off,drafter=/path/to/GLM-5.3-Flash-DFlash2,spec_k=7,drafter_exec=graph" \
MISTRALRS_ENGINE_STALL_REPORT_S=120 MISTRALRS_ENGINE_STALL_STOP_S=600 \
./glm5-serve.sh start

./glm5-serve.sh status --deep    # 0 健康；--deep 会真发一个 4 token 的请求
./glm5-serve.sh stop             # 整组停；DRAIN_S=60 ./glm5-serve.sh stop 先等在途请求
```

| 命令 | 做什么 | 退出码 |
| --- | --- | --- |
| `start [serve 参数]` | 后台启动，等就绪 | 0 就绪；2 配置错；3 忙（已在跑、卡被锁、卡不空闲）；4 超时没就绪；其他 = 先退出的阶段的退出码 |
| `run [serve 参数]` | 同上但在前台，Ctrl-C 或 TERM 整组停 | 0 被要求停；70 = 一个 rank 出错、整组 fail-stop |
| `status [--deep]` | 进程数、`/health`、KV 池、显存 | 0 健康；1 没在跑；2 还在启动；3 在跑但不健康（含启动器没了、rank 还在） |
| `stop` | TERM 启动器，它停掉 8 个 rank、清 `/dev/shm`、放锁；启动器已死时直接清理残留 rank | 0 停干净；1 还有进程 |
| `cmd [serve 参数]` | 只打印两条阶段命令和环境 | 0 |

## 2. 安装与配置

把 `glm5-serve.sh`、`glm_chat_template.py`、`glm_no_thp.py` 放到同一目录，`cp glm5-serve.env.example glm5-serve.env` 后改成真实值。配置文件是纯 `KEY=VALUE` 行（不加引号）：命令行/Shell 中已导出的环境变量优先于文件，文件内靠后的同名行会覆盖靠前的行（可直接取消注释文件底部的档位 B/C）。

> 中国大陆网络下载 GitHub Release 预编译二进制时，可在发布链接前加加速前缀 `https://gh-proxy.com/<release-url>`（例如 `curl -L -o mistralrs https://gh-proxy.com/https://github.com/...`）。

| 旋钮 | 默认 | 含义 |
| --- | --- | --- |
| `BIN`、`MODEL_DIR` | 必填 | `mistralrs` 二进制；模型目录（只读，不会被改） |
| `LISTEN_HOST`、`LISTEN_PORT` | 127.0.0.1、8196 | 监听地址；对外开放是运维者的决定 |
| `GPUS_STAGE0`、`GPUS_STAGE1` | 0,1,2,3、4,5,6,7 | 每个阶段必须在同一个 NVLink 岛上 |
| `BOUNDARY` | 23 | PP2 两阶段切分层号；设 `24` 或 `25` 可均衡 Stage 0/1 显存（**切勿降到 `21`/`22`**，Stage 1 含更多 MLA 层与 lm_head/DFlash2，会直接打满 Stage 1 显存） |
| `GLM5_NEXT` | 空（引擎默认） | `--glm5-next` 的值，见下表 |
| `MAX_MODEL_LEN`、`MAX_SEQS` | 262400、8 | 单序列最大长度（提示 + 输出）；同时在跑的序列数。只测过这两个值 |
| `MISTRALRS_VOTE_MIN_TIMEOUT_S` | 30 | PP2 跨阶段 `vote_min` 等待超时秒数（最小 `5`）；高负载或慢速主机可适当调大（如 `60`–`120`） |
| `LOG_DIR`、`LOG_KEEP` | 脚本目录下 `logs`、5 | 日志目录；保留最近几次运行的旧日志 |
| `STARTUP_TIMEOUT` | 1800 | 多少秒没就绪就整组停并返回 4；0 = 不限 |
| `STOP_GRACE`、`DRAIN_S` | 20、0 | TERM 后多少秒补 KILL；`stop` 前最多等在途请求多少秒 |
| `LOCK_DIR` | 空 | 设了就按升序持有 `gpuN` 锁直到所有 rank 退出，和机器上其他任务互斥 |
| `GPU_IDLE_MIB` | 500 | 启动前任何一张卡已用显存超过它就拒绝；0 = 不查 |
| `CPU_LIST`、`NICE`、`LIB_DIRS` | 空 | 可选绑核列表（例如 `0-31`）、进程优先级与额外动态库目录 |
| `THP` | off | off = 引擎进程不用透明大页（`glm_no_thp.py`，对所有 rank 生效）；keep = 不管。别改成 keep，原因见第 5 节 |
| `CHAT_TEMPLATE` | auto | auto = 自动改写模型的聊天模板并用 `-j` 传入；也可给现成文件或 `none` |

`--glm5-next`（逗号分隔的 `key=value`）：

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `kv` | i8g64 | KV 格式，`i8g64` 或 `f16` |
| `kv_tokens` | auto | KV 池位置数；auto = 启动时按空闲显存算，各 rank 和两个阶段取最小 |
| `headroom` | 2560 | 算池时每张卡留出的 MiB |
| `chunk`、`chunk_shared` | 4096、1024 | 预填块行数；有别的序列在解码时用小块，解码流的停顿更短，预填更慢 |
| `depth`、`handoff`、`head`、`decode` | 2、sliced、auto、graph | 阶段间信箱深度、交接方式、输出头、解码图；一般不动 |
| `gpu_cache`、`ram_cache` | auto、4096 | 前缀缓存的显存层（auto 或 MiB）和主机内存层（每个 rank 的 MiB）；0 = 关闭那一层。显存层放不下的块降级到主机内存，命中时成批传回 |
| `prompt_ids` | replicated | 提示词只在第一个 rank 分词，token 下发给其余 rank；`local` = 每个 rank 自己分词 |
| `load` | direct | 权重加载器；`reference` 是较慢的对照路径 |

**启动前先看主机负载。** 加载期间 8 个 rank 各占满一个核，并把约 182 GB 的模型文件读进页缓存，若主机上同时跑着其他服务会竞争页缓存与磁盘 I/O。建议在主机空闲时启动；使用 `load=direct` 且 `THP=off` 时，冷盘直读约 73 秒、暖页缓存约 51 秒就绪。

## 3. 就绪、健康、日志

- 就绪 = `/health` 返回 200 **并且** 一个 4 token 的 `/v1/completions` 请求被答复（走完两个阶段）。`start` 只在这之后返回 0。
- `/health` 在阶段 0 的进程活着时返回 200；导出了 `MISTRALRS_ENGINE_STALL_REPORT_S`（秒）时，引擎停在同一步超过这个时间它返回 503，`MISTRALRS_ENGINE_STALL_STOP_S` 到时整组以 70 退出。两个变量都不设时它只说明阶段 0 的进程在。任何一个 rank 死掉，8 个进程会在几秒内全部退出（fail-stop，退出码 70），`/health` 随之消失，所以它等价于"整组还在"。想确认真能出 token，用 `status --deep`。
- `LOG_DIR` 里：`launcher.log`（启动器，含 READY 行和退出原因）、`stage0.log` 和 `stage1.log`（两个阶段的主进程；`stage0.log` 有每个请求的访问日志）、`workers-0/` 和 `workers-1/`（其余 rank）、`glm5-serve.state`（在跑时）、`glm5-serve.last`（上次运行的会话、结束时间、退出码）、`old/<时间>/`（之前几次运行）。
- 加 `RUST_LOG=warn,mistralrs_core=info,mistralrs_cli=info,glm5_ids=debug` 会逐 token 记录 id，只在对照测试时用。

## 4. 容量与请求行为

| 情况 | 行为 |
| --- | --- |
| KV 池 | 两个阶段和各 rank 取最小，每位置阶段 0 用 3552 B；2026-11-12 的运行里是 1,699,803 个位置（更早的构建约 96 万）；`status` 会打印实际值 |
| 每个请求预留 | `reserve=4096`（默认按提示长度 + 4K 起步，`grow=on` 按需在线翻倍扩容，`state_reuse=on` 温池复用）；无需再强制按 `MAX_MODEL_LEN` 一次性占死整块池 |
| 提示比池或 `MAX_MODEL_LEN` 大 | HTTP 400，不影响别的请求 |
| 池满，占着的都在解码或预填 | 0.0.7 起优先驱逐空闲前缀块到 `ram_cache`，仍不足时按确定性 `Reverse(seq_id)` 顺序将低优先级活跃槽位双阶段锁步休眠换出到主机内存（`SwappedSlot`），待显存释放后无损换回继续生成，不再直接返回 HTTP 500 retry |
| 并发 | 0.0.6 发布包（2026-11-12，各 1K 提示、256 token，一次运行）：1 路 11.92 ms/步，4 路每流 14.38 ms/步、合计 273 tok/s，4 路与单流输出相同。2 路和 8 路没有在这个二进制上测；更早的构建是每个序列一次 batch 1 前向，1 路 12.0、2 路 17.9、4 路 29.8、8 路 53.5 ms/步 |
| 长提示 | 冷提示词首 token（2026-11-12，前缀缓存关，各跑一次）：16K 2.9 s、32K 5.0 s、64K 9.6 s、128K 19.1 s、256K 39.3 s；同一提示词再次请求命中前缀缓存：0.06 到 0.58 s；只有开头一段相同的提示词按命中的长度省掉预填。预填期间别的解码流变慢：4 路各 600 token 的流在一个 64K 提示词预填时每 token 中位数约 0.19 s |
| 客户端断开 | 在预填块之间生效，约 1 s 内让出 |
| 聊天模板 | 模型的模板总是以 `<think>` 结尾（先出思考内容），`reasoning_effort` 可传 low 等；`enable_thinking` 被模板忽略 |
| 图片 | 支持 OpenAI `image_url` 图片输入（阶段 0 按 TP4 切分加载 `model.visual.*`，阶段 1 不占视觉显存，前缀缓存按图像哈希加盐隔离）；不支持视频 |

## 5. 出故障时

| 现象 | 处理 |
| --- | --- |
| `start` 返回 3 | 看提示：已在跑（先 `stop`）、某张卡的锁被别的任务拿着、或卡上有别人的显存 |
| `start` 返回 4 | `STARTUP_TIMEOUT` 内没就绪，已整组停；看 `stage0.log`、`stage1.log` 末尾。冷页缓存首次加载约 17 分钟 |
| 加载极慢：每张卡显存每分钟只涨几百 MiB，rank 进程几乎全是 sys 时间 | 透明大页的直接内存压缩在空转（`/proc/vmstat` 里 `compact_stall` 和 `compact_fail` 同步猛涨）。主机空闲内存碎片化时就会这样，2026-11-11 实测一次加载从 5 分钟变成预计 45 分钟以上。启动器默认 `THP=off` 就是为了避开它；确认没被改成 keep |
| 服务自己没了，`status` 说上次退出码 70 | 某个 rank 出错（常见是显存不足）后整组 fail-stop；`launcher.log` 末尾有摘出的 ERROR 行。显存已释放，可以直接再 `start`。启动器不自动重启 |
| `status` 返回 3，说启动器没了但 rank 还在 | 启动器被 KILL 了；`stop` 会按会话名清掉残留 rank 和 `/dev/shm` 文件 |
| 很多 HTTP 500 retry | 多个大提示同时到、池不够；减并发、带 `max_tokens`，或调小 `headroom`（先看显存峰值） |
| 停不掉 | `stop` 在 `STOP_GRACE` 秒后对剩下的 rank 发 KILL，再最多等 120 秒让驱动释放显存（主机忙时一个 rank 退出要几十秒，期间它的命令行已空但卡还占着）；仍返回 1 时看 `nvidia-smi` |

不要用 `pkill -f mistralrs` 之类按名字杀进程：若主机上还有其他推理实例会误杀。`stop` 只动自己会话（命令行里带 `@会话名`）的进程。

## 6. 已知限制与未包含项

- 不自动重启（`scripts/v100/start.sh` 有 `RESTART`，这里未包含，可交由 systemd 或外部守护接管）。
- 没有引擎侧的"停止接新请求"：`DRAIN_S` 只是等在途请求数归零，期间新来的请求仍会被接。
- 池满且 `ram_cache` 空间也耗尽时才退回排队/拒绝；正常配置下超额并发请求会自动休眠到主机内存等待恢复。
- 每个新序列的头两个解码步要重新捕获图（约 50 到 125 ms）。
- 引擎通用的前缀缓存保持关闭（`--prefix-cache-n 0`）；跨请求的前缀复用由模型自己的两层缓存完成（`gpu_cache`、`ram_cache`，见第 2 节）。
