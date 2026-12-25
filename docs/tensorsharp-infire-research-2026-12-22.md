# TensorSharp 与 Infire 调研快照（2026-12-22）

**文档状态：初步资料留存，不是最终结论，也不是路线图或批准。**

- **快照日期：** 2026-12-22。
- **当前状态：** ZCode 其他会话的并行改动仍在进行中；所有者已明确暂缓新的分析、建议和最终结论，待相关 ZCode 会话完成后再评估。本文件只保存原报告的调研材料、历史候选顺序和验证设想，不对 ZCode 改动做任何结果判断，也不构成对任何方向的批准。
- **观察快照：** 原始本地脏工作区：`kestrel-core` `a8c7e31`、`kestrel-model-glimmer` `3bf087b`、`kestrel-model-qwen4` `b88d6b9`、`kestrel-backend-nvidia` `3522ba1`，并含当时尚未提交的待办改动（当时只读观察到核心及多个兄弟仓均有未提交修改）。本文件的行号、代码现状与历史数据均固定在这个快照附近；后续 ZCode 改动未读取、未在本文中验证。

**证据标签：** `【事实】` 可从公开链接、元数据或版本核验；`【上游自报】` TensorSharp 或 Cloudflare/Infire 的自测、自述与文档，未独立复现；`【Kestrel 历史数据】` 快照前本地文档中的实测，配置口径有限制；`【本地观察】` 2026-12-22 快照前后只读观察到的代码或文档状态，可能已被 ZCode 改动；`【假设】` 未验证的推断；`【未验证】` 尚无证据。

## 1. 微信原文与 TensorSharp 项目身份

【事实】原文为 oldpan博客 2026-12-22 19:43 发布的《单卡 A5000 跑 30B Glimmer，113.9 tok/s》（[微信原文](https://mp.weixin.qq.com/s/Z5mW_TlvRKAOWzEcVLbr2w)）。页面作者字段为空，未单独署名；正文称“TensorSharp 作者实测”。普通抓取首次触发环境验证，随后用同一公开短链的普通 GET 取得公开 HTML 元数据，并与公众号内嵌链接、GitHub/HF 公共 API 交叉确认；未登录、未处理验证码。

【事实】核心项目是 **TensorSharp**，不是模型项目，也不是论文：[仓库](https://github.com/zhongkaifu/TensorSharp)，README 署名作者 Zhongkai Fu，BSD-3-Clause，C#/.NET 11 本地推理引擎，支持 GGUF 与部分 Safetensors，提供 CLI/HTTP/AgentHost 等。文章是 oldpan博客 对 TensorSharp 自测 Muse-Glimmer 1.5 30B INT4 对比 Meta 官方 muse-inference 与 llama.cpp 的转述。

- 原文指向的对照文档固定在提交 `275943dcdbf64aa0bc055f46a34abca7eabe871b`（2026-12-21T17:43:58Z）：[docs/perf/muse-glimmer-1.5-comparison.md](https://github.com/zhongkaifu/TensorSharp/blob/275943dcdbf64aa0bc055f46a34abca7eabe871b/docs/perf/muse-glimmer-1.5-comparison.md)。
- 该工作经 PR #520 合并入 `main`（合并提交 `117c6cdeecd58d2aea149b7f4b18d49724bcc9e4`，2026-12-21T20:39:33Z）；抓取时 `main` HEAD 为 `32fbb6b6fcf2709db89c1c089b982fb017df9327`（2026-12-22T03:31:36Z）。最新发行 tag `v2026.12.09`（2026-12-09）早于该工作，因此文中数据属于 `main`/feature 分支源码，不属于该发行包。
- 对应的 Muse-Glimmer 模型卡：[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)（sha `916bf4e6737f6e99751310a7d4c569f21da516aa`），列出 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`、`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`、`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`。官方对照引擎为 [meta-models/muse-inference](https://github.com/meta-models/muse-inference/tree/v0.1.0rc7)，存在 tag `v0.1.0rc7`（commit `0cad95b10701044ebd21a02d49736fc519d7fbbc`）。补充文档：[docs/models/muse-glimmer.md](https://github.com/zhongkaifu/TensorSharp/blob/275943dcdbf64aa0bc055f46a34abca7eabe871b/docs/models/muse-glimmer.md)；后续 PR #521 为可选的上下文后缀草稿：[PR #521](https://github.com/zhongkaifu/TensorSharp/pull/521)。未检索到 TensorSharp 的同行评审论文，权威技术材料即仓库文档与 README 提及的书籍。

## 2. 上游自报：TensorSharp 的机制与两平台结果

【上游自报】TensorSharp 用共享图运行时与执行器支持多模型/多后端（CPU/CUDA/Metal/Vulkan/GGML），并提供连续批处理、分页 Radix 前缀缓存、投机解码、多模态与 Agent 运行时。对照文档称多数改进位于共享图运行时与执行器，“none of it is code for this model”。以下均为作者自述/自测，未独立复现，也未逐行审计其内核源码：

- **共享图运行时与可捕获整步图：** DFlash 注入、draft block、verify 作为整图执行；CUDA 上额外捕获重放。固定张量地址、KV 用行索引写入、mask 按注意力类复用，只有几何或容量变化才重建。文档报告 DFlash 从逐算子回退改为入图、top-k 不再对全部 202,048 个 logits 排序、只回读很小的结果后，15 个草稿一块由 47ms 降到 15ms；并记录一次 Metal 异步竞态：未等 argmax 回读就取值导致草稿陈旧，输出仍正确但接受率骤降。
- **GGUF Q4_K 分组识别与整数张量核：** 识别 8 个子块共用一个 scale/offset 的 Q4_K 结构，把权重打包为每 256 值 135B（原 144B，约 6% 更小），以 INT8 激活乘 INT4 权重，在 Metal 4/CUDA 整数矩阵单元上计算；激活每 256 值一个 INT8 scale，权重与激活 scale 在 MMA 后以 FP32 施加。作者报告 M5 Pro 512-token prompt 393→780 tok/s；按 256 分组 scale 的 perplexity 8.758 对比按 token 的 8.841（其自测口径），分组求和未带来可测耗时增加。
- **按内核读取顺序打包权重：** 作者报告 M5 Pro 权重流式带宽 216→265 GB/s，verify 步 87→68ms；A5000 单 token 步 25.6→22.6ms。
- **GQA 共享 KV 读取：** 模型为 16 个查询头共享 1 个 KV 头；每 64 个查询只读一次 K/V，而旧 ggml-Metal 按查询头各读一次。作者报告 20K 上下文后的 verify 步 97→72ms（M5 Pro）。
- **自适应投机成本治理：** 用有/无投机的实测成本对比决定继续、暂停（park）与重试（probe），下游见第 4 节“每产出 token 的实测成本”。
- **测量与质量护栏：** 对照文档同时给出 teacher-forced perplexity、49 项脚本判分任务、近 tie 贪心翻转解释、分 lane 测试计数（15,910 / 15,894 / 17,589 通过及跳过数）和明确的未验证清单。

### 两平台结果与口径

【上游自报】2026-12-20 在 Apple M5 Pro（20 核 GPU、48GB、macOS 27.3）和 NVIDIA RTX A5000 24GB（Ampere、驱动 595.112.07、Xeon Gold 6342 约 7.65 核配额）测得，TensorSharp 为 `feature/muse-glimmer-1.5` 分支、ggml 1.3.0（`1b7fc2e96`，未改），muse-inference 0.1.0rc7（自有 ExecuTorch 权重），llama.cpp `6a72ead81`；同一 OpenAI chat API 客户端、greedy、512 token、3 次中位数、prompt 前置 nonce 防缓存；drafter 切片数 TensorSharp 15、muse-inference 7（Mac）/15（CUDA）、llama.cpp 7（Mac）/15（CUDA）。

| 指标（TensorSharp / muse-inference / llama.cpp） | Apple M5 Pro（Metal） | RTX A5000 24GB（CUDA） |
|---|---|---|
| 单路 decode（tok/s） | 44.6 / 37.9 / 31.0 | 113.9 / 84.9 / 87.8 |
| 约 4.8K 输入 prefill（tok/s） | 4,856 输入：685 / 669 / 360 | 4,845 输入：2,121 / 1,975 / 1,104 |
| 4 路并发总吞吐（tok/s） | 73.4 / 74.6 / 34.7 | 215.2 / 172.5 / 105.4 |
| 20K 上下文后单路 decode（tok/s） | 34.1 / 28.8 / 23.0 | 91.9 / 61.8 / 68.9 |
| 加载后内存口径 | TensorSharp 加载 drafter 后 17.0 GB | 14,827 / 19,271 / 18,495 MiB（llama.cpp 为无 drafter、64K 上下文） |

【上游自报】关闭 drafter 后，各引擎在这些权重与两台机器上接近，受内存带宽限制；文档明确只覆盖两台机器与该 GGUF，不对 Blackwell 等其他 GPU、多卡、Windows 等外推，且 TensorSharp 的张量并行模式对这些权重仍保留 ggml 的 Q4_K 乘积、未从该工作获益。**这些数字不能外推到 Kestrel 的 RTX 5060 Ti 16 GiB / NVFP4 路径。**

### Kestrel 历史数据与口径提醒

【Kestrel 历史数据】原报告引用了当时 `kestrel-core/docs/progress.md` 的 Qwen4 `review1.request` 记录：非投机 64.52 tok/s 对比 DFlash 30.30 tok/s。**该对比仅作历史参考，存在可比性限制：** 两次运行的配置不同（非投机与强制 DFlash、reserve/prefix 等参数不同）、记录于当时带未提交改动的本地快照、并非面向最终代码的受控 A/B；它不能作为 ZCode 之后状态的结论，也不能直接与 TensorSharp 的数字对比。`kestrel-core/docs/glimmer-performance.md` 中 2026-12-21 RTX 5060 Ti 16 GiB 的 Glimmer 历史记录也显示 DFlash 随提示类型差异明显（该页含 `promptLookupTokens` 等配置差异），同样只作历史参考。

## 3. Infire 上游资料与早期本地观察

【上游公开】Cloudflare 将 Infire 定位为开源 Rust/CUDA 研究参考：[Open-sourcing Infire](https://blog.cloudflare.com/open-sourcing-infire/) 与 [Cloudflare's most efficient AI inference engine](https://blog.cloudflare.com/cloudflares-most-efficient-ai-inference-engine/)；本轮以提交 `eab00796fc483c44d02a6d22a938896f872643e2` 的 [infire-server/src/batcher.rs](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs) 为引用位置。

- 每个调度步先调度活跃 decode，再用空闲容量填入预填充分块；相关调度区间：[batcher.rs L1075-L1255](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs#L1075-L1255)。另有有界准入通道与跳过已关闭接收方（同一文件）。
- 可选的单卡 `PageBudget` 与 RAII 租约：[L28-L79](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs#L28-L79)、[L337-L352](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs#L337-L352)、[L739-L761](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs#L739-L761)；在取消、错误与完成时释放租约。不要盲目为每个请求预留整个 `max_tokens`。
- mock executor 给 generation 与 sampled row 打标签，用于发现跨请求/陈旧 token、队列顺序与租约泄漏：[L2723-L2831](https://github.com/cloudflareresearch/infire/blob/eab00796fc483c44d02a6d22a938896f872643e2/infire-server/src/batcher.rs#L2723-L2831)。

【本地观察·历史】以下是另一项调研在 2026-12-22 附近本地快照中观察到的 Kestrel 情况（本轮未重新读取正在变化的代码，须在 ZCode 完成后复核）：

- `kestrel-core/crates/kestrel-serve/src/worker.rs:99-140,245-294` 与 `kestrel-core/crates/kestrel-engine/src/engine.rs:251-329,393-460`：当时会把一个 batch 跑到完成；按请求分块预填充并不代表请求之间交错执行。
- `kestrel-core/crates/kestrel-serve/src/scheduler.rs:110-124,284-307`：当时使用较粗的 KV 水位线。
- `append_slots` 的错误当时可能传播到整个 batch。
- `kestrel-core/crates/kestrel-serve/src/lib.rs:178-181,217` 与 worker 当时忽略断开连接的请求，并使用无界队列。

【保留边界】继续保留现有前缀复用、分层存储与 v1.0 C ABI 隔离；避免照搬多节点 PD、Hopper 专用 JIT、从零无界重放或固定旋钮。

## 4. 关键机制释义（便于后续复核，不是新结论）

1. **每产出 token 的实测成本与投机暂停/重试：** 成本按总耗时除以总交付 token 计算（ms per emitted token = total elapsed ÷ total delivered tokens）；比较“有投机/无投机”时用总时间与总 token 的比值之和（`sum(t)/sum(tokens)`），避免“每步速率均值”让完全被拒绝的一步与产出很多 token 的一步权重相同。TensorSharp 文档描述的做法是：每轮探测丢弃首个样本以吸收冷建图，裁掉最差投机样本，设 `SpecWinMargin=1.15`，亏损时暂停投机（park），随后按 32→256 步退避重试（probe）并在每请求重置判断；默认 `confMin=0.35`。PR #521 还加入可选的上下文后缀草稿。上述常数属于 TensorSharp 自测调参。Kestrel 快照里 Qwen4 的 `DraftCumAdapt` 只按接受置信度缩短 draft window 长度，不比较实际墙钟成本、也不会完全停用投机；静态自动关闭只看 offload 比例；Glimmer 侧未见对应窗口自适应。
2. **DFlash2 草稿/验证的图资格与主机回读：** TensorSharp 把 drafter 与 verify 放入可捕获图并只回传小结果；其 Metal 异步竞态说明读取设备结果前必须同步。Kestrel 快照中已有 decode graph、`GraphPolicy` 失败回退、`GraphCache`、prevalidated flags、寄存器 top-k 与分组 draft attention；但 Glimmer 的 `decode_graph_eligible` 要求 `tap_layers.is_none()` 且全部 MLP 常驻（`kestrel-model-glimmer/src/model.rs:419-428`），spec 路径仅在 `all_logits && draft.is_none() && query_len==1` 时走图（`src/engine/spec.rs:155-163`），DFlash e2e 断言捕获/重放计数为 0（`tests/glimmer_dflash2_e2e.rs:119-120`）；Qwen4 图测试文档明确将 DFlash2 speculative verify 排除在捕获计数外（`tests/qwen4_decode_graph_e2e.rs:3-7`）。DFlash 运行时每轮把 selector 输出 `copy_d2h` 回主机（`kestrel-core/crates/kestrel-dflash2/src/runtime/forward.rs:562-595`），另有 `vocab_context.rs:290`、`rope.rs:73`、`runtime/mod.rs:424` 等处同步；当时 `progress.md` 还记录过目标路径约 80 次/轮主机校验同步。图覆盖需要固定几何与张量地址、几何/工作区增长失效与 eager 回退，并在任何 D2H 回读前保证流同步。
3. **16:1 GQA 共享读取：** Glimmer 几何为 52 层、32 查询头/2 KV 头/head_dim 128（`kestrel-model-glimmer/src/config/tests.rs:20-22`）。快照中 QSA decode（`progress.md` Wave1 记录）与 DFlash2 draft attention（`kernels_dflash2.cu:90-117`，按 2 头切片共享）已覆盖 GQA 共享；但 Glimmer 通用注意力与 W4 KV 注意力仍按 `(token, q_head)` 分配 block，逐查询头读该 KV head 的行（`kernels_glimmer_attn.cu:101-106,135`；`glimmer_attention_w4.cuh:35-56`），通用 paged decode 同样是“one block per (token, q_head)”（`kernels_attention.cu:249-268`）。TensorSharp 报告 16:1 下按 64 查询共享读取使 M5 Pro 20K 上下文 verify 步 97→72ms。Kestrel 当时的 Glimmer 诊断显示 MLP 占约 61%，滑窗注意力 3.75%、attention output 7.20%；1M 同步 profile 中 13 轮验证的完整+滑窗注意力 3.90s，与 MLP 上传 3.82s、草稿提议 1.96s 同量级（同步计时会放大阶段值）。因此收益依赖 MLP 是否常驻、上下文长度与验证行数，且需要目标卡微基准确认。
4. **Q4_K 打包与 NVFP4 的区别：** TensorSharp 的 135B/256 权重打包、INT8×INT4 整数张量核与按 256 分组激活 scale，建立在其 GGUF Q4_K 文件（8 子块共用 scale/offset）以及 Metal 4/Ampere 整数核上。Kestrel 的 Glimmer 本地检查点是官方 NVFP4（每 16 值 E4M3 scale + 全局 scale 的形态，约 144B/256 量级），不是 Q4_K GGUF；Kestrel 的 canonical W4Group32 是每 32 列一个 f16 scale，并已有针对 canonical BLOCK_SCALED W4、BF16、sm_90+（`m>=64, n>=128, k>=1024`、无 bias）的 W4A8-INT8 prefill GEMM（`kernels_quant.cu:681-687,2277+,2811-2818`；预量化路径还要求 `n>=2048,k>=1024`，`ops_gemm.cpp:92-116`），NVFP4 有 sm_120a FP4 MMA 路径（`kernels_fp4.cu`/`nvfp4_mma.cuh`）。`prepare_weight` 在快照中对 BLOCK_SCALED/native/NVFP4 基本原样拷贝载荷，未做插件私有 tile/K 顺序重排（`runtime.cpp:1289-1300,1374-1385,1520-1531`）；native Q4_K 走逐元素标量解码（`native_quant.cuh:623-642`，Qwen4 GGUF 路径见 `weight_prep.rs:17-40`），没有 Q4_K 的 INT8×INT4 整数核路径。Glimmer 的权重检测遇到 GGUF 返回 `None`（`weights/quant.rs:77`）。因此 Q4_K 专用打包与实测数字不能直接套到 NVFP4 或 RTX 5060 Ti 16 GiB。
5. **快照中已经存在的技术（避免当成新借鉴重复提出）：** canonical W4Group32 的每 32 值激活分组与 sm_90+ W4A8-INT8；NVFP4 的 sm_120a FP4 MMA；QSA decode 与 DFlash2 draft attention 的 GQA 共享；DFlash2 寄存器 top-k（快照 `progress.md` 报告 2386→61µs）与 draft attention（954→49µs）优化；prevalidated flags；回滚 shadow 缩小；Glimmer/Qwen4 decode graph 与 `GraphCache`；Glimmer 贪心 prompt lookup；Qwen4 `DraftCumAdapt`；Qwen4 中的 “ngram” 是 PLE 的 ngram embedding，不是投机后缀草稿。

## 5. 历史候选顺序、取舍与验证设想（初步，非路线图）

> **重要说明：** 下表是原报告在 2026-12-22 快照下形成的候选顺序，冻结保存于此，**不是路线图、不是批准、不是最终结论**。所有取舍与验证设想均未在 ZCode 完成后重测，排名必须在第 7 节清单完成后才能修订。

| 原候选排序（历史） | 方向 | 当时记录的取舍/边界 |
|---|---|---|
| P0 | 自适应投机（按每产出 token 总耗时对比；暂停与重试） | 改动局部、可直接利用现有 spec stats；代价是主机计时/探针开销，需避免在捕获图内阻塞计时、明确多序列归属，输出和采样语义不能变；不要照搬 TensorSharp 阈值。 |
| P0 | 每请求 KV 隔离 | 参考 Infire 的可选单卡 `PageBudget` 与 RAII 租约；不要盲目预留全部 `max_tokens`；取消、错误、完成时都要释放；保留现有前缀复用、分层与 ABI，不与粗 KV 水位线混用。 |
| P0 | 有界队列与取消 | 参考有界准入通道、跳过关闭的接收方；当时 worker 为无界队列且忽略断连，`append_slots` 错误可能扩散；需权衡背压/拒绝与取消清理，保证错误不污染同批其他请求。 |
| P1 | DFlash2 草稿/验证入捕获图与同步收紧 | 收益需靠目标卡实测；代价包括固定几何/缓冲区、图缓存上限与淘汰、前缀/回滚/stop/thinking budget/工作区增长的失效与 eager 回退、额外显存；Glimmer 目前 tap 捕获或非全常驻 MLP 就不入图，Qwen4 verify 被排除；已有 top-k/attention 优化不重复做。 |
| P1 | 迭代批处理/分块预填充交错 | Infire 每步先活跃 decode 再填预填充块；当时 Kestrel 是一个 batch 跑到完成，分块预填充不等于交错；需权衡 TTFT、p95 每 token 延迟与吞吐、KV 约束；保留现有前缀复用/分层/ABI。 |
| P1 | 并发正确性 | 参考 mock executor 给 generation 与 sampled row 打标签，覆盖跨请求/陈旧 token、队列顺序、租约泄漏；同时覆盖取消/错误/完成路径。 |
| P2 | GQA 共享读取 | 仅 Glimmer 通用/W4 与通用 paged decode 未共享（QSA/DFlash2 已有）；收益受 MLP 是否流式、上下文和 verify 行数限制；代价是内核改写、共享内存/寄存器占用、归约顺序变化带来的近 tie 差异。 |
| P2 | 后端私有权重布局/打包 | ABI 的 `prepare_weight` 已允许插件私有布局（`kestrel_backend_v1.h:386`）；仅在明确服务 native Q4_K 或微基准证明权重流受限时考虑；代价是加载期重排时间/临时显存、私有布局版本化与失效、conformance 维护；不要改 canonical ABI 格式，也不要把 Q4_K 数字套到 NVFP4。 |

### 原报告保留的验证设想（未执行，无新测量）

- **单路投机对比：** 用可比较配置（同卡、同权重、同上下文/并发/测量边界）对比直接解码、始终开启 DFlash2、按每产出 token 成本自适应的三种路径。工作负载包含真实代码与工具调用、散文和长上下文；检查输出一致性（贪心逐 token、固定种子采样）、吞吐、TTFT、峰值显存，并按“总耗时 ÷ 总交付 token”报告成本，确认暂停/重试与退避行为不会破坏前缀/KV/草稿状态。
- **双会话交错与取消：** 两个会话并发，其中一个长 decode 期间另一个短工具结果到达；在受限 KV 下测量队列等待、TTFT、p95 每 token 延迟、取消与输出正确性。用带标签 mock executor 检查跨请求/陈旧 token、队列顺序、租约泄漏；验证有界队列、断连跳过、取消后租约释放，以及 `append_slots` 等错误不蔓延整批。
- **DFlash2 图实验：** 固定 block/verify 行数/上下文几何，对比 eager 与捕获草稿/验证子图；指标为轮延迟 p50/p95、decode tok/s、每轮主机同步次数与 D2H 字节、capture/replay 次数、accepted/proposed、额外峰值显存与捕获耗时。护栏包括输出与 eager/无投机基线一致、采样一致、几何/工作区增长失效回退、D2H 前同步，以及现有 Glimmer/Qwen4 DFlash 与 graph ABI 测试。
- **GQA 与权重打包微基准：** GQA 先在目标卡测 W4/通用 KV 的 1 token 与 verify 行的 kernel 时间、端到端占比、带宽与占用，并用 CPU 双精度 oracle 覆盖 GQA 比、窗口、环回绕与非连续页；权重打包只在 `prepare_weight` 私有布局上比较 canonical 与 tile 打包，若改舍入/整数路径须做最高精度 oracle、top-1/greedy 与 conformance 对照，微基准无明显收益则不进入端到端。

### 明确不照搬的项目

- 不把 TensorSharp 的 Q4_K 135B 打包/INT8×INT4 方案直接移植到 Kestrel 的 NVFP4/canonical W4；不把 M5 Pro/A5000 的 18%/34%、265 GB/s、14.5 GiB、8.758 perplexity 当 Kestrel 预期；不把其“before this work”行（不同输出文本）当同 token 速度比，不把容量/峰值不同口径混用。
- 不照搬 TensorSharp 的治理器常数（`SpecWinMargin=1.15`、`confMin=0.35`、32→256 退避）或后缀草稿策略；Glimmer 已有贪心 prompt lookup，Qwen4 的 ngram 是 PLE embedding。只借原则，参数用 Kestrel 数据标定。
- 不照搬其把模型语义内建进共享图执行器的整体架构，不把模型感知节点/私有格式放进 Kestrel 宿主或跨层合并；只借固定几何子图的捕获覆盖，并保留资格判断、回退与失效。
- 不照搬 Infire 的多节点 PD、Hopper 专用 JIT、从零无界重放或固定旋钮；不盲目给每请求预留全部 `max_tokens`；不破坏已有前缀复用、分层存储与 ABI 隔离。

## 6. 未验证项与限制

- 本轮没有进行任何新测量、构建、基准或测试；第 4、5 节中的所有 Kestrel 收益与取舍均为【假设】或【未验证】，须在 ZCode 完成后用最终代码、测试与目标硬件重测。
- 本文件不判断 ZCode 会话的改动结果；第 3 节的本地观察来自更早快照，行号与行为可能已变化。
- TensorSharp/Infire 的数字与机制来自其公开文档、博客与所引提交，未独立复现，也未逐行审计全部内核；其测试与限制仅代表上游口径。
- 本地工作树当时为脏状态（核心及多个兄弟仓含未提交修改），历史数据（如 Qwen4 review1 64.52 vs 30.30）存在配置和快照差异，不能直接作为最终结论或跨项目比较依据。

## 7. ZCode 改动完成后的复核清单（修订排名前必须完成）

- [ ] 确认相关 ZCode 会话已结束并冻结最终代码；核对 `kestrel-core`、serve/engine、模型包与后端插件的实际 diff，不沿用本快照行号或“当时如此”的表述。
- [ ] 复核投机路径：是否存在成本治理实现、成本是否按“总耗时 ÷ 总交付 token”的比值之和、是否丢弃首样本/裁最差、暂停与重试/退避与每请求重置是否完整、是否影响输出和采样、是否在捕获图内阻塞计时。
- [ ] 复核每请求 KV 隔离：`PageBudget`/租约是否有取消、错误、完成三条释放路径；是否避免盲留全部 `max_tokens`；前缀复用、分层存储与 ABI 是否保留。
- [ ] 复核队列与取消：是否真正有界、是否跳过关闭/断连接收方、`append_slots` 等错误是否局限到请求、取消后资源是否释放。
- [ ] 复核迭代批处理/分块预填充：是否真正实现活跃 decode 优先再填预填充分块的交错，而非仅按请求分块；用双会话（长 decode 中短工具结果到达）在受限 KV 下测队列、TTFT、p95 每 token 延迟、取消与正确输出。
- [ ] 复核 DFlash2 图：Glimmer 的 tap 捕获/全 MLP 常驻资格、Qwen4 verify 排除是否改变；逐轮主机 `copy_d2h` 与同步点位置；几何/前缀/回滚/工作区增长的失效与 eager 回退；图计数测试与 greedy/sampled 输出一致。
- [ ] 复核并发正确性：带 generation/row 标签的 mock executor 测试是否覆盖跨请求/陈旧 token、队列顺序、租约泄漏，并是否实际运行通过。
- [ ] 复核 GQA 现状：确认 QSA/DFlash2 已覆盖范围与 Glimmer 通用/W4 的差距，最终内核数值与目标卡微基准；不外推其他硬件/模型。
- [ ] 复核权重与量化现状：Glimmer 是否仍为 NVFP4、native Q4_K 是否成为目标、`prepare_weight` 是否真正重排、微基准是否有收益；不把 Q4_K 与 NVFP4 口径混用。
- [ ] 复核证据：最终树构建/lint/测试通过、跳过/忽略与未跑项；性能结论附设备、权重格式、上下文、并发和测量边界；历史 Qwen4 64.52 vs 30.30 与新测量是否同口径。
- [ ] 仅在以上复核完成后，才修订历史候选排序、给出新的建议或最终结论；此前本文件保持“初步资料留存”状态。
