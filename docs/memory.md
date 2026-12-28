# 分层推理与容量边界

目标是让显存容量影响数据驻留比例。先验证必要工作集能否放下，再决定缓存大小。8 GiB 和 24 GiB 均为验证输入。具体模型的最小显存取决于权重格式、固定状态、上下文、并发和后端工作区。

## Basalt 对照

对照 [jesdga95/basalt 的 386cf02](https://github.com/jesdga95/basalt/tree/386cf02cf7ce17528f81cfd29b584f56e5350847)，核对的是源码行为，未在同一硬件上测吞吐。

| 路径 | Basalt | 当前 Kestrel |
|---|---|---|
| 加载 | [Qwen4 缓存规划](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/models/qwen4exp/load/cache_size.cpp#L120-L193) 根据设备余量、预留、预填充和首轮开销求可用槽位 | 通用规划器核算常驻预算，Qwen4 按模型元数据估算状态、草稿、KV 和中转缓冲，再计算专家缓存上限。仍需测首次执行的真实峰值 |
| 专家 | [分层管理](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/core/expert_tier_ram.cpp#L476-L495) 按槽容量和预留求上限，[恢复流程](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/core/expert_tier_plan.cpp#L63-L115) 在拷贝完成后发布位置 | Qwen4 用有界显存池、LRU、主机预取和 CPU 计算。专家槽位和 KV 中转缓冲按批次共享设备预算。未实现跨卡专家迁移 |
| 文件 | [PLE 读取器](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/ngram/ple_reader.cpp#L182-L218) 区分内存表与按需文件读取 | Qwen4 的 PLE 支持内存及按偏移读取。专家使用内存或 experts.qpack。稀疏注意力的 KV 可经 RAM 页缓存读写 kv-pages.bin |
| 稠密层 | [Glimmer 分层规划](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/models/museglimmer/split.cpp) 按层划分多卡权重 | 通用稠密引擎可按解码层读取。Glimmer 可按层读取前馈矩阵，保留注意力、循环状态和 KV |

## 负责决策的层

1. 设备插件报告容量、可用字节和支持的类型。核心 [kestrel-plan](../crates/kestrel-plan/src/lib.rs) 优先取空闲显存，未报告时取总量，保留十分之一。按阶段扣除权重和固定开销。指定 KV 块数也要验证实际容量。没有容量信息的设备只能使用明确的块数或非驻留 KV 路径。
2. Qwen4 的 `engine/load_plan.rs` 根据检查点、状态槽、草稿和显式预留做一次加载决策。模型包处理设备与文件之间的选择。通用宿主无需知道模型家族。
3. `engine/placement.rs` 优先保留请求的 KV，在可卸载的专家字节范围内二分求可行上限。零专家缓存仍然放不下时，只有已启用 QSA 的路径才可分层 KV。再次计算时计入 K/V 读写、选择索引和块表中转空间。设备仍放不下时返回容量错误，保持请求长度和并发不变。
4. 实际专家池按槽向下取整。分层 KV 按 4 KiB 页保存，按查询子批次取回。配置文件目录才会使用磁盘。无目录时 KV 稀疏后备和专家都可能占用大量主存，页缓存上限不限制整个进程。独立实例必须使用独立的可写缓存目录。

## 主存和磁盘配额

宿主 [PackageEngine](../crates/kestrel-engine/src/package.rs) 通过 [tier_budget](../crates/kestrel-engine/src/tier_budget.rs) 对同一进程内的活动模型实例统一记账。进程上限由 `KESTREL_TIER_RAM_MB`、`KESTREL_TIER_SSD_MB` 指定。模型实例申请的上限是 `tierRamMb`、`tierSsdMb`，单位均为 MiB。两笔申请一起成功或一起失败。创建失败或引擎销毁后归还配额。

- 未设进程上限时，只执行显式的实例限制。设置了进程上限而省略实例申请时，该实例申请该项全部额度。多实例请分别指定份额。0 表示该项没有可用空间。
- Qwen4 按实际专家打包布局、KV 页数和文件页缓存联合计算。显式文件路径优先。有 `tierStoreDir` 且主存不足时，依次尝试专家文件、KV 文件、两者落盘。无可行组合时在创建数据文件前失败。
- Mistral5 将前缀缓存和内存专家包相加，指定 `expertStoreDir` 后把专家包计入 SSD。Glimmer 先扣除前缀缓存额度，再扣除需要放入主存的词嵌入，余额按整层保存 NVFP4 前馈矩阵和缩放数据。显式设置零时逐层读取检查点。没有进程和实例上限时，Glimmer 模型包使用 Linux 可用内存与 cgroup v2 各级剩余额度最小值的三分之一作为预算，无法估算时关闭自动缓存。
- 配额覆盖上述活动数据的逻辑大小。模型原文件、转换临时缓冲、操作系统页缓存、文件系统开销、遗留文件和其他进程不计入。仍要保证目录可写和实际磁盘空间充足。实例销毁不会删除复用文件。旧模型包不认识预算选项会拒绝加载。

以下为小模型的选项示例，目录由调用方为单个实例提供。大模型需要按实际几何设定额度。

```bash
--model-option denseQuant=w8 --model-option expertQuant=w4 \
--model-option expertVramMb=0 --model-option kvTierRamMb=1 \
--model-option tierRamMb=1 --model-option tierSsdMb=68 \
--model-option tierStoreDir="$CACHE"
```

## 执行阶段的显存调度

Qwen4 同时开启专家卸载和分层 KV，且初始槽位受显存约束时，将专家池和 KV 中转区的预算合并。每次前向用当前 token 数、选择宽度和查询分块计算中转需求，剩余部分按完整专家槽向下取整，遵守专家缓存显式上限。槽数变化时先同步设备，再回收中转区和旧池，清除槽映射，重新建池。切换有同步和重新上传成本。槽数未变时复用已有池。显式零槽保持 CPU 执行。

通用稠密引擎按计算精度估算矩阵大小。全量常驻超限时，尝试每阶段仅保留一层权重，嵌入、输出、旋转位置表和各层 KV 另计。通过 `--model-option streamLayers=true` 强制验证此路径。Glimmer 用 `--model-option streamMlp=true` 强制逐层准备前馈矩阵。

Glimmer 默认从末层开始逐步减少常驻 MLP，直到满足显存预算。每次计算都保留最大流式层的临时占用、文本前向工作区、KV 与用户预留。当前两个后端把普通稠密矩阵展开到 FP32，规划按该宽度计入，NVFP4 矩阵保留原生布局。只要需要流式上传，就禁用依赖固定设备地址的解码图。

Glimmer 按完整文本路径估算显存占用。容量紧张且有主存额度时，NVFP4 词嵌入仅搬运所需行，DFlash2 每轮使用锚点和掩码两行。草稿投影保持 NVFP4，其他稠密投影与选择器码表一同选择原精度、W8 或 W4。未强制流式、设备报告余量且所有非驻留 MLP 都有主存副本时，文本阶段释放视觉塔，按实际余量保留前向工作区后提升整层。提升后再次读取设备余量，必要时逐层退回主存，确保预留空间与最大流式层能同时容纳。切换前同步流并使旧图失效。图像编码完成后释放视觉塔并恢复文本层。预算内的主存副本持续保留，便于下一次切换。详见[单卡分段实测](glimmer-performance.md)。

逐层读取会反复访问检查点和转换权重。文件在整个运行期必须保持可读且内容不变。每层完成后同步释放临时权重，因此应分别测量延迟和峰值，尤其关注逐 token 解码。放不下固定工作集时仍会报错。

## 可复核的边界

测试几何使用 10 个 KV 层、2 个 KV 头、256 维、每元素 2 字节。每个 token 的 K 和 V 合计 20 KiB。1,048,576 个 token、单序列、每块 16 个 token 需要 65,536 块，完整 KV 需要 20 GiB。

Qwen4 的 `eight_gib_preserves_one_million_tokens_by_tiering_experts_and_kv` 用例设定总显存 8 GiB、可用 7 GiB、权重 18 GiB，其中 16 GiB 专家可卸载。按可用显存的 90% 计算，扣除 2 GiB 常驻权重、1 GiB 固定开销和 256 MiB 中转缓冲，专家池上限约 3.05 GiB。KV 保留全部块并切到主机后备。该计算不能证明某份真实权重在 8 GiB 显卡上能生成。

真机验收记录检查点标识和量化格式、空闲显存、内存及 SSD 容量、上下文、并发和预填充分块。分开测冷启动、首轮预填充和稳态生成。与常驻路径对照输出、首 token 延迟、吞吐、显存峰值、进程内存、磁盘读写、专家命中和 KV 换页。验证不支持的格式和最低工作集超限时能在加载前给出错误。

Qwen38 的独立 ABI 解析器也支持上述 Qwen4 后备选项。使用[跨仓联调](delivery.md)构建时，Qwen38 直接调用本地 Qwen4 的容量规划和分层加载。独立构建仍依赖已发布的 Qwen4 标签。旧运行时遇到新配置时返回不支持，避免悄悄忽略配额。

## Glimmer 文本长窗口

仅文本、自动 KV 且可回收 MLP 的路径按完整窗口校验容量，首轮按实际输入配置物理页。起始 16K 是分配粒度，超过后按二次幂增长到计划上限。普通解码和 DFlash2 验证均在追加前检查整批位置。换池时按逻辑页次序在设备内复制完整注意力的 K/V，保留滑动环和草稿状态，再复查空闲显存并提升可驻留的 MLP。扩容瞬间需要新旧缓冲同时存在。草稿旋转表独立增长。显式指定 KV 页数时保留固定分配。
