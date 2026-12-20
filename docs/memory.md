# 分层推理与容量边界

目标是让显存容量影响数据驻留比例。先验证必要工作集能否放下，再决定缓存大小。8 GiB 和 24 GiB 均为验证输入。具体模型的最小显存取决于权重格式、固定状态、上下文、并发和后端工作区。

## Basalt 对照

对照 [jesdga95/basalt 的 386cf02](https://github.com/jesdga95/basalt/tree/386cf02cf7ce17528f81cfd29b584f56e5350847)，核对的是源码行为，未在同一硬件上测吞吐。

| 路径 | Basalt | 当前 Kestrel |
|---|---|---|
| 加载 | [Qwen4 缓存规划](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/models/qwen4exp/load/cache_size.cpp#L120-L193) 根据设备余量、预留、预填充和首轮开销求可用槽位 | 通用规划器核算常驻预算，Qwen4 按模型元数据估算状态、草稿、KV 和中转缓冲，再计算专家缓存上限。仍需测首次执行的真实峰值 |
| 专家 | [分层管理](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/core/expert_tier_ram.cpp#L476-L495) 按槽容量和预留求上限，[恢复流程](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/core/expert_tier_plan.cpp#L63-L115) 在拷贝完成后发布位置 | Qwen4 用有界显存池、LRU、主机预取和 CPU 计算。专家槽位和 KV 中转缓冲按批次共享设备预算。未实现跨卡专家迁移 |
| 文件 | [PLE 读取器](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/ngram/ple_reader.cpp#L182-L218) 区分内存表与按需文件读取 | Qwen4 的 PLE 支持内存及按偏移读取。专家使用内存或 experts.qpack。稀疏注意力的 KV 可经 RAM 页缓存读写 kv-pages.bin |
| 稠密层 | [Qwen3.5 规划](https://github.com/jesdga95/basalt/blob/386cf02cf7ce17528f81cfd29b584f56e5350847/src/models/qwen35/memory_plan.cpp) 按层划分多卡权重 | 通用稠密引擎可按解码层读取。Qwen35 和 Glimmer 可按层读取前馈矩阵，保留注意力、循环状态和 KV |

## 负责决策的层

1. 设备插件报告容量、可用字节和支持的类型。核心 [kestrel-plan](../crates/kestrel-plan/src/lib.rs) 优先取空闲显存，未报告时取总量，保留十分之一。按阶段扣除权重和固定开销。指定 KV 块数也要验证实际容量。没有容量信息的设备只能使用明确的块数或非驻留 KV 路径。
2. Qwen4 的 `engine/load_plan.rs` 根据检查点、状态槽、草稿和显式预留做一次加载决策。模型包处理设备与文件之间的选择。通用宿主无需知道模型家族。
3. `engine/placement.rs` 优先保留请求的 KV，在可卸载的专家字节范围内二分求可行上限。零专家缓存仍然放不下时，只有已启用 QSA 的路径才可分层 KV。再次计算时计入 K/V 读写、选择索引和块表中转空间。设备仍放不下时返回容量错误，保持请求长度和并发不变。
4. 实际专家池按槽向下取整。分层 KV 按 4 KiB 页保存，按查询子批次取回。配置文件目录才会使用磁盘。无目录时 KV 稀疏后备和专家都可能占用大量主存，页缓存上限不限制整个进程。独立实例必须使用独立的可写缓存目录。

## 主存和磁盘配额

宿主 [PackageEngine](../crates/kestrel-engine/src/package.rs) 通过 [tier_budget](../crates/kestrel-engine/src/tier_budget.rs) 对同一进程内的活动模型实例统一记账。进程上限由 `KESTREL_TIER_RAM_MB`、`KESTREL_TIER_SSD_MB` 指定。模型实例申请的上限是 `tierRamMb`、`tierSsdMb`，单位均为 MiB。两笔申请一起成功或一起失败。创建失败或引擎销毁后归还配额。

- 未设进程上限时，只执行显式的实例限制。设置了进程上限而省略实例申请时，该实例申请该项全部额度。多实例请分别指定份额。0 表示该项没有可用空间。
- Qwen4 按实际专家打包布局、KV 页数和文件页缓存联合计算。显式文件路径优先。有 `tierStoreDir` 且主存不足时，依次尝试专家文件、KV 文件、两者落盘。无可行组合时在创建数据文件前失败。
- Mistral5 将前缀缓存和内存专家包相加，指定 `expertStoreDir` 后把专家包计入 SSD。Glimmer 计入前缀缓存。Qwen35 按层读取已有检查点，不创建额外的持久后备。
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

通用稠密引擎按计算精度估算矩阵大小。全量常驻超限时，尝试每阶段仅保留一层权重，嵌入、输出、旋转位置表和各层 KV 另计。通过 `--model-option streamLayers=true` 强制验证此路径。Qwen35 和 Glimmer 用 `--model-option streamMlp=true` 强制逐层准备前馈矩阵。默认只在常驻预算不足时切换。Glimmer 流式路径禁用依赖固定设备地址的解码图。

逐层读取会反复访问检查点和转换权重。文件在整个运行期必须保持可读且内容不变。每层完成后同步释放临时权重，因此应分别测量延迟和峰值，尤其关注逐 token 解码。放不下固定工作集时仍会报错。

## 可复核的边界

测试几何使用 10 个 KV 层、2 个 KV 头、256 维、每元素 2 字节。每个 token 的 K 和 V 合计 20 KiB。1,048,576 个 token、单序列、每块 16 个 token 需要 65,536 块，完整 KV 需要 20 GiB。

Qwen4 的 `eight_gib_preserves_one_million_tokens_by_tiering_experts_and_kv` 用例设定总显存 8 GiB、可用 7 GiB、权重 18 GiB，其中 16 GiB 专家可卸载。按可用显存的 90% 计算，扣除 2 GiB 常驻权重、1 GiB 固定开销和 256 MiB 中转缓冲，专家池上限约 3.05 GiB。KV 保留全部块并切到主机后备。该计算不能证明某份真实权重在 8 GiB 显卡上能生成。

真机验收记录检查点标识和量化格式、空闲显存、内存及 SSD 容量、上下文、并发和预填充分块。分开测冷启动、首轮预填充和稳态生成。与常驻路径对照输出、首 token 延迟、吞吐、显存峰值、进程内存、磁盘读写、专家命中和 KV 换页。验证不支持的格式和最低工作集超限时能在加载前给出错误。

Qwen38 的独立 ABI 解析器也支持上述 Qwen4 后备选项。使用[跨仓联调](delivery.md)构建时，Qwen38 直接调用本地 Qwen4 的容量规划和分层加载。独立构建仍依赖已发布的 Qwen4 标签。旧运行时遇到新配置时返回不支持，避免悄悄忽略配额。
