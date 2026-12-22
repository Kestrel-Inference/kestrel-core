# Clippy 额外探针复核记录

七个 Rust 仓的生产目标共 42 项。参数过多 10 项，可能截断的转换 33 项。认知复杂度、函数行数、浮点比较、引用计数指针克隆和冗余克隆均为零。复查命令见[交付说明](delivery.md)。

模型和 CPU 插件的独立构建依赖核心标签 `v1.0.0`，联调使用核心工作树。下表十个参数例外是两种构建共用的 Rust 接口。直接改签名会使同一调用方无法同时编译。下一次更新核心依赖时应一起迁移调用方和配置类型。这些 Rust 签名不属于 C ABI。

表中统计 Clippy 报告的源码位置。CPU 和一致性参考分别集中定义 FP32 舍入，调用处仍按模型要求执行舍入。审查这些调用点时可在各仓运行 `rg -n round_f32`，同时检查函数参数和迭代器传入的函数。

转换逐处列出行号，重复行号表示同一行有多个转换。核心路径相对 `crates/`，其他路径相对各仓根目录。复核时比对调用方、取值范围与舍入时机。计数上限只能发现数量增加，不能发现等量替换。

## kestrel-core（28 项）

| 位置 | 探针与行号 | 保留条件和复核依据 |
|---|---|---|
| `kestrel-backend-abi/src/helpers.rs` · `abi_size` | 转换 9 | 结构尺寸在 const 块断言不超过 u32 上限，字段宽度由 ABI 固定 |
| `kestrel-backend-conformance/src/checks_quant_qwen4.rs` · `prepare_quantized_per_channel` | 转换 62 | 逐通道测试量化先限制码域，再按有符号字节写入 |
| `kestrel-backend-conformance/src/dtype.rs` · `round_f32` | 转换 27 | 一致性参考的点积、激活、门控和路由在 FP32 中间结果处舍入。与被测插件独立实现 |
| `kestrel-backend/src/ops.rs` · `copy_d2d` | 参数 313 | Glimmer、Qwen35 和 Qwen4 都调用该拷贝接口，源与目标各有独立字节偏移，流和长度也由调用方传入 |
| `kestrel-chat/src/defaults.rs` · `sampling_value` | 转换 28 | 可选配置转为采样接口 FP32 后排除无穷和非零值下溢，概率还需在原精度满足范围要求 |
| `kestrel-dflash2/src/attention.rs` · `attend_block` | 转换 166 | 参考注意力以双精度求头维度的平方根倒数，对齐设备的 FP32 缩放因子 |
| `kestrel-dflash2/src/runtime/context.rs` · `append_context_taps` | 参数 13 | Glimmer 和 Qwen4 都追加目标层隐状态，需分别指定源行、目标槽及绝对位置 |
| `kestrel-dflash2/src/runtime/forward.rs` · `propose_block` | 参数 16 | Glimmer 和 Qwen4 提案时借用目标嵌入和输出头，并按块传入温度和随机数 |
| `kestrel-dflash2/src/runtime/mod.rs` · `load_with_prefix_slots_and_options` | 参数 118 | Glimmer 和 Qwen4 共用显式指定前缀槽和量化选项的草稿加载入口，两者共同决定持久分配 |
| `kestrel-dflash2/src/runtime/filter.rs` · `resample_row` | 转换 129 | 归一化后的 proposal 概率在 (0, 1] 内写回 FP32 `q_probs`，与 selector 输出的概率精度一致；截断后重新采样仍返回同一分布 |
| `kestrel-engine/src/sampling.rs` · `sample_rows` | 参数 54 | Glimmer 和 Qwen35 对每行提供独立采样参数，CPU 插件测试也调用此入口 |
| `kestrel-engine/src/sampling.rs` · `sample_active` | 参数 99 | Qwen4 预填充和生成使用活跃请求编号映射 logits 行与各自采样种子 |
| `kestrel-engine/src/sampling.rs` · `sample_repeated` | 参数 164 | Glimmer 和 Qwen4 推测解码重复使用一组采样参数，行数与随机种子独立传递 |
| `kestrel-engine/src/spec_sampling.rs` · `verify_speculative_rows` | 参数 434 | Glimmer 和 Qwen4 按草稿与目标分布验证提案，接受判定与修正采样使用独立随机源 |
| `kestrel-serve/src/scheduler.rs` · `reserved_blocks` | 转换 122 | 并发数乘调度系数后按整块向上取整，系数限制在 0 至 4，返回值至多为总块数的八分之一 |
| `kestrel-vision/src/arch.rs` · `rgb_triplet` | 转换 177 | 图像均值和标准差读取为 FP32 三通道数组，检查长度和转换后的有限性 |
| `kestrel-vision/src/audio_mel.rs` · `extract_log_mel_spectrogram` | 转换 452 | 对数频谱的裁剪和缩放完成后写入 FP32 特征 |
| `kestrel-vision/src/mrope.rs` · `default_mrope_section` | 转换 14 | 分段总和使用 i32。Qwen4 在解析时检查半维度不超过 i32 上限，超限用例在构建默认分段前报错 |
| `kestrel-vision/src/mrope.rs` · `build_mrope_3d_positions` | 转换 106 | Qwen4 先检查提示长度、网格轴及媒体范围，解码差值与三轴位置同用 i32 |
| `kestrel-vision/src/preprocess/mod.rs` · `grid_cells` | 转换 28 | 配置或缩放规则先给出整数格数，转换前验证无小数且在 [0, 2^usize::BITS) 范围内 |
| `kestrel-vision/src/preprocess/rope_2d_tables.rs` · `build_rope_2d_tables` | 转换 69 | 二维旋转的正弦余弦分别写入 FP32 表 |
| `kestrel-weights/src/affine.rs` · `quantized_code` | 转换 43 | W4、W8 量化对半值向远离零的方向舍入，限制到各自的有符号码域再编码。零标度产生零码 |
| `kestrel-weights/src/convert.rs` · `checked_f32` | 转换 225 | 稠密模型和草稿配置、加载时的注意力缩放写入 FP32。排除非有限值和非零数下溢，保留显式零 |
| `kestrel-weights/src/fp8_block.rs` · `dequantize_fp8_block_chunk_f32` | 参数 187 | Glimmer、Mistral5、Qwen35、Qwen4 均调用该接口，分块解码需区分全局行起点、局部码流与标度网格 |
| `kestrel-weights/src/fp8.rs` · `encode_finite` | 转换 56 | 调用方已处理符号、非有限值和饱和上限。E4M3 与 E5M2 合并指数和尾数后的偶舍入结果最多占七位，逐个中点测试覆盖进位 |
| `kestrel-weights/src/nvfp4.rs` · `nvfp4_row_dot_f32` | 参数 234，转换 287 | Qwen4 非驻留专家按行传入权重、标度、输入和几何，点积在双精度累加后按 FP32 返回 |
| `kestrel-weights/src/rotary.rs` · `rotary_cache_values` | 转换 41 | 稠密模型与 DFlash2 共用分半排列的旋转表。相位以双精度求值，余弦和正弦在写入各半行时舍入 |

## kestrel-backend-cpu（2 项）

| 位置 | 探针与行号 | 保留条件和复核依据 |
|---|---|---|
| `src/dtype.rs` · `round_f32` | 转换 157 | CPU 算子按张量精度在激活、归一化、注意力和投影等写回点舍入。半值、负零、无穷与 NaN 由 dtype 单测覆盖 |
| `src/ops_glimmer/kv_quant.rs` · `signed_code` | 转换 31 | KV 的有符号整数码使用就近偶舍入，限制到对应位宽后按字节保存。零标度产生零码 |

## kestrel-model-glimmer（7 项）

| 位置 | 探针与行号 | 保留条件和复核依据 |
|---|---|---|
| `src/config.rs` · `compute_value` | 转换 662 | 配置只在加载时转为设备 FP32，拒绝非有限值和非零值下溢 |
| `src/forward/quant.rs` · `softcap_host_values` | 转换 159 | 双精度 tanh 后写回 FP32，与设备 softcap 的输出契约一致 |
| `src/protocol/parser/atem.rs` · `convert_integer` | 转换 253 | 先验证有限整数及 i64 排他上界，原生 JSON 大整数直接保留 |
| `src/vision/geometry.rs` · `grid_index` | 转换 119 | 图像网格、双线性位置表和 Lanczos 采样均先选取整数坐标。转换前拒绝负值、非有限值、小数及越界值 |
| `src/vision/mod.rs` · `feature_f32` | 转换 28 | 视觉频率表、位置插值结果和水平滤波中间值按 FP32 存储，保留双精度求值到各自的写回点 |
| `src/vision/resize.rs` · `resize_rgb_lanczos` | 转换 128 | 水平卷积中间值以 FP32 保存，末次垂直卷积夹紧并舍入为字节 |
| `src/weights.rs` · `rotary_cache_values` | 转换 641 | 不同 theta 分开建表，余弦、正弦按同一双精度角度写入 FP32 |

## kestrel-model-mistral5（2 项）

| 位置 | 探针与行号 | 保留条件和复核依据 |
|---|---|---|
| `src/config/scalars.rs` · `scalar` | 转换 22 | 保留检查点原始双精度参数。设备标量加载时统一转 FP32 并拒绝溢出和非零值下溢，遗忘率还需在舍入后小于 1 |
| `src/vision/geometry.rs` · `build_pixtral_rope_2d` | 转换 225 | 水平与垂直方向各自计算正弦余弦，写入 FP32 二维表 |

## kestrel-model-qwen35（4 项）

| 位置 | 探针与行号 | 保留条件和复核依据 |
|---|---|---|
| `src/config.rs` · `rotary_config` | 转换 436 | 旋转比例限定在 (0, 1]，维度取最近整数后须为正偶数且不超过头宽 |
| `src/config.rs` · `device_scalar` | 转换 468 | 归一化 epsilon 与注意力缩放写入设备 FP32，排除负值、非有限值和非零值下溢 |
| `src/protocol/tools.rs` · `convert_integer` | 转换 200 | 浮点候选先验证整数性，i64 上界使用排他的 2^63 |
| `src/weights.rs` · `rotary_cache_values` | 转换 577 | RoPE 正弦余弦按同一双精度角度分别写为 FP32 |

## kestrel-model-qwen38（0 项）

七类探针均为零。

## kestrel-model-qwen4（0 项）

七类探针均为零。
