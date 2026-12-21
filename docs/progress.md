# 开发进度与 Linux 验证

2026-12-21。八个仓库使用同级目录，各自跟踪 `main`。本轮以核心仓 `10ba908` 和同级仓工作树为准。开工前先读[核心工程约定](../AGENTS.md)中的「Java 式分层与 Rust 代码组织」，再读待修改仓的 `AGENTS.md`。

## 推理窗口与诊断

服务和文本生成命令默认使用协议声明的窗口。显式上下文上限取配置与模型声明的较小值。请求未指定输出预算时，按实际渲染和分词后的剩余容量计算，显式零保留。原始 ID 生成没有协议和默认停止词，注意显式设置停止 ID。参见 [Glimmer 单卡实测](glimmer-performance.md)。

## 架构与接口

- HTTP 与 SSE 共用请求准备和入队逻辑。模型加载与批次准入分别归服务工作线程的加载配置和调度策略。五个模型包将 ABI 媒体借用、聊天渲染与双缓冲写回从通用辅助代码中独立出来，保持 v1.0 C ABI。
- Glimmer 按加载规划、资源分配、预填充、前向、推测解码和视觉投影组织代码。Rust 加载入口改用 `GlimmerLoadConfig` 和 `WeightSource`，同步迁移仓内调用方。预算覆盖常驻、强制流式、自动分层、显式上限、容量不足和未报告容量。
- 核心的视觉预处理按解码、缩放、补丁、批次与旋转表拆分。KV 写入前验证逻辑范围和物理槽号。CPU 专家池分离布局检查与缓存执行。跨仓职责见[架构说明](architecture.md)。
- Qwen4 统一使用 `Qwen4Model::load` 和 `Qwen4LoadConfig`。DFlash2 运行时归核心，预算包括草稿工作区和每槽环形 KV。
- 稠密模型按阶段布局、工作区和前向过程拆分。Qwen35 用 `Qwen35LoadConfig` 与 `WeightSource` 表达加载约束。Mistral5 在加载时校验并转换设备参数，前向与分层专家共用结果。Qwen4 分开处理 KV 写入规划、按页调入和专家调度。
- 修正 E5M2 小数值编码时的移位溢出，并逐个验证 E4M3 和 E5M2 的舍入中点。补充 KV 槽位、分块标度、M-RoPE 分段和 FP32 配置范围的回归用例。显式配置零和非零值下溢分别处理。
- 稠密模型与 DFlash2 共用旋转表，和 Qwen35 一样在加载时计算注意力缩放。DFlash2 拒绝溢出的头宽乘积，Qwen35 检查门控投影宽度、卷积宽度和层数分配。CPU 的常驻权重与专家槽共用行投影接口，Mistral5 在批次内复用临时缓冲区。跨上下文的流在输出写入前被拒绝。
- 核心双线性缩放先用整数权重插值再对通道取整，音频整帧采样不再混入相邻帧。Glimmer 直接遍历窗口内的有效补丁，检查旋转表、位置插值和索引表的容量。Pixtral 使用整数比例和整数平方根规划分辨率，临界值按精确结果取整。
- 内部 Rust 调用入口已调整，跨仓保留发布标签与工作树同时使用的调用方式。C ABI 仍为 v1.0。

## Linux 上的 Muse Glimmer 1.5

最新的[单卡分段实测与复测命令](glimmer-performance.md)覆盖三轮固定请求和逐层同步诊断。52/52 个 MLP 常驻后，连续散文和 Rust 代码约 24 tok/s。候选全部命中的重复短句和规律 CSV 分别为 88.93 与 174.50 tok/s，普通文本尚未达到 80 tok/s。媒体请求按需加载视觉塔并在编码完成后恢复文本层。模型默认关闭性能日志，通过 profile=summary 或 profile=stages 启用。

最新 Glimmer 包在 Linux 通过格式、全目标 Clippy、166 项测试和另行复跑的 3 项元数据测试。单独运行报告示例测试通过。NVIDIA 后端通过 clang-tidy、构建和 23 项一致性测试，NVFP4 解码枚举及 24 组 BF16 MMA 形状均通过。GPU 另验 4 项图回放和 1 项候选拒绝、停止对照。下方保留先前版本的阶段记录。

### 早期功能验收

- Debian 13，RTX 5060 Ti 16 GiB，CUDA 13.5，`sm_120`。使用 [Muse-Glimmer-1.5-30B-NVFP4](https://www.modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4)，18 个文件通过 SHA-256 校验，包含 5 个权重分片。原始检查点混合使用 MXFP8 与 NVFP4 视觉投影。加载时按量化布局还原矩阵并上传到设备，无需预先转换检查点。
- BF16 计算，`streamMlp=true`，`prefillChunkTokens=128`，上下文上限 2048，块大小 16，并发 1，温度 0。CLI 输入 `The capital of France is`，前两个生成词元为 ` Paris.`。HTTP 输入 `What is 2 + 2? Reply with just the digit.`，可见答案为 `4`，停止原因为 `stop`，输入 155、生成 45 个词元。
- 图文请求使用一张 112 × 112 的纯蓝色 PPM 测试图。问题为 `What single color fills the image? Answer in one English word.`，提示中未给出颜色。HTTP 返回 `blue`，停止原因为 `stop`，输入 172、生成 32 个词元。该样例验证了图像解码、视觉塔、投影和文本生成链路。
- 此前 Linux 使用 533 项探针整改前的 Glimmer 源码和测试，独立链接核心标签 `v1.0.0`。完整检查点下 146 项测试通过，另用纯元数据目录复跑 3 项通过。NVIDIA 插件通过混合量化视觉投影与稠密参考的数值对照。此前工作树在 Linux 上通过全仓检查，CPU 和 NVIDIA 各通过 23 项插件一致性测试，36 个 C++ 和 CUDA 文件通过 Clang-Tidy。另有 Glimmer 与视觉扩展的 3 项 GPU 测试通过。
- 上一轮只同步 Glimmer 的源码与测试，仍以核心标签 `v1.0.0` 独立构建。Linux 全目标 Clippy 在 `-D warnings` 下通过。离线测试 150 项通过、0 失败、0 忽略，官方元数据指向原 NVFP4 检查点。另用纯元数据目录复跑 3 项通过。使用已有的宿主和 NVIDIA 插件加载新编译的 Glimmer 发布库，图文请求再次返回 `blue`，输入 172、生成 32 个词元。随后在相同服务上发送上述算术请求，返回 `4`，输入 155、生成 45 个词元。两次均以 `stop` 结束。本地核心与 CPU 工作树的改动未同步到 Linux。
- 当前结果只覆盖上述设备与请求。NVIDIA 插件在 `src/kernels_quant.cu` 的通用量化矩阵乘法中读取并解码 NVFP4 权重，使用 FP32 乘加累积。这里没有验证原生 FP4 Tensor Core 吞吐量。8 GiB 是[分层规划](memory.md)覆盖目标。8 GiB 实机、长上下文、多请求并发、精确的进程峰值显存和稳定吞吐量均需另测。

### Glimmer 分层加载实测

本轮仅同步 Glimmer 的源码与测试，离线构建时沿用核心标签 `v1.0.0` 和 Linux 现有的宿主、NVIDIA 插件。Linux 格式、全目标 Clippy 和 156 项测试通过。另以纯元数据目录复验 3 项通过。单元与集成测试使用参考插件，下表为 NVIDIA 实机 HTTP 测量。

同一台 RTX 5060 Ti、同一份 30B NVFP4、BF16 计算、上下文上限 2048、预填充分块 128、KV 块长 16、并发 1、温度 0。每次服务启动就绪后连续请求三次 `/v1/completions`，提示 `The capital of France is`，输入 5、输出 4 个词元。九次均返回 ` Paris. The capital`。时间包含预填充与生成，整卡占用每 250 ms 采样一次。

| 策略 | 三次请求用时（秒） | 中位数（秒） | 整卡采样峰值（MiB） |
|---|---|---:|---:|
| 旧版自动切换为逐层读取 | 22.729、22.703、22.647 | 22.703 | 12,182 |
| 保留可容纳的常驻前馈层 | 18.836、18.870、18.813 | 18.836 | 14,342 |
| 混合常驻并配置 `tierRamMb=12288` | 8.015、7.988、7.988 | 7.988 | 14,342 |

- 首次尝试混合常驻时出现 `KESTREL_ERR_INTERNAL`。当前后端会将普通 BF16 矩阵展开为 FP32。修正规划宽度后，同一请求可正常执行。逐层预算同时覆盖合并存储的 NVFP4 投影、最大的临时 MLP 和文本前向工作区。DFlash2 在验证后按完整词表宽度保存最后一行 logits，由合成测试逐字节核对。
- 主存缓存将缩放处理和矩阵合并提前到加载期。三次短请求的中位数较旧版下降约 65%。就绪等待约从 10 秒增至 19 秒，包含每秒一次的轮询。短请求结束后服务进程 RSS 约 9.4 GiB。主存预算只约束缓存数据，整卡采样峰值包含其他进程。
- 新服务对上述纯蓝色图片和算术请求均返回 HTTP 200，分别回答 `blue` 和 `4`，停止原因为 `stop`。两次请求用时 66.47 秒和 91.27 秒，分别生成 32、45 个词元，整卡采样峰值 14,374 MiB。
- 负数 `max_tokens` 返回 HTTP 400。随后同一服务以相同英文提示流式生成 12 个词元，收到首个非空 SSE 事件耗时 2.11 秒，此后 11 个词元用时 21.60 秒，约 0.51 个词元/秒。按长度停止并收到用量和 `[DONE]`。续写重复了首句。该单次短样例只验证流式传输，不代表长文质量或稳定吞吐。

## Qwen4 与 NemoChonk 的 Linux 探针

两者均只测了固定的 5 个输入 ID 和 5 个输出 ID。冷加载与短探针不能代表稳态服务速度或回答质量。

- [NVIDIA Qwen4 NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) 的选定 22 个文件合计 46,920,465,366 字节，逐项核对 SHA256 或 Git 对象标识。修复独立专家矩阵识别后加载 173.96 秒，首个输出 730 ms，后四个约 353 ms。专家命中 711，未命中 1,781，上传 3,151,443,880 字节。加载期主存压力高，未测长期运行。
- NemoChonk 使用 W8 稠密权重、官方 MXFP4 专家和 1 GiB 专家缓存。建立专家文件及加载耗时 266.83 秒，首个输出 6.935 秒，其后四个共 12.203 秒。214 个槽位发生 1,783 次驱逐，0 命中、1,997 次上传，约 10 GB。需优先验证缓存容量和逐层复用。

## Mistral 5 Nano 官方 MXFP4

- 使用 [Mistral 发布的 NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)。Linux 从[魔搭官方仓库](https://modelscope.cn/models/mistralai/NemoChonk-Nano-95B-A7B-Preview)下载四个 consolidated safetensors 分片，预期 SHA-256 已与该版本逐一核对。记录时下载仍在进行，尚未完成分片校验或实机生成。
- 本地独立构建和联入工作树两种方式均使用官方 `params.json`、`tekken.json` 复跑了 7 项 `real_mistral5` 测试与 1 项真实模型包协议测试，全部通过。覆盖模型配置、Tekken v15、聊天模板、工具调用、输出解析和 ABI 协议加载。下方统计已包含同名测试，不重复累加。

- 加载规划统一计算专家文件布局和显存槽位。容量不足以容纳单个词元的 `top_k` 时，先报错再退出，不创建专家文件。分片索引必须指向实际持有张量的文件，指纹采样和权重读取共用已打开的文件。专家文件沿用 v1 布局，写入者各自独占临时文件，读取时逐项校验索引。
- 缓存按层和专家号直接查槽位，以槽号维护 LRU 顺序。批次只接纳能完整放下的词元，保护本批次内尚未访问的命中项。新增测试在 12 种容量下逐步对照参考实现，共 2,880 步，另覆盖失败重试、索引错配、路径替换、临时文件冲突、布局兼容和溢出。
- 本机 ARM64 上使用 `rustc -O` 单独测量宿主槽位规划。每轮按 28 层循环 100 次，每层 512 个专家，每批选 10 个，共用 428 个槽。预热 1 轮后取 11 轮中位数。固定 10 个专家时从 0.520 降至 0.407 ms，固定 6 个并每轮换 4 个时从 23.109 降至 0.456 ms，全部轮换时从 54.947 降至 0.449 ms。三组槽号摘要均一致。测试不含权重读取、PCIe 传输和 GPU 计算，不能推算生成速度。

## 强制门禁与额外探针

- 本地 `bash scripts/check.sh --all` 通过。Rust 测试 1,812 项通过、0 失败，含 12 项补跑。CPU 插件一致性 23 项通过。
- 常规测试 78 项标记忽略，部分依赖外部检查点、示例包、GPU 和图捕获。补跑与独立构建有重复。DFlash2 另用参考插件验证了旋转位置表增长。Linux NVIDIA 插件单独通过 23 项一致性检查。
- 本地核心联调另跑 Glimmer DFlash2 14 项，涵盖块内停止和续轮前缀命中。官方助理模型需使用本地核心的新读取路径，固定 v1.0.0 的独立构建不能验证该能力。

额外 Clippy 探针最初为 623 项。本轮从 533 项先降至 173 项，复核后再减少 131 项，剩 42 项。参数过多由 143 降至 10，认知复杂度由 27 降至 0，长函数由 106 降至 0，可能截断的转换由 257 降至 32。计数按源码中的转换位置统计，复用舍入规则后各个张量仍在规定位置写回 FP32。保留的十个 Rust 接口由固定标签和本地联调共用。[逐项复核记录](probe-review.md)列出每个位置和保留依据。[探针上限](../scripts/probes/limits.txt)按实测数收紧。下表四列分别统计超过 6 个参数、认知复杂度超过 15、超过 120 行和可能截断的转换。浮点比较、引用计数指针克隆和冗余克隆均为零。NVIDIA 单独运行 Clang-Tidy。

| 仓库 | 参数 | 复杂度 | 行数 | 截断 |
|---|---:|---:|---:|---:|
| kestrel-core | 10 | 0 | 0 | 17 |
| kestrel-backend-cpu | 0 | 0 | 0 | 2 |
| kestrel-model-glimmer | 0 | 0 | 0 | 7 |
| kestrel-model-mistral5 | 0 | 0 | 0 | 2 |
| kestrel-model-qwen35 | 0 | 0 | 0 | 4 |
| kestrel-model-qwen38 | 0 | 0 | 0 | 0 |
| kestrel-model-qwen4 | 0 | 0 | 0 | 0 |
| 合计 | 10 | 0 | 0 | 32 |

完整检查命令和插件环境见[交付说明](delivery.md)。

## 在 Mac 上接续

准备 Git、Rustup、Bash、ripgrep 和 Xcode Command Line Tools。核心仓的 `rust-toolchain.toml` 锁定 Rust 1.99.1、rustfmt 和 Clippy。下面从已克隆的 `kestrel-core` 根目录执行，已有的同级仓请先确认位于 `main` 并快进更新。

```bash
for repo in kestrel-backend-{cpu,nvidia} kestrel-model-{glimmer,mistral5,qwen35,qwen38,qwen4}; do
  if [ ! -e "../$repo" ]; then
    git clone --branch main "https://github.com/Kestrel-Inference/$repo.git" "../$repo" || break
  fi
done
bash scripts/install-hooks.sh
bash scripts/check.sh --guardrails
bash scripts/check.sh --all
```

检查脚本使用 `xargs -r` 和 `diff --strip-trailing-cr`。如果系统命令不支持这些选项，可以用 Homebrew 安装 `findutils` 和 `diffutils`，将下列目录放在 PATH 前面，再执行检查。

```bash
export PATH="$(brew --prefix findutils)/libexec/gnubin:$(brew --prefix diffutils)/libexec/gnubin:$PATH"
```

Mac 上先用 CPU 插件，不设置 `KESTREL_NVIDIA_PLUGIN`。此时 `--all` 仍检查同级 NVIDIA 仓的 ABI 头文件，跳过 CUDA 静态检查和 GPU 一致性测试。独立构建解析发布标签 `v1.0.0`。同时改动核心与模型时，用以下命令验证本地源码。Qwen38 还会联入本地 Qwen4。

```bash
export KESTREL_REF_PLUGIN_PATH="${CARGO_TARGET_DIR:-$PWD/crates/target}/debug/libkestrel_backend_cpu.dylib"
bash scripts/linked.sh ../kestrel-model-qwen4 test
bash scripts/linked.sh ../kestrel-model-qwen38 test
```

## Windows 验证记录

- 八仓 `check.sh --all` 通过，Rust 测试通过 1,723 项，含 12 项补跑。常规测试标记忽略的 77 项中，连同后续专项共补跑 41 项，另有 36 项未跑，涉及外部权重、图捕获和专项插件等场景。六仓本地依赖联调通过 757 项，和独立构建有重复。
- 36 个 C++ 和 CUDA 文件通过 Clang-Tidy。CPU 和 NVIDIA 插件各通过 23 项一致性检查。
- GTX 1650 4 GiB、Mini Qwen4 MoE 160M 的 15 项 GPU 回归通过，覆盖 DFlash2、前缀、分层、KV 量化及回滚。组合测试中专家显存缓存为 0，KV 内存缓存为 1 MiB，发生 54 次写页和 21 次读页。第二轮复用 18 个前缀 token，7 个草稿候选与常驻基准一致。
- 当时尚未验证 macOS。新机器首次运行时先核对工具链和本地依赖解析。权重、缓存与构建物留在仓外。

## Qwen4 35B-A3B NVFP4 单卡优化进度（2026-12-21 暂停点）

本轮目标是在 RTX 5060 Ti 16 GiB（PCIe Gen3 x8，实测 H2D 约 7 GB/s）上，把 Qwen4 NVFP4 的速度推进到接近 Basalt/Magnitude 同口径目标。参考面板目标：Qwen4 的 16K Prefill 9,896.7 / 64K Prefill 10,554 / Decode 395 tok/s；“3.0 ×8”为 7,752.7 / 8,249.8 / 295.5。当前尚未达到该目标，下面记录已完成成果、实测数据、阻塞和未落地的优化计划。

### 已提交代码

- `kestrel-backend-nvidia` `a660390`：Qwen4 decode/prefill 内核优化（共享激活分 bank 或 LUT、直接全局激活读取、HC 融合 epilogue/down+inject、split-K 小 batch GEMV、QSA 全选快速路径与 512 线程块、路由选择单遍 float softmax、BF16/FP16 W4 MMA prefill GEMM 等）。
- `kestrel-backend-nvidia` `3522ba1`：所有计算 dtype 的小批量（m=2..8）权重驻留 W4 GEMV；DFlash 目标验证的 F32 投影明显受益。该提交前 NVIDIA 一致性 23/23 通过，fast49 输出连贯。
- `kestrel-model-qwen4` `b88d6b9`：expert offload、prefix state、decode 路径及 DFlash 自动跳过等优化；本地 guardrails 通过。

### 最新实测

- 非投机配置 fast40（denseQuant=w4、prefillChunkTokens=2048、disableVision=true、disableDflash2=true、vramReserveBytes=0、BF16）：1401 token 提示 TTFT 4.28047 s（约 327 tok/s），decode 64.56 tok/s，p50 13.928 ms/token，输出 93 token 且语义连贯；热续轮匹配前缀 1488/1530 token，TTFT 0.4986 s，decode 61.83 tok/s。相比最初约 23 tok/s prefill、7.23 tok/s decode，约提升 14 倍 / 9 倍，但距离面板目标仍有明显差距。
- DFlash2 W4 + 默认 vramReserve512 的 fast49：TTFT 4.3459 s，decode 3.6616 s / 93 token = 25.13 tok/s；32 轮，提出 171，接受 62（约 36%/token，平均 1.94 token/轮），验证 203 行，裁剪 109；专家命中 51,768，未命中/上传 11,292（19.98 GB），驻留 6,125/6,125 槽。输出连贯，但当前 DFlash 比非投机慢（25.13 vs 64.56 tok/s），暂不能作为最终配置。
- fast50（DFlash，default reserve，profile=stages）与 fast49 接近：TTFT 4.359 s，decode 3.728 s / 24.68 tok/s，spec 统计一致（32/171/62/203/109）。stage 汇总：decode 侧 moe 46.99 ms（forward 26.66、install 10.14、route 4.98、select 2.76、publish 2.01），HC 前/后 24.93 ms，attention_indexed 19.14 ms，attention_linear 24.00 ms，attn_core 12.62 ms，gdn_proj 13.76 ms，moe_hc_pre 11.16 ms；prefill 侧 moe 4.56 s（其中 install 3.08 s、forward 1.38 s）、indexed attention 0.759 s、linear attention 0.528 s、PLE/HC pre 约 1.0 s。说明冷启动主要受 PCIe 专家上传（约 7 GB/s 上限）限制，稳态 decode 主要受热路径同步/启动、MoE 与 attention/offload 开销影响。

### 已定位但尚未落地的优化点

1. **DFlash 回滚快照过大（高优先）**：`qwen4/rollback.rs` 的 `snapshot_state_slot` / `restore_state_slot` 每轮复制整个 1M 上下文的 indexer pooled 状态（10 个 QSA 层 × 约 64 MiB ≈ 640 MiB，每次快照/恢复各一次），且两处均主动 `stream.sync()`。短上下文实际有效 pooled 仅约 0.9 MiB。应仿照 prefix state 的 `copy_state_slot_limited`，按当前序列 token 数只复制有效 pooled 前缀，并去掉不必要的流同步（D2D 拷贝同流有序即可）。
2. **DFlash top-k 内核过慢**：`kernels_dflash2.cu::topk_kernel` 对 k=16 做 16 遍全词表扫描，约 2.38 ms/轮；需改为每个 block/每行局部 top-k + 归并的精确实现，并保持 NaN/相等值按更小索引优先的确定性。
3. **DFlash draft attention 慢**：`dflash2_attention_kernel` 每个 (token,q_head) 一个 warp 独立扫描窗口，8 个 GQA head 重复读取 K/V，约 1.1 ms/层 ×5 层/轮；需按 kv head 共享 K/V、按 key 分片并行并归并 online softmax。
4. **DFlash 热路径同步**：`run_dflash2_attention` 每层都 D2H 下载 positions 并同步来校验连续性（5 次/轮）；`run_dflash2_selector` 在 selector kernel 前下载 candidates/uniforms 并同步；`read_proposal` 结束时也有一次同步。需在不破坏非法输入错误契约的前提下移除可避免的同步。
5. **Expert offload 逐层 slot 上传同步**：`upload_slots` 每层编码全部 256 个 u32 并 `copy_h2d`，后端 `copy_h2d` 内含 `cudaStreamSynchronize`，约 40 次/ token；decode 实际仅约 7.5 次专家未命中/token（约 0.19 次/层）。应改为每层持久 slot 设备缓冲、只在该层被选专家对应的槽映射变化（未命中安装/驱逐）时上传，并处理其他层驱逐造成的失效。
6. **Dense/prefill 余量**：prefill 冷启动 15.7 GB 专家上传在 7 GB/s 下物理约 2.2 s，fast40 TTFT 4.28 s 中 upload/install 约 3.08 s、MoE forward 1.38 s，仍有重叠/缓存策略与计算优化空间；稳态 decode 的 lm_head（词表 248k W4 约 0.8 ms）、采样回读、逐层同步、QSA/indexer、HC 等还可继续压。
7. **DFlash 接受率**：当前约 36%/proposal（平均 1.94 token/轮）。已核对 tap 层号约定：上游 SGLang/SpecForge 抓取 `target_layer_ids` 层输出并按 HF hidden_states 偏移 +1 映射，本实现 `draft_tap_layers` 的 +1 符合该约定；仍待逐层数值对照确认是否还有语义误差。
8. **显存/槽位**：`indexer pooled` 弹性状态 10 层合计约 640 MiB 常驻显存，是可用专家槽仅约 6,125–6,838（总 10,240）的主要限制之一；vramReserveBytes=0 可多放槽但 DFlash 验证时会 OOM。可评估按实际上下文裁剪/分层状态以释放槽位给 DFlash。

### 当前工作树与环境状态

- 本地三个相关仓在提交后为干净状态：`kestrel-backend-nvidia` 在 `3522ba1`，`kestrel-model-qwen4` 在 `b88d6b9`，`kestrel-core` 仅新增本节进度记录。
- 远端 GPU 主机 `milo@192.168.1.36`：为做 stages 剖析曾停止 fast49 服务并启动 qserve.fast50；记录时 fast50 已停止，当前无 `kestrel-next` 服务在运行。
- 远端构建物：`~/qbuild/nvidia/build/` 为 fast48 构建（含小批量 GEMV 改动，对应 HEAD `3522ba1` 需最终重建确认）；`~/qbuild/target/release/libkestrel_model_qwen4.so` 时间戳早于本地 `b88d6b9` 的 probe 重构，最终提交前需重新构建并复跑一致性/基准。qserve.fast49/fast50 使用单独拷贝的 `libkestrel_model_qwen4.so`。
- 面板 `/Users/milo/.codex/visualizations/2026/12/21/01a296d3-0600-78c0-a6e9-f469a32c7b92` 的 `summary.json` 仍是旧历史数据，未更新到本轮 fast40/fast49；`live.mjs 58387` 未运行。

### 子代理故障（阻塞并行工作）

- 本轮多次尝试启动子代理均失败：`Cannot start subagent: Model unavailable / 模型不存在或不可用 [reason=model-not-found; selection=magpie/tokenboo/deepseek-v4.1-flash-1017-free]`。即使会话主模型已切到 `magpie/tokenboo/deepseek-v4.1-flash-1214[-flex]`、主模型改为“跟随主模型”，当前 ZCode 进程仍向子代理请求旧的 `...flash-1017-free`。本地 `~/.zcode/v2/provider_config.json` 已只剩 `1214`/`1214-flex`，说明是当前会话进程缓存/绑定未刷新，需重启 ZCode 会话或应用后重新尝试。所有并行子代理任务因此改由主代理串行推进。
