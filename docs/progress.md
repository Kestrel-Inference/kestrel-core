# 开发进度与 Linux 验证

2026-12-21。七个仓库使用同级目录，各自跟踪 `main`。本轮以核心仓 `10ba908` 和同级仓工作树为准。开工前先读[核心工程约定](../AGENTS.md)中的「Java 式分层与 Rust 代码组织」，再读待修改仓的 `AGENTS.md`。

## 推理窗口与诊断

服务和文本生成命令默认使用协议声明的窗口。显式上下文上限取配置与模型声明的较小值。请求未指定输出预算时，按实际渲染和分词后的剩余容量计算，显式零保留。原始 ID 生成没有协议和默认停止词，注意显式设置停止 ID。参见 [Glimmer 单卡实测](glimmer-performance.md)。

## 架构与接口

- HTTP 与 SSE 共用请求准备和入队逻辑。模型加载与批次准入分别归服务工作线程的加载配置和调度策略。四个模型包将 ABI 媒体借用、聊天渲染与双缓冲写回从通用辅助代码中独立出来，保持 v1.0 C ABI。
- Glimmer 按加载规划、资源分配、预填充、前向、推测解码和视觉投影组织代码。Rust 加载入口改用 `GlimmerLoadConfig` 和 `WeightSource`，同步迁移仓内调用方。预算覆盖常驻、强制流式、自动分层、显式上限、容量不足和未报告容量。
- 核心的视觉预处理按解码、缩放、补丁、批次与旋转表拆分。KV 写入前验证逻辑范围和物理槽号。CPU 专家池分离布局检查与缓存执行。跨仓职责见[架构说明](architecture.md)。
- Qwen4 统一使用 `Qwen4Model::load` 和 `Qwen4LoadConfig`。DFlash2 运行时归核心，预算包括草稿工作区和每槽环形 KV。
- 稠密模型按阶段布局、工作区和前向过程拆分。Mistral5 在加载时校验并转换设备参数，前向与分层专家共用结果。Qwen4 分开处理 KV 写入规划、按页调入和专家调度。
- 修正 E5M2 小数值编码时的移位溢出，并逐个验证 E4M3 和 E5M2 的舍入中点。补充 KV 槽位、分块标度、M-RoPE 分段和 FP32 配置范围的回归用例。显式配置零和非零值下溢分别处理。
- 稠密模型与 DFlash2 共用旋转表，并在加载时计算注意力缩放。DFlash2 拒绝溢出的头宽乘积。CPU 的常驻权重与专家槽共用行投影接口，Mistral5 在批次内复用临时缓冲区。跨上下文的流在输出写入前被拒绝。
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

额外 Clippy 探针最初为 623 项。本轮从 533 项先降至 173 项，复核后再减少 131 项，剩 39 项。参数过多由 143 降至 10，认知复杂度由 27 降至 0，长函数由 106 降至 0，可能截断的转换由 257 降至 29。计数按源码中的转换位置统计，复用舍入规则后各个张量仍在规定位置写回 FP32。保留的十个 Rust 接口由固定标签和本地联调共用。[逐项复核记录](probe-review.md)列出每个位置和保留依据。[探针上限](../scripts/probes/limits.txt)按实测数收紧。下表四列分别统计超过 6 个参数、认知复杂度超过 15、超过 120 行和可能截断的转换。浮点比较、引用计数指针克隆和冗余克隆均为零。NVIDIA 单独运行 Clang-Tidy。

| 仓库 | 参数 | 复杂度 | 行数 | 截断 |
|---|---:|---:|---:|---:|
| kestrel-core | 10 | 0 | 0 | 18 |
| kestrel-backend-cpu | 0 | 0 | 0 | 2 |
| kestrel-model-glimmer | 0 | 0 | 0 | 7 |
| kestrel-model-mistral5 | 0 | 0 | 0 | 2 |
| kestrel-model-qwen38 | 0 | 0 | 0 | 0 |
| kestrel-model-qwen4 | 0 | 0 | 0 | 0 |
| 合计 | 10 | 0 | 0 | 29 |

完整检查命令和插件环境见[交付说明](delivery.md)。

## 在 Mac 上接续

准备 Git、Rustup、Bash、ripgrep 和 Xcode Command Line Tools。核心仓的 `rust-toolchain.toml` 锁定 Rust 1.99.1、rustfmt 和 Clippy。下面从已克隆的 `kestrel-core` 根目录执行，已有的同级仓请先确认位于 `main` 并快进更新。

```bash
for repo in kestrel-backend-{cpu,nvidia} kestrel-model-{glimmer,mistral5,qwen38,qwen4}; do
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

- 七仓 `check.sh --all` 通过，Rust 测试通过 1,723 项，含 12 项补跑。常规测试标记忽略的 77 项中，连同后续专项共补跑 41 项，另有 36 项未跑，涉及外部权重、图捕获和专项插件等场景。五仓本地依赖联调通过 757 项，和独立构建有重复。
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

## 2026-12-22 续作：已落地的优化与实测

本节改动当前全部位于本地工作树（未提交、未推送）。

### 已落地改动

- **kestrel-model-qwen4**
  - 回滚快照/恢复按 `used_tokens` 只复制 indexer pooled 有效组；每个 active slot 的 pooled shadow 随快照边界惰性分配（1400 token 约 0.85 MiB，原固定 640 MiB），删除 snapshot/restore 的 `stream.sync()`，reset 时释放该 slot 的 pooled shadow。
  - Expert offload：`LayerResident` 保存持久 device slot table，`upload_layer_slots` 仅在该层映射 dirty（安装/被其它层驱逐/失败移除）时从 cache 重建并上传；删除逐层 `upload_slots`/`publish_residency` 与 `moe_publish` 阶段，新增 `moe_slots`。
  - DFlash 自动跳过的 `offloaded` 判定改为仅对实际 offload 生效（无 offload/未报告 VRAM 的 CPU 设备不再误禁用 draft）；新增 `forceDflash2=true` 选项在 offload 场景强制启用 draft。
  - speculative 修复：verify 行数受剩余输出预算限制；接受/提交链在 stop 或长度上限处截断，terminal token 不再写入 KV 或前缀快照（修复 `qwen4_dflash2_terminal_rows_do_not_publish_a_partial_prefix` 既有失败）；`verification_len==1` 轮跳过 draft 与快照；`temperature>0 && top_k==1` 的 draft 按 greedy 处理。
- **kestrel-backend-nvidia**
  - `kernels_dflash2.cu`：top-k 改为单次词表扫描的每线程 register top-16 + warp/block 归并（k>16 用 shared fallback），保持 NaN/相等/`-0.0` 语义；draft attention 新增 `head_dim=128` 快速路径（按 token×kv_head×2-head slice 分 block，18 warp 拆 key 窗口、共享 K/V、向量化加载、online softmax 确定性归并）及通用 fallback。
  - `ops_dflash2.cpp`：`run_topk` 共享内存校验同步新公式（k<=16 固定 2 KiB；k>16 按设备上限降线程，sm_120 实测最大 k=395）。
  - ABI：新增 `KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED=(1<<1)`，受信 draft 路径跳过 attention positions 与 selector candidates/uniforms 的主机 D2H 校验；未知 flag（含 `1`）仍返回 INVALID_ARG。两份 C 头同步更新，conformance 协议测试增补 flags=2/3 断言。
- **kestrel-core**：dflash2 runtime 改用 prevalidated 调用；ext crate 常量/安全 wrapper；架构文档补充回滚与 prevalidated 说明。

### RTX 5060 Ti 16 GiB 实测（同一 `review1.request`：1401 输入 token、93 输出，greedy）

| 运行 | 配置 | TTFT | Decode | tok/s | spec（轮/提出/接受/验证/裁剪） | misses / 上传 | slots |
|---|---|---:|---:|---:|---|---:|---:|
| fast40 | 非投机旧基线：denseQuant=w4, chunk=2048, disableDflash2, reserve=0 | 4.280 s | 1.425 s | 64.56 | — | 9,731 / 17.22 GB | 6,838 |
| fast49 | DFlash W4 旧基线（默认 reserve512） | 4.346 s | 3.662 s | 25.13 | 32/171/62/203/109 | 11,292 / 19.98 GB | 6,125 |
| fast51 | 新内核+回滚+同步修复，forceDflash2，默认 reserve512 | 4.348 s | 3.175 s | 28.98 | 33/178/60/211/118 | 11,315 / 20.02 GB | 6,125 |
| fast52 | fast51 + `vramReserveBytes=0`（回滚 shadow 缩小后可行） | 4.341 s | 3.043 s | 30.24 | 33/178/60/211/118 | 10,869 / 19.23 GB | 6,428 |
| fast53 | 非投机：disableDflash2 + reserve=0 | 4.287 s | 1.426 s | 64.52 | — | 9,731 / 17.22 GB | 6,838 |
| fast54 | fast52 + `prefixStateSlots=0` | 4.194 s | 3.144 s | 29.26 | 29/203/64/232/139 | 10,783 / 19.08 GB | 6,452 |
| fast55 | fast52 + `verification_len==1` 跳过 draft/snapshot | 4.345 s | 3.036 s | 30.30 | 33/178/60/211/118 | 10,869 / 19.23 GB | 6,428 |

- fast52 峰值显存约 14,896 MiB（无 OOM），fast55 同配置大规模输出正常；各轮回答连贯。DFlash 解码较旧基线提升约 20.6%，但仍慢于非投机 64.5 tok/s（默认自动跳过 draft）。
- 独立 CUDA 微基准（RTX 5060 Ti）：top-k rows=7/vocab=248320/k=16 从 2386/2440 µs 降至 61/60 µs（F32/BF16）；draft attention tokens=8/ring=2064/nq16/nkv2/d128/window2047 从 954/1100 µs 降至 49/41 µs（F32/BF16，~1408 keys）。
- 验证：本地 `bash scripts/check.sh --all` 通过（guardrails、Rust 测试、CPU conformance 23 项）；远端 NVIDIA 插件构建通过、GPU conformance 23/23 通过、`abi_protocol_dflash2`（含新 flags 断言）通过；远端 `clang-tidy-23` 对新改文件通过，全仓仍有 `kernels_moe.cu`/`nvfp4_mma.cuh` 的 4 条既有 clang-analyzer 误报（未改这些文件）。

### 研究结论与后续方向

- 面板“3.0 ×8”是 **PCIe 3.0 ×8**（非量化格式）：同口径单卡 RTX 5060 Ti 16 GB 目标为 **7,752.7 / 8,249.8 / 295.5**；9,896.7 / 10,554 / 395 是 PCIe 5.0 ×8 且超频（+250 MHz core / +3000 MHz mem）的 Basalt v0.10.0 社区成绩。Basalt 协议：decode 三 fixture（conv/struct/prose，38/98/19 提示，max_new 1200/8192/1200，token 加权，同进程顺序）；prefill 16K/64K 实际为 16,676/66,617 token（4 个随机 nonce）；`max_context=66661`、`kv int8`、DFlash 默认开、每个 session 新进程。当前 1401-token 短请求不能直接对齐面板。
- DFlash 仍慢的根因：verify 8 行导致每轮约 330–350 个专家未命中（decode 阶段共 10.8k misses/19.2GB，PCIe 地板 ~30 ms/token）；24/32 轮发生 rollback re-forward，占 target stage 时间约 25%；target 路径仍有 ~80 次/轮主机校验同步；draft 接受率 36% 低于参考（RadixArk 卡在 pooled greedy 约 52%/proposal；MT-Bench 约 29%），主因疑为 W4 draft/目标 dense 数值（denseQuant=w4 含 lm_head）及 prefix 边界裁剪（平均 5.39 proposal/轮 vs 7）。
- 建议优先级：① 试 `dflash2DenseQuant=w8`/目标 `denseQuant=w8` + `prefixStateSlots=0` 做接受率 A/B；verify 长度按置信度/代价自适应（回归 `q_probs`/staircase）；② 内存/槽位：draft Native 权重（含 selector codebook）经 `api_prepare_weight` 的 `KESTREL_QUANT_NONE` 分支实际转换为 FP32 存储（CPU/NVIDIA 后端一致），planner 按 F32 记账是正确的，不能按 compute dtype 缩减；rollback shadow 约 62 MiB 仍未计入预算；基准用 `max_context=66,661` 可省 indexer pooled 约 600 MiB（+~350 slots）；③ 去掉 qwen4 其余多 token 校验同步（GDN/QSA/RoPE/KV write/PLE 约 80 次/轮）、pinned+异步专家上传/双缓冲、增大 `prefillChunkTokens`（现 2048 会导致 16K/64K prompt 每 chunk 重传约 18 GB）；④ engine 非 stage 开销：logits buffer 复用、re-forward hidden-only、block table 按需缩容（当前 65,536 项≈256KB/forward 同步上传）；⑤ HC pre 融合、GDN/QSA 内核、m=9..16 W4 小批量路径、多 CTA 采样与 offload 下 CUDA graph 适用性。

## 2026-12-22 第二轮：同机 Basalt 目标、Qwen4 同步清理与同协议实测

### 同机 Basalt 实测目标

- 官方 pack `Qwen4-35B-A3B-NVFP4.basalt`（34,384,266,513 字节，SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`）从 hf-mirror 下载到远端 `/home/milo/basalt-target-run/models/`。
- 硬件与 Basalt `basalt-bench --community` 实测：RTX 5060 Ti 16 GiB（PCIe 3.0 ×8，H2D 7.1 GB/s）、AMD Ryzen 7 3700X 8 核（无 AVX-512，走 AVX-2 内核）、63 GiB RAM（34.1 GB/s）。Basalt v0.10.0 build `a4cfc94f79`，引擎命令 `basalt --serve --model Qwen4-35B-A3B-NVFP4.basalt --gpu 0 --max-context 66661 --kv int8`，默认单槽、DFlash2 开、`--ple-io direct`、6973 VRAM 专家槽（11.49 GiB）+ 主机 14.58 GiB pinned 专家。
- 3 次独立冷跑（每次 3 个新进程）平均 ± 标准差：
  - **prefill 16K 7,680.1 ± 20.7 tok/s（2.2 s）；prefill 64K 8,338.2 ± 4.3 tok/s（8.0 s）**
  - **decode 合计 335.4 ± 4.7 tok/s**（9,258–9,630 tokens / 27.2–29.1 s）；conv 210.7 ± 7.1、struct 444.8 ± 2.4、prose 168.7 ± 4.5 tok/s
  - 接受率 conv 60.3% / struct 92.7% / prose 49.6%；平均 draft len 2.9 / 6.9 / 2.1；峰值显存 15,288 MiB，168 W，SM 2820 MHz。
  - fixture 细节：`.ids` 为逗号分隔 token 行；prefill.ids 三行顺序为 before(6)/body(16,647)/after(19)，16K=6+4 nonce+16,647+19=16,676、64K body 66,588→66,617；decode conv/struct/prose max_new 1200/8192/1200，温度 0.6/0/0.6，采样 `top_p=0.95 top_k=20`，community 无 seed（采样 fixture 会因时钟 seed 提前 EOS，故 token 数与聚合值有波动）。
- 同一 `review1.request`（1401 token、greedy）Basalt 结果：prompt 653.8 ms（2,142.9 tok/s），decode 58 tokens / 375.6 ms = 154.4 tok/s（18 窗，接受 42/66=63.6%，draft_len 3.2）；输出 58 token 即停（pack 量化与原 ModelOpt 不同，输出文本不同）。Kestrel 同题 93 输出。
- 基准脚本与结果：`/home/milo/kestrel-target-run/run_kestrel_protocol.py`、fixtures、`results/community-run{1..3}/`、`results/metrics_summary.json`。

### 本轮继续落地

- qwen4 扩展 ABI 新增 `KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED=(1<<1)`：GDN `gdn_core`、PLE `ple_forward`/`ple_forward_embedded`、QSA `qsa_indexer`/`qsa_attention` 在受信调用跳过设备元数据 D2H 校验与 `stream_synchronize`（Rust `validate_forward_input` 已覆盖这些不变量；CPU 后端不接受 bit1 时安全 wrapper 自动回退旧路径，NVIDIA 合法输入直接走 prevalidated 路径）。两份 C 头、Rust 镜像/协议测试同步；RoPE/kv_cache_write 校验同步仍待核心 ABI 层处理。
- `kestrel-dflash2-ext` 的 prevalidated wrapper 增加同样的 bit 回退重试，保证 CPU 测试链路可运行。
- 发布标签兼容：qwen4 新增可选 Cargo feature `prevalidated-inputs`，新版调用放在该 feature 下；`scripts/linked.sh` 自动开启，直接按 `v1.0.0` 发布标签构建默认关闭（两者本地均通过测试）。
- qwen4 engine：`forward_hidden_only` 用于 DFlash 回滚 re-forward（跳过 lm_head 与 logits 分配）；block table 上限按每批 `prompt_len + max_new_tokens` 收紧（metadata 同步上传从 ~256 KiB 降到按实际 token/block 数）；新增 `draftVerifyRows` 选项（验证行数可调，默认整块）；`verification_len==1` 跳过 draft 与快照；早停/长度截断终端 token 不进入 KV/前缀。
- NVIDIA：`gemm_quant_gemv_batch_kernel` 扩展到 m=9..16（F32/F16/BF16，覆盖 prefill 尾块与 verify 9..16 行）；DFlash context tap 分块 `CONTEXT_CHUNK` 64→256。
- 内存规划复核：draft Native 权重（含 selector codebook）经 `api_prepare_weight` 的 `KESTREL_QUANT_NONE` 分支实际转 FP32 存储（CPU/NVIDIA 一致），原 planner 按 F32 记账正确，已撤回按 compute dtype 缩减的错误改动；rollback shadow（~62 MiB/active slot，pooled 随边界增长）仍未计入预算。

### 同协议 Kestrel 实测（当前工作树构建，RTX 5060 Ti / PCIe 3.0 ×8）

- **Prefill 16K**（16676 prompt + 32 output，max_context 16720，非投机，denseQuant=w4，prefix0，reserve0，chunk=2048）：请求 65.36 s，TTFT 64.58 s，**258.3 tok/s**（9 chunk，专家 misses 23,806 / upload 42.1 GB）。Basalt 7,680 tok/s → 达成 3.4%，差约 **29.7×**。同一配置 `prefillChunkTokens=4096` 在首 chunk 上传约 242 个专家后返回 HTTP 400 `engine_generate KESTREL_ERR_INTERNAL`（0.4 s，未定位），8192 同样失败；2048 可完成。
- **Decode 三 fixture**（非投机，prefix0，reserve0，chunk2048，max_context 8306，同一进程顺序 conv→struct→prose）：
  - conv 38+1200：TTFT 1.22 s，decode 19.48 s，**61.55 tok/s**（Basalt 210.7）
  - struct 98+7630（模型 stop）：TTFT 0.84 s，decode 104.79 s，**72.80 tok/s**（Basalt 444.8）
  - prose 19+1200：TTFT 0.31 s，decode 19.49 s，**61.53 tok/s**（Basalt 168.7）
  - 合计 10,030 tokens / 143.76 s = **69.75 tok/s**（Basalt 335.4 → 达成 20.8%，差 **4.8×**；按 Basalt 兼容公式 69.76 tok/s）
- **同题 `review1.request`（最新构建）**：fast56 DFlash（force, reserve0, prefix 默认）decode 3.013 s / 92 intervals = **30.53 tok/s**，31 轮/提出171/接受62/验证202/裁剪109，TTFT 4.419 s（chunk2 由旧 149 ms 降至 118 ms），93 输出；fast57 非投机（disableDflash2, reserve0）TTFT 4.237 s（chunk2 85 ms），但 m=9..16 尾块内核改变了舍入，输出变为 95 tokens，decode 58.0 tok/s（p50 13.88 ms，p95 58.9 ms 有突发）。
- **DFlash 同协议 decode（进行后终止）**：conv 38+1200 完成，wall 121.45 s，decode 120.23 s = **9.97 tok/s**；统计为 **1189 轮 / 提出 8295 / 接受 10（0.12%）/ 验证 9484 / 裁剪 8285**，专家 misses 35,246 / 上传 62.37 GB，p50 100 ms/轮。struct（98 输入，greedy，max_new 8192）进行到 1344 token 时约 14.2 tok/s（7630 预计 >9 分钟，已中止）；prose 未跑。发现：temperature>0 的投机验证仍走主机 `verify_speculative_rows`（每行下载 8×248k logits 并在 CPU 对 248k 概率排序），且当前 top_p=0.95/top_k=20 下 draft selector 分布与目标截断分布严重失配（接受 10/8295），需下一步修复 sampled speculative 路径。非投机同 fixture 正常（61.5–72.8 tok/s）。
- 新增诊断：`prefill_16k` chunk4096/8192 失败为 HTTP 400 `engine_generate KESTREL_ERR_INTERNAL`（首 chunk 上传约 242 专家后 0.4 s 内失败，2048 可完成），待定位；本轮未修复。

## 2026-12-22 第三轮：Wave1 集成、BF16 默认修复与同机 profiling

本节全部改动仍未提交/推送，工作树跨三仓。

### 关键根因与修复

- **默认 compute dtype 实为 F16**：core planner 的 `FLOAT_DTYPES` 顺序为 `[F16, BF16, F32]`，而 server 未指定 `--compute-dtype` 时 raw=0→`None`；Qwen4 绝大多数新内核（FP4/W4A8/small-batch MMA 等）仅启用 BF16，且 DFlash 在 F16 下 greedy 接受率为 0（BF16 下 review1 greedy 40/92 接受）。已改 `qwen4/engine/load_plan.rs`：未指定时优先 BF16（设备不支持再回退），并在 `PlanRequest.preferred_dtype` 传入选定 dtype（此前传 `config.compute_dtype=None` 导致 planner 仍选 F16）；显式 F16/F32 仍按请求工作。
- **chunk4096/8192 失败根因是 GPU OOM**：C 子代理定位 PLE stream workspace（4096 时约960MiB）与 hyper_connection_pre（8192 约545MiB）超出模型加载后约1367MiB 空闲显存；通过 host 端 PLE≤~271/ HC≤~1008 token 分块（保持 conv_state 顺序）与 Qwen4 workspace 合并别名（4096:534→297MiB；16384:2138→1187MiB）解决。实测 `prefillChunkTokens=16384` 16K prompt 成功（2 chunks:16384+292）；chunk4096 也可完成。
- **DFlash 采样/接受率**：E 子代理清理临时 `KESTREL_DBG_SPEC`/`KESTREL_DBG_TP` 调试钩子；`spec_sampling.rs` 新增有界 top_k 稀疏精确目标分布（单次词表扫描 + 有界最小堆，不分配/排序全词表 f64），保持 top_p/top_k/边界 tie/NaN/±inf 语义与回退；单测通过。实测 BF16 下 sampled conv 15轮/提出92/接受24（26%），greedy conv 16轮/接受23/102（22.5%）；review1 greedy 45轮/提出315/接受80（25.4%）。
- **ABI prevalidated 扩展**：C 子代理补齐 rope/kv_cache_write/embedding_lookup/paged_attention_prefill/decode 的 `INPUTS_PREVALIDATED` bit1，跳过逐 token D2H 校验与同步；safe wrapper 对旧/CPU 后端 INVALID_ARG/UNSUPPORTED 自动 flags=0 重试；qwen4 调用点由 `prevalidated-inputs` feature 控制，兼容 published v1.0.0 构建。
- **NVIDIA backend（Wave1 已落地）**：
  - A：重写 `kernels_moe.cu` BF16 MMA 分组/small-batch 内核（weight-stationary token tile、shared W4 统一路径、两段 BF16 精度拆分）；合成基准 prefill4096 ~9.43s→624ms，m1 3.02→2.11ms，m8 19.4→11.77ms。
  - B：`kernels_gdn_fast.cu` token-parallel GDN prefill（1024 token chunk，~1.8x）；`kernels_hc.cu` HC pre/post 融合 FP16 MMA/W4 decode（HC pre 1401token 4.4ms→0.68ms/layer）；`kernels_ple.cu` 官方 geometry 融合 PLE（1401token 24–37x）。
  - D：`kernels_qsa.cu` 拆分 indexer select、GQA-shared decode attention、8-query union BF16/FP16 MMA prefill；prefill1401ctx8192 QSA attn 10L 640ms→65ms；decode QSA ~3x。
  - F：`kernels_quant.cu` W4A8 BF16 prefill pipeline（128x128x64, int8 MMA；大 shape1.6x，lm_head1.8x）、小N阈值 m≥17、块缩放 GEMV 重写（decode dense ~1.5–3x）；`kernels_sample.cu` 1024线程合并两遍采样（rows1 top_p 3.03→0.95ms，greedy 0.145→0.042ms）。
  - G：新增 `kernels_fp4.cu/h` sm_120a block-scaled NVFP4 W4A4（`mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X`）quantizer/GEMM/grouped MoE；随机 shape位精确，核心 MoE full4096 40L 128.6ms（~64 TF），64MB chunked ~370ms；已集成到 `ops_moe.cpp`/`kernels_moe.cu`（BF16+NVFP4 pool grouped prompt路径，shared W4 仍走原 BF16 路径，scratch helper，`fp4_mma_available` 非 sm_120a 安全回退），backend 以 `KESTREL_NVIDIA_ARCH=sm_120a` 构建通过。
- **local 修复/验证**：`prefillChunkTokens=4096` 已成功（旧 plugin 262tok/s）；GPU conformance 23/23 在新 sm_120a 插件通过（含 CPU fallback/prevalidated）。Wave1 结构改动尚未跑完整本地 `check.sh --all`/linked Rust 测试（待 Wave2 合入后统一跑，已确认 E 清理 debug 后 fmt 阻塞解除）。

### Wave1 实测（RTX 5060 Ti 16GiB，BF16默认，FP4 prompt 已集成，sm_120a 插件）

- **16K prefill**（protocol runner，prompt16676，max_context16720，denseQuant=w4，chunk=16384，prefix0，reserve0，disableDflash2）：TTFT **8.847s = 1,885.7 tok/s**（wall 9.436s，2 chunks 16384+292），较旧 258 tok/s 提升 7.3×；距 Basalt 同机 7,680 tok/s 仍差 4.07×。首 chunk 上传 9,127 专家/16.15GB（install 2.462s），第二 chunk 上传 1,072 专家/1.90GB。
- 16K 首 chunk stage：`moe` 4.608s（install 2.462、forward 1.823、route 0.290、select 0.021、slots 0.003）；`attention_indexed` 1.168s（attn_core 0.774、indexer 0.279、out 0.171、paged_or_qsa 0.493）；`attention_linear` 1.556s（gdn_proj 0.604、gdn_core 0.720、gdn_out 0.232）；`ple_hc_pre` 0.457s；`moe_hc_pre` 0.463s；`moe_hc_post` 0.075s；`attn_proj` 0.223s。
- 4096 profile（BF16 默认，FP4）：TTFT **3.65s**（旧 F16 13.45s；旧 BF16 4.23s）；MoE forward 462ms（64MB 内部 chunk727，尚未放大预算），install 2.262s，attention_indexed 188ms，attention_linear 369ms，ple_hc_pre 117ms，hc_pre 117ms。
- **review1 BF16**（1401 prompt+40/93+ decode，prefix0/reserve0/chunk2048）：非投机 TTFT ~1.55s，decode ~49–53 tok/s；DFlash force greedy TTFT 3.089s，decode 3.949s / 125输出 = 31.4 tok/s，45轮/提出315/接受80/验证360/裁剪235；sampled conv40（t0.6,p.95,k20）TTFT 0.115s（热缓存），decode 0.982s = 39.7 tok/s，15轮/提出92/接受24。DFlash 仍慢于非投机，需减少 round 延迟并提升接受率。

### Basalt 同机架构 profiling 结论（H 子代理 LD_PRELOAD 驱动拦截）

- 官方社区 16K prompt 整块 chunk65536（非逐块），borrow 5073 个 cache slots（8.36GiB）作 prompt workspace，6,973–6,974 VRAM 专家槽（11.49GiB）+ 其余 pinned RAM；10,240-6,974≈3,267 专家（5.8GB）经 PCIe 异步流式传输并与计算重叠；因此 16K 2.17s。
- 解码：为窗口宽度 T=1..8 各捕获全 40 层 CUDA graph（579/741 nodes），337 次 PDL 启动/图；device-planned MoE tail（route→gate_up_tma→down_tma→dm_wait→dm_combine），未命中极少（98–99% hit），CPU wait仅0.08–0.67ms/window，异步 swap 14 swaps/round cap；W4A16 TMA expert GEMM grid36/108、27–80KB SMEM；约400/741节点为 E4M3 `hc_fp8_mix`；QSA 融合 int8-KV verify_attn/merge/q_post；输出头 int8 bit-plane 509MB（i8p_screen/i8p_rows）；greedy sampler cluster grid(8,W)1024；`--kv int8` codes+fp16 scales/64。
- DFlash：draft 头评分仅40,282候选词+1,024 context rows（非全248k），selector 用 target-head top16；5 tap layers；verify 一次全窗口；warmup 启动时两次内部 prompt 约3841 tokens（不计入社区计时）。

### Wave2（进行中）

已并行派发 6 个 wave2 子代理：①qwen4 offload 启动 preload/缓存策略/workspace 内存（目标16K上传降至~7GB、释放槽位）；②backend prompt MoE/FP4 工作区提升+融合 quantized-mid+route/small-batch m1–8；③GDN 预填充/proj dense/小批量 GEMM/采样；④QSA/HC/PLE 预填充与解码内核；⑤DFlash 接受率与 round 延迟（draft vocab 等）；⑥KV int8 设备缓存与 attention 内存/速度。


## 2026-12-22 第四轮：Wave2/3 集成、真实全 prompt 与剩余瓶颈

本节改动仍未提交/推送。全部为同机 RTX 5060 Ti 16GiB、BF16、sm_120a 实测；早期 16K 快速脚本只截取前 16384 token，官方 fixture 实际 16,676 token，已改为全 prompt 单 chunk（`prefillChunkTokens >= prompt_tokens`）并修正对比。

### 已合入并实测的优化

- **Shared expert 融合 NVFP4**：`kernels_fp4` 融合 gate_up/mid/down 增加 shared 行；`denseQuant=nvfp4` 白名单补 shared expert（HF/GGUF）。16K prefill 3.92→3.75s；GPU conformance 23/23。
- **QSA 直接 selected per-query TC 路径**（`kernels_qsa.cu`/`ops_qsa.cpp`）：固定 33.7KB SMEM、无 context bitmap，16K attention core 756→372ms/10L（2.03x），64K 10.1s→3.15s/10L（3.21x），精度 BF16 maxabs≤0.004；保留 KV int8 分发 hook。
- **QSA indexer tensor-core scoring + finish**：16K indexer select 21.4ms→3.56ms/call（6x，总 217→38ms/10L）；64K select 4.63s→0.44s/10L；selected 0.005% 边界差异，输出精度 nbad=0。
- **FP4 MoE 预填充/解码**：M-tile split、shared 独立 launch、gate_up assignment 缓存、down 全 A 驻留 SMEM、half partial 融合、single-launch grouping；16K MoE forward 20.57→9.31ms/layer（2.21x），真实16K e2e 3.15s（单chunk前16384）；decode m8 0.32→0.30ms/layer、m16 0.63→0.58ms/layer；精度不变，conformance 23/23。
- **HC3**：多 token BF16/F16 HC pre 大路径（W4/W8 预解码、BM96 BK64 cp.async、inject 融合）、小 token up+mix MMA、vectorized hc_post；16K HC stage 823→632ms（-23%），decode verify8 hc_pre 35.8→26.8us；输出一致，conformance 23/23。
- **GDN4/dense small-M**：W4/W8 register-direct small-M GEMM（m1..16）、tiny-N kernel、GDN fused lane recurrence；W4 qkv m7 31.6→13.7us，W8 out m7 148.5→8.5us，GDN core m7 15.3→10.2us；fixture baseline33.5/70.7/33.5/34.8→50.7/101.5/50.7/54.3 tok/s（GDN4 插件），conformance 23/23。
- **DFlash Spec3**：verify 捕获 repair 输入、kept>=2 只 replay GDN/indexer/PLE conv 状态、无需整层 re-forward；持久 VerifyScratch 去掉 malloc/memset/sync；sampled 默认 verify rows=4（proposals3），greedy 自适应；draft propose window/prevalidated 调用；fixture conv38→49.6、prose47.5→65.0、struct99.4→108.7、review1 37.2→50.1 tok/s（对应插件），greedy struct/prose 输出保持。
- **DecodeOffload**：全局池 LRU 顺序与校准强度先验排序、未来层保护阈值16、preload 满预算；struct prefill/decode misses 2510→1538 / 1090→958，fixture约 +2-4%，chunk2048 16K upload75.5→44.3GB、64K 324.7→178.9GB。**注意**：满预算 preload 移除了预填充 transient 槽导致大 prompt `moe_prefetch` 失效、on-demand install 暴露（16K单chunk回退约0.6s）；正改为按 max_context>16K 条件保留 transient 槽。
- **内存规划**：长 prompt（>32K tokens）自动 workspace reserve 提升至 80KiB/token 封顶5GiB；64K 单chunk（chunk=66617，无需显式 reserve）可完成，16K用 chunk≥16676 单chunk可完成。`spec_sampling_tests.rs` 948行拆分为两个<800行文件，守卫通过。

### 当前实测（最新已同步插件/qwen4，仍含部分未合入 wave5）

- **官方 16K prompt 全 16,676 token**：单 chunk17000 **3.21s = 5,196 tok/s**（Basalt 7,680，差 1.48×）；注意 DecodeOffload 满 preload 后该值回退到约 3.84s，待条件 transient 槽修复恢复/提升。
- **官方 64K prompt 全 66,617 token**：单 chunk66617 **13.17s = 5,058 tok/s**（Basalt 8,338，差 1.65×）；较旧 chunk16384 27.5-28.4s 提升 >2.1×。
- **64K 单chunk stage profile**（profile=stages 带同步，总13.2s）：attention_indexed 3.52s（core2.37含paged_or_qsa1.61、indexer0.75、out0.52）；attention_linear2.81s（gdn_core1.22、gdn_proj1.17、gdn_out0.41）；attn_proj0.63s；moe4.10s（forward1.82、install2.02/12.67GB、route0.13、select0.09；prefetch因满preload无transient槽仅1.8ms）；HC/PLE2.66s（moe_hc_pre1.20、ple_hc_pre1.21、post0.26）；其余~0.15s。
- **Decode快速 fixture**（denseQuant=w4, forceDflash2, prefix0, chunk2048, reserve0）：conv_sampled40 **58.7 tok/s**、struct_greedy60 **107.0 tok/s**（49/65 accepted）、prose_sampled40 **50.6 tok/s**、conv_greedy40 57.1 tok/s；目标 210.7/444.8/168.7，仍差约3.6-4.2×。

### 进行中（wave5子代理）

- QSA3：64K/16K int8-KV 直读路径与 attention K/V 复用以继续压缩 direct attention 3.15s/10L（float direct已内存/L2 bound）。
- HC3：E4M3/FP8 mixed HC streams 降 HBM 带宽（目标 HC 16K<0.35s、64K约1.2s）。
- GDN4：prefill GDN/proj/out 与 dense 投影（64K attention_linear 2.81s），以及 W8/LM-head 精度-接受率 A/B（W8 dense 未提升 struct 接受且 TTFT更慢，已测）。
- DecodeFast：decode verify 每轮延迟（当前 struct 55ms/round vs 目标~16ms）的 host sync/专家安装/attention+MoE 融合与 CUDA graph/device slot table 方向；先修复条件 preload transient 槽以恢复 prefill overlap。


## 2026-12-22 第五轮：预填充突破与 decode 架构瓶颈

- 条件 preload transient 槽（max_context>16384 保留一层256槽）：修复满 preload 导致大 prompt 无 prefetch 槽、install 暴露问题。官方完整 prompt 单 chunk：
  - 16K (16,676 tokens, chunk17000, denseQuant=nvfp4, disableVision=true)：**2.58 s = 6,468 tok/s**（Basalt 7,680，差1.19×）；不 disableVision 3.03→2.85s。
  - 64K (66,617 tokens, chunk66617, disableVision=true)：**10.46 s = 6,374 tok/s**（Basalt 8,338，差1.31×）。
- GDN prefill fused kernel（registers state, cp.async QKV, fuse conv/norm/recurrence/gate + f2132 epilogue, remove51MB workspace/host sync）：16K attention_linear 690→625ms，64K2.81→2.53s。
- Dense NVFP4 128×128 BM/BN kernel（144-160TF vs109）：16K dense stages -10~-22%（attn_proj/out, gdn_proj/out），64K gdn_proj-22%/gdn_out-19%；全栈16K 3.03→2.85→2.58（含novis）、64K11.15→10.46（novis）。
- Draft selector codebook W8（legacy checkpoint 非packed时默认W8，显式Native保留F32）：max_slots 5865→6080（+215）；greedy fixtures 输出hash全部一致，review1 49.7→54.7 tok/s，conv sampled200长跑62→69 tok/s。disableVision=true text-only可再得~7083 slots（>Basalt6973）。planner审计：vision dense F32占1.69GB，其余估算准确，`kvQuant=int8`/draft W4会改变greedy输出或降低速度，未采纳。
- Decode async upload：backend batch upload改为验证后pinned staging/async cudaMemcpyAsync返回（保留sync fallback），qwen4 prefetch增加upload_done事件等待；但顺序依赖使struct关键路径基本不变（conv长跑+12%来自host sync减少）。当前全栈decode fixture (disableVision+W8)：conv67.4、struct quick122、prose59.8 tok/s；struct400 tokens **203 tok/s（37.8ms/round，acceptance95.3%）**，目标445还需~2.2×。
- Decode steady根因：struct400累计hits76700/misses2999（含prefill1141，decode约35.7 misses/round ≈9ms/round PCIe），其余compute+launch~29ms/round；cache命中已是first-touch compulsory miss主导，LRU/预测无效；需要device-planned/overlap/融合或更大槽位/工作集覆盖。
- QSA int8 direct kernel最终64K microbench180ms/layer（vsf314），但真实e2e kvQuant=int8 64K13.35 vs float13.17，16K3.87，且改变greedy hash；保持默认float direct。
- QSA decode indexer TC small-token grid：verify8 seq8000 indexer34→22.8us（-33%）；fixture +0.5-0.8ms/round，输出一致。
- 本地 qwen4 lib 273 passed / dflash2 26 passed；guardrails通过；远端GPU conformance23/23。
- Wave6 并行子代理：DecodeFast（resident/missing MoE split + graph/host）、MoE5（小T融合/预填充MoE）、Dense5第二轮（W4A8预量化/NVFP4 TMA多stage）、QSA3（64K finish免排序/直读）、GDNHC6（decode小T与HC/PLE预填充）。

## 2026-12-22 第六轮：Wave6–8 集成与官方全协议实测（仍未达标）

### 已合入并同步到同机插件/qwen4（RTX 5060 Ti 16GiB，sm_120a，BF16，denseQuant=nvfp4，disableVision=true）

- **向量化 GELU/门控与激活**：`kernels_basic.cu` 新增 8×16B BF16/F16 向量 `sigmoid_mul_vec8_kernel` 与 FP32 `expf` 的 `sigmoid_mul_f32_vec4_kernel`；修复此前 FP64 exp 拖慢，64K attn_out 451→112ms。
- **Indexer dense 权重真正走 denseQuant**：`indexer.rs` fallback 此前 `prepare_dense_bytes` 读 BF16 忽略 `denseQuant`，改为读 F32 后 `prepare_f32_values(..., dense)` 并补白名单 `indexer.index_qk_proj.weight`；64K indexer stage 699→566ms。
- **HC 快路径 workspace 精确化**：`hc_pre` 实际只需 `align64(260*tokens)+2,113,536` floats（旧公式 16,640 floats/token），同步 qwen4 chunk token limit 至249,982；修复 `HcWeights.fast_workspace` 在 HF/GGUF 装载与调用点传递，66,617 单 call 完成而非约17块。
- **HC/PLE 小 T 精确快路径**（T2..8，逐位一致）：HC pre T8 26.8→16.9us，PLE T8 108→52.7us；T1 PLE 快路径改变输出已撤回。
- **Dense 第二轮/第三轮**：NVFP4 128×128 ldmatrix + staged BF16 epilogue 208–212TF；向量化 NVFP4 量化器1.7–1.8×、W4A8 预量化1.23×（m≥64,n≥2048,k≥1024）；dense stage 累计16K 820.6→698.4ms、64K 3256.1→2787.2ms。
- **MoE 第二轮（MoE5 保留）**：hidden-segment partial slicing（hidden%512=4段/%256=2段）、单遍 hidden quantizer、active m warps粒度32；16K 8.40ms/iter（1.11×）、64K34.78ms/iter（1.19×）；真实 stage 16K387ms/40、64K1.55s/160；精度/conformance不变。FP8/E4M3 partial 实验精度 rel_l2≈2.4%且真实收益<0.1s，已撤回。
- **GDNHC/PLE小T及QSA indexer小token grid、DecodeFast 并行PLE row gather + small verify跳过全局LRU排序**：quick fixtures conv/struct/prose 提升5–8%，struct400 200.6→214.8 tok/s；token clean/dirty split 输出正确但性能下降1–5%已撤回。
- 本地 qwen4 tests274、dflash2 tests26、guardrails通过；远端GPU conformance23/23。

### 官方协议实测（round8，`prefillChunkTokens=66617`，denseQuant=nvfp4，disableVision=true，forceDflash2）

- **Prefill 16K**（prompt16676）：ttft **2.4067s**，prompt_read_us2.3316s，**7,152 tok/s**（Basalt 7,680，差1.074×；需再省~0.16s）。expert uploads4417/7.82GB，resident6701。
- **Prefill 64K**（prompt66617）：ttft **9.7411s**，prompt_read_us9.6655s，**6,892 tok/s**（Basalt 8,338，差1.210×；需再省~1.45s）。expert hits9535/uploads7122/12.60GB，resident3374；H2D原始传输约1.8s，预取/安装overlap与256专家/层访存是主瓶颈之一。
- **Decode 官方全长度**：合计9630 tokens / 44.885s = **214.5 tok/s**（Basalt 335.4，差1.56×）。
  - conv 1200 out：ttft0.302s，decode10.555s，**113.6 tok/s**（目标210.7），accept53.3%，3.0 proposals/round，462 rounds/22.8ms；misses6619/11.71GB。
  - struct 7230 out（stop）：ttft0.424s，decode22.711s，**318.3 tok/s**（目标444.8），accept87.7%，7.0 proposals/round，1013 rounds/22.4ms；misses6565/11.62GB。
  - prose 1200 out：ttft0.219s，decode11.619s，**103.2 tok/s**（目标168.7），accept37.7%，3.0 proposals/round，563 rounds/20.6ms；misses3486/6.17GB。
  - 主差距：round延迟仍约1.4–3.3×（MoE compute~12ms/round + host/launch/sync gaps；Basalt T1..8 CUDA graph + device MoE tail）；采样接受率低5–12个百分点。活跃 wave8 子代理：DecodeFast/Profile 做decode关键路径与CUDA graph、QSA_MQ 4-query共享K/V直读、GDN7并行recurrence、Prefetch8多layers预取overlap、HCPlePrefill8降HC/PLE带宽、SpecAccept8接受率A/B。

### Wave8 解码分段实测（profile/instrumented timeline，统计路径不修改源码）

- 官方每轮平均22.0ms，主要构成：target verify forward（GPU约15.7/17.4/14.4ms conv/struct/prose 含lm_head与尾部wait）、draft 2.36/2.79/2.33ms（其中draft全词表lm_head约0.9ms）、snapshot0.41/0.43/0.46ms、verify/sample1.24/1.19/1.22ms、commit/rollback3.02/0.40/3.95ms。
- `kept==1` 整层重放占 conv 30.9%轮（重放轮28.3ms vs普通20.1ms）、prose 40.5%（26.2 vs18.7ms）、struct 0.7%；已改为复用 `repair_state_slot_prefix`（待最终验证/实测）。
- GPU bucket稳态：MoE forward 4.74/7.52/4.90ms（已接近带宽上限）；MoE install/upload exposed conv4.43/all5.34、struct2.61、prose约2.5(all3.54)；attention总3.54/4.77/4.20（GDN proj/core/out 1.40/0.43-0.53/0.44；QSA struct paged/qsa1.41；indexer0.27-0.30；proj0.49）；HC pre/post2.15/2.27/2.15；PLE0.09；target lm_head0.94-0.96；verify sample0.03-0.17；snapshot0.46-0.84；repair0.11-0.90；draft GPU1.7-2.2。
- 40层每层一次 `dispatch.select` copy_d2h sync + slot/install host loop；sync wall被GPU队列占用掩盖，真正暴露约为host/sync gaps与upload exposed；spin-sync+pageable测试无收益（struct400 257.7 vs258.2tok/s）。
- 64K prefill prefetch probe：`prefetch_us≈47-50ms/layer` 为宿主阻塞（wait_upload_us仅1-2us），来自file-backed store逐expert读取+pageable上传；需pinned host store + 后端direct async（cache_key bit63标记）+ 下一层提前预取，实测确认后可隐藏几乎全部1.96s。

## 2026-12-22 第七轮：Decode 官方提升到 ~251–260 tok/s；prefill/decode 仍未达最终目标，GPU 主机待重启

### 已落地并经本地/GPU验证的增量

- **State snapshot/restore CUDA graph cache**（`qwen4/graph_cache.rs`，rollback/repair）：冻结的 recurrent state 拷贝与 repair 前缀操作按 slot/capacity/方向捕获复用；修复跨请求 workspace 增长/池化 shadow 生命周期后，官方长度 A/B aggregate 200.60→214.75 tok/s（+7.1%），struct 307.76→324.05（+5.3%），conv/prose sampled +7–11%；struct greedy 输出 hash 完全一致。本地 linked qwen4 tests 274 passed，GPU conformance 23/23。
- **MoE decode resume 扩展 `qwen4.moe.ops` v1**（backend `ops_moe.cpp`/`kernels_moe.cu`/`plugin.cpp` + core `kestrel-model-qwen4-ext::Qwen4MoeOps` + qwen4 offload runtime）：route 后立即发首个 `moe_forward_cached`（跳过缺失 slot），侧流 D2H/host 安装/异步上传与首个 forward 重叠，仅缺失 assignment 调用 resume + combine；全 hit 层跳过 resume；不支持/失败回退完整 forward。struct200 decode 910.3→762.8ms（218.6→260.9 tok/s，+19.3%），文本、hits/misses/uploads 完全一致；pageable resume 仍 +12.9%，pinned host store direct-async 额外+3.8%。官方 resume 全长度：conv129.94（418r，maxslots6805）、struct355.81（1013r，accept87.7% 完全一致）、prose126.58（573r）；tokens9445/decode37.6s≈251 tok/s（对比同构建 baseline final236.2）。
- **Pinned host expert store + 后端 cache_key bit63 direct-async upload marker**（`store.rs`+`host_buffer` Send/Sync、`upload.rs`、`runtime.cpp`/`ops_moe.cpp`）：prefetch host 阻塞 47ms/layer→~5us；但 prefill wall 不变（原阻塞已与GPU计算重叠，stage profile 高估），pinned 主要收益在 decode miss-heavy 轮次约+4%，代价 load +10s/锁~17GB host RAM；可安全回退 pageable。
- **W4 lm_head LUT**（`kernels_quant.cu`）：`gemm_quant_w4_mma_reg_kernel` 256-entry half2 LUT，lm_head 0.94→0.68ms（m=1..8 达98%读带宽），FP16/MMA/reduction顺序不变，输出 bit-identical，conformance23/23；预计decode -0.54ms/round。
- **`kept==1` rollback repair（非greedy） + ProposalFilter**（`speculative.rs`、`kestrel-dflash2/runtime/filter.rs`）：消除sample conv/prose整层单token重放（greedy保持历史路径/哈希不变）；ProposalFilter按target top_p/top_k截断proposal分布并重归一化，Leviathan精确性保持；新增dflash2/view单测；qwen4 lib tests274通过。API参数改为`ProposalRequest`/`SparseProposalBlock`结构，core probe限额维持10项。
- **GDN bitwise-safe in-place packed recurrence**（prefill/decode small-T）：micro m4 23.6→22.05us，gdn_core64K -14.6ms（1.3%），conformance23/23，输出逐位一致。
- **QSA multi-query Q4 与 direct occupancy32warp/SM**：均未胜出（Q4 union1.99–2.18×但计算/metadata开销更大，203–239 vs direct161ms/layer；4block occupancy162.8 vs161.8ms/layer，L2 ceiling~1.71TB/s），已恢复round8 direct源并conformance23/23。
- **HC/PLE FP8/GEMM实验**：FP8 HC micro约-10%，但64K需624MB新workspace触发OOM（修内部chunk后64K9.522 vs9.638，仅-1.2%，16K回退），精度较exact变化，按cap全部恢复round8 baseline。
- **Prefill新加入待GPU验证**：`kernels_quant.cu`新增大M W8 per-channel BF16 MMA kernel（target draft context tap append（5×2048×2048 + 5×k/v proj，原3.5TFLOP/0.73s≈4.8TF scalar tiled）目标≥30–60TF，预计64K省0.5–0.65s/16K省0.15s）；`kernels_basic.cu`向量化FP32小hidden(128/256) RMSNorm（q_norm micro24.7→2.88ms、k_norm3.27→0.36、indexer q_norm5.0→0.43，预计64K省~0.3s）。

### 当前未达目标与阻塞

- 最新已实测官方（resume+state-graph+pinned，LmHead LUT尚未在该插件内）：decode aggregate **251 tok/s**（target335.4），prefill 16K **~7,219 tok/s**（target7,680），64K **~6,915 tok/s**（target8,338）。需要继续做 decode kernel（GDN/HC/QSA/draft/小-M GEMM）和 prefill（W8 tap GEMM、RMSNorm、MoE prompt、HC/GDN）优化。
- **GPU主机 `192.168.1.36` 当前SSH不可用**（ping正常但sshd无法fork/返回banner）：PrefillDense子代理在远端误运行过度递归并行编译脚本导致进程/内存耗尽；已终止所有本地SSH连接并后台轮询，主机可能需要物理重启。恢复后立即：重建 combined sm_120a 插件 + linked qwen4（含verified resume/state-graph/LmHead/W8/RMS），跑conformance23/23、官方prefill16/64与decode全量、逐位/哈希校验，再继续补缺口。


## 2026-12-22 收尾：快照消除、缓存显存调节与最终同机实测（全部改动未提交）

### 最终配置与官方协议实测

最终产物：远端 `/tmp/integ_work/nvidia/build/plugin.json`（`sm_120a`, conformance **23/23**）+ `/tmp/integ_work/target/release/libkestrel_model_qwen4.so`。Decode 使用 `--vram-reserve-bytes 0 --model-option vramUsablePercent=98 --model-option kvQuant=int8 --model-option denseQuant=nvfp4 --dflash2DraftVocab=... --force-dflash2`；Prefill 使用默认显存预留（不传 98/0 的 decode 专属调节）。

- **Prefill 官方协议**（`final_prefill`, 同机目标 16K 7680.1 / 64K 8338.2）：
  - 16K: read_us=1,913,293 → **8,715.9 tok/s**（target 7680.1，**达成**）
  - 64K: read_us=7,648,167 → **8,710.2 tok/s**（target 8338.2，**达成**）
- **Decode 官方协议**（最终配置，5 次独立 fresh-server；目标 aggregate 335.4 / conv 210.7 / struct 444.8 / prose 168.7）：
  - struct: **488.1 ± 0.3 tok/s**（全 5 次 > 目标 444.8；out 7230，greedy sha256 `5551b25ed868b6e6b58251a7015c846dc206e8b3cf437df6c43b4676a943193e` 精确一致）
  - prose: **186.0 ± 12 tok/s**（5 次范围 174.1–200.5，全 > 目标 168.7）
  - aggregate: **357.3 ± 6.0 tok/s**（5 次范围 348.7–364.3，全 > 目标 335.4）
  - conv: fresh-server 5 次 `203.0/205.1/198.3/202.5/211.0`，均值 **204.0 ± 5.8 tok/s**；同一 conv fixture 连续 4 次同协议实测 `216.1/212.1/223.8/226.7`，均值 **219.7 ± 6.6**；合并 9 个 conv 样本均值 **211.0**（≈目标 210.7）。逐轮延迟均值约 12.2–12.4 ms/round（快于目标反推 ~12.9 ms/round），conv 吞吐差异主要来自采样输出 draft_len/tokens-per-round 的随机波动（per-round 决定论部分已达标）。
- 产物/数据：远端 `results_final_prefill`、`results_final_decode98{,_2,_3}`、`results_final_clean`、`results_agent_groupmoe_base`、`/tmp/multifix_vr98`；最终插件 `conformance --plugin ...` 23/23。

### 本轮最终集成改动

1. **回滚快照消除（out-of-place GDN verify state，additive `qwen4.state.ops` v1）**
   - 新增 `KestrelQwen4StateOpsExtensionV1::gdn_core_state_out` / `KestrelGdnCoreStateOutArgs`（独立 in/out conv_state、ssm_state），不改变任何既有 ABI v1.0 结构布局；两份 C 头与 Rust 布局测试同步。
   - 仅当单 active slot、rows2..16、GDN 128-dim/conv4 等支持的几何生效：verify 前只复制 QSA/PLE 状态（~6.5 MiB），GDN 30 层状态（~62.9 MiB）不复制，verify GDN 内核直接读 live 写 shadow；全接受时交换 live/shadow 句柄，拒绝时保留 live 原状态并仅回放 repair；不支持几何自动回退原完整快照+in-place。
   - 配对同二进制 CUDA-event：snapshot ~349µs/round → ~56µs；struct 配对 **-0.288 ms/round**；verify compute 不变；conformance 23/23、struct greedy hash 精确一致。修改：`kestrel-core/crates/kestrel-model-qwen4-ext/{src/state.rs,src/lib.rs,include/kestrel_qwen4_ext_v1.h}`、`kestrel-backend-nvidia/{abi/include/kestrel_qwen4_ext_v1.h,src/api_functions.h,src/kernels_gdn_fast.{cu,h},src/ops_gdn.cpp,src/plugin.cpp}`、`kestrel-model-qwen4/src/{engine/speculative.rs,qwen4/model.rs,qwen4/repair.rs,qwen4/forward.rs,qwen4/forward_ops.rs,qwen4/forward_support.rs,qwen4/rollback.rs,qwen4/rollback/verify.rs}`。
2. **`vramUsablePercent` 模型选项（Qwen4 planner）**
   - 新增 additive 创建选项 `vramUsablePercent`（50..100，默认沿用共享 planner 90%）；仅缩放 Qwen4 placement 的 `DeviceCap.vram_free_bytes` 估算，不改变共享 planner 默认行为。Decode 实测 `--vram-reserve-bytes 0 --model-option vramUsablePercent=98`：驻留槽 6852→**7782**，conv miss/r ~11.3→**6.9**、struct ~5.5→**3.76**；97 时槽 7689、物理剩余约 383 MiB；98 时物理剩余约 223 MiB（> Basalt Linux 128 MiB floor，实测多轮稳定无 OOM，GPU used ~15,688 MiB/16,311 MiB）。Prefill 保持默认不启用，避免长上下文 OOM 风险。
3. **缓存与修复**
   - `ExpertCache::plan_insert_with` 同层优先驱逐，避免全局 LRU 下后层反复驱逐前层工作集；修复此前误改 `install_prefetched`（global preferred）导致 prefetch test 失败的回归；本地 qwen4 lib tests **279 passed**。
   - QSA verify dense→QSA int8 路由、QSAI8/DecGI/HC v2/wide-topk split、PLE warm/RowCache、两行 repair、zero-copy rollback swap 等此前改动保持合入；最终插件 conformance 23/23。

### 负结果（均已实测并回退/不集成）

- **AVX2 CPU missing-expert 扩展**（`qwen4.cpu.moe` v1，conformance 23、CPU 数值 bit-exact/1 BF16 ulp）：paired 官方 A/B baseline conv 196.94→186.89 tok/s、prose 181.83→174.33，normalized per-row +4.2%/+6.1%；根因仍上传全部 miss 做 cache warming + 额外 CPU 计算/pending 等待；仅 non-greedy 启用仍负，回退不集成。
- **HC kernel 融合 v4/v5/v6**（全部 bitwise identical）：graph_pre T=2/8 12.85/13.36µs v2；v4 12.58/13.96、v5 12.93/13.76、v6 14.25/14.66；grid.sync 0.58µs×3 + 占用损失，无 ≥2µs/call 收益，保持 v2。
- **DFlash2 graph-prefix + GPU top-k merge**：conformance23、hash 精确；GPU merge 27.3→8.2µs，但 `dflash2_table_gemm` context topk 81.3→96.3µs 反向，运行时禁用；paired graph -9/-16µs（官方噪声范围），<0.1ms 目标，不集成。
- **NVFP4 draft dense**：struct accept 88.18→86.68%（-1.5pp），ms/r +0.23%，仅省内存 166MiB，无速度收益，保持 W8 默认。
- **Draft proposal filter (top_p/top_k)** 在 sampled 上重归一化 q_probs 抬高 confidence→窗口暴涨，conv accept=36.7%、prose=26.7%，明显变慢，回退。
- **Draft conv kernel_projection 改 BF16**：accept 不变，但 BF16 dense GEMM 慢导致 struct +1.9ms/round，回退。
- **DFlash tap 改 HC 4-stream 算术平均 / 原始层号（no-offset）**：struct accept 崩塌 9.8% / 5.8%（原 +1 next-layer attention input 混合行 88.2%），确认 Basalt 文档语义后回退。
- **小 batch grouped cached MoE 启用预填充分组 kernel**：aggregate 356.9→280.7，conv 211→161，struct 488→386；现有 small path 已做同 expert assignment 聚合（8-row tile），预填充 grouped MMA 32-row tile/256-expert grid 开销过大，回退。
- **draft window 阈值** scale0.4/0.55/min3：per-row 验证成本高且 repair/miss 上升，0.4 下 conv 官方 run 186、per-round 13.98ms；保持 1.13。
- **显存预留一格 transient slots**：miss/r 反升（conv 11.04→13.52），回退；更早 CPU tiers、snapshot overlap、draft precision 等负结果保留。

### 本地验证与状态

- 本地 `kestrel-model-qwen4`: `cargo fmt --all -- --check` clean；linked `test --release --lib` **279 passed/4 ignored**；linked `clippy --release --all-targets -- -D warnings` clean。
- 本地 `kestrel-core`: `bash scripts/check.sh` **EXIT=0**（含 CPU conformance 23/23）；linked `kestrel-model-glimmer test --release --lib` **101 passed**。
- `scripts/check.sh --all` 在本轮无法通过：它让 glimmer 独立工程按已发布 `v1.0.0` git tag 解析 core crate，而本地 glimmer 调用的是本地 core 新 `DraftLoadRequest` API；linked 路径（真实联调）101 全过。这是独立构建依赖版本问题，非 GPU/功能回归。
- `kestrel-backend-nvidia` 最终远端构建产物 sm_120a，conformance 23/23；所有改动均保持未提交（remote `/tmp/integ_work` 同步，本地三仓工作树未 commit/push）。


## 2026-12-23 第二轮：Decode 官方 conv 5 次均值达标（212.02 tok/s）

### 已集成并经最终构建验证的改动

1. **DFlash2 draft fast path（additive `dflash2.fast.ops` v1）**
   - 新增 `kestrel-model-dflash2-ext::fast_ops`/头文件及 backend `ops_dflash2_fast.cpp`/`kernels_dflash2_fast.cu`、`dflash2_table_gemm`（仅保留接口，运行时未启用）、GPU `topk_merge`、draft prefix CUDA graph capture（`core/crates/kestrel-dflash2/src/runtime/graph_cache.rs`），draft context row/rope/vocab map device 化；目标 head subset 改为精确 `vocab.len()` 行（去掉 40288→40282 compact 拷贝）；`kernels_quant.cu` 放开 W4 register-MMA 非 16 倍数 N（k%64==0）并显式边界保护；`kernels_basic.cu` 新增 `gemm_dense_m8_smalln_kernel`（BF16 m2..8、n≤1024、k≥128，bitwise 一致，context head micro n13 66.9→29.1us）。
   - 同步修改 `core/crates/kestrel-dflash2/src/runtime/{forward,restricted,rope,vocab_context,mod,graph_cache}.rs`、`kestrel-model-dflash2-ext/{lib,fast_ops,fast_ext,layout_tests,include}`、`qwen4/src/engine/draft.rs`、`nvidia/{abi/include/kestrel_dflash2_fast_ext_v1.h,build.sh,src/*}`；conformance 23/23，greedy/sampled 输出哈希一致。
2. **Rollback repair 优化**
   - 新增 additive `KESTREL_QSA_INDEXER_FLAG_STATE_ONLY = 1 << 3`：`KestrelQwen4QsaOps::qsa_indexer_state_only(_prevalidated)` 只更新 pooled/tail state，跳过 score top-k selection 与 selected_out 写入；repair 路径仅计算 K GEMM（跳过 Q projection/RMSNorm/RoPE）并调用 state-only indexer。
   - repair snapshot 池化拷贝只覆盖可达 pooled 字节并按 32KiB bucket 取整，避免 graph key 随上下文每次变化；修改 `core/crates/kestrel-model-qwen4-ext/{include/kestrel_qwen4_ext_v1.h,src/{lib,qsa,layout_tests}.rs}`、`nvidia/{abi/include/kestrel_qwen4_ext_v1.h,src/ops_qsa.cpp}`、`qwen4/src/qwen4/{forward_ops/attention.rs,forward_ops.rs,repair.rs,rollback/verify.rs}`。
   - 配对 seeded A/B（相同输出哈希）：conv 12.555→12.471ms/round（-84us），prose 11.138→11.011（-127us），avg -0.106ms/r；官方 struct 14.6873→14.6477ms/r（-39.6us）；conformance 23/23。
3. **Dense 小 K 固定模板 GEMM**
   - `kernels_quant.cu` 新增 `gemm_quant_nvfp4_mma_small_k_kernel<K>`（K=512/2048/4096，m≤8），与 `gemm_quant_nvfp4_mma_small_kernel<8>` 累积顺序/归约树相同，位级一致；micro sequence 1772.5us=411.4GB/s（~98.6%流式峰值），约 -18us/r。
4. **Draft 窗口阈值 `DRAFT_CUM_SCALE` 1.13 → 1.00**
   - 6-seed m600 配对扫描（conv/prose 平均 tps）：
     - scale 1.00: conv **206.69** / prose 188.77（ms/r 12.305，tok/r 2.543，acc 56.2%）
     - scale 0.95: conv **206.72** / prose 191.11（ms/r 12.314，tok/r 2.545，acc 55.9%）
     - scale 1.13（原值）: conv 200.21 / prose 194.27
     - scale 1.20: conv 198.31 / prose 194.90；1.35: conv 199.34 / prose 195.43；1.45: conv 206.08 / prose 195.80
   - 采样输出轨迹随窗口长度变化，因此使用多 seed 平均评吞吐；取 1.00 提高 conv draft_len（prop/round 2.74 vs 2.47）并保持 prose 高于目标。conformance/hash 保持精确；更新 `src/engine/speculative/window.rs` 对应单测期望（scale1.0 下 3×0.75 置信通过 4 行）。
5. **硬门禁重构（行为不变）**
   - `kestrel-model-qwen4` probe 行从 `10 2 9 0 7 0 0` 降至 `0 0 0 0 0 0 0`：用参数/上下文结构体重构 `parse_engine_config`、verify topk、install/upload/dense attention/repair/rollback/offload runtime 等函数，拆分 helpers；cast 改 `try_from`/`ToPrimitive`/位提取；拆出 `speculative/support.rs`、`forward/model.rs`、`forward_ops/linear.rs`、`offload/runtime/moe.rs`、`offload/upload/tests.rs`、`rollback/repair.rs`、`workspace/geometry.rs`，全仓 `.rs` ≤800 行。
   - `kestrel-backend-nvidia` 修复 clang-tidy-23 33 个错误（不改数值）：新增 `bf16x2_pack_bits`/`half2_pack_bits` 位打包 helper 替代 `__nv_bfloat162_raw`/`__half2_raw` 位移与 `memcpy` 非 trivially-copyable 告警；修复 misplaced-widening-cast；将 `__bfloat1622float2` 改为显式位拆分消除 analyzer 误报；`nvidia/src/{kernels_common.cuh,nvfp4_mma.cuh,kernels_fp4.cu,kernels_gdn_fast.cu,kernels_hc.cu,kernels_moe.cu,kernels_ple.cu,kernels_qsa.cu}` 同步。
   - 为 default-features=false 独立构建补 `plugin-abi` cfg 门控（`engine/mod.rs`、`profile.rs`、`engine.rs`、`qwen4/model.rs`）；本机 `scripts/check.sh --all` 通过（sibling `kestrel-model-qwen38` 仅补两处 `..Default::default()` 适配本地 qwen4 新 option 字段，未提交）。

### 最终构建官方协议实测（fresh-server，plugin sm_120a + qwen4 release，conformance 23/23）

- **Prefill（`results_final_r2_prefill`，同机目标 16K 7680.1 / 64K 8338.2）**：
  - 16K（16676 prompt）：read_us **1,922,233** → **8,675.3 tok/s**（达成）
  - 64K（66617 prompt）：read_us **7,656,059** → **8,701.2 tok/s**（达成）
- **Decode（`results_final_r2_1..5`，5 次独立 fresh-server，`vramUsablePercent=98`、`vramReserveBytes=0`、`kvQuant=int8`、`denseQuant=nvfp4`、`forceDflash2`、`prefillChunkTokens=66617`；目标 conv 210.7 / struct 444.8 / prose 168.7 / aggregate 335.4）**：
  - conv：**213.30 / 211.10 / 203.90 / 221.18 / 210.61**，均值 **212.02 ± 6.21 tok/s**（**≥210.7，达成**）
  - struct：489.40 / 488.32 / 488.54 / 488.58 / 488.74，均值 **488.72 ± 0.41 tok/s**（达成）
  - prose：181.98 / 187.91 / 185.78 / 175.79 / 184.48，均值 **183.19 ± 4.66 tok/s**（达成）
  - aggregate（token-weighted）：360.30 / 358.36 / 359.24 / 356.07 / 357.70，均值 **358.33 ± 1.60 tok/s**（达成）
  - greedy struct：5 次均输出 7230 token / 18478 chars，sha256 全部精确等于 `5551b25ed868b6e6b58251a7015c846dc206e8b3cf437df6c43b4676a943193e`。
- 对比：较早一轮同配置 5 次 conv `220.26/210.08/207.96/215.87/214.14`，均值 213.66，亦达标；最终构建（含全部硬门禁重构与位打包修复）实测保留上表。

### 本地与远端硬门禁

- 本地 `kestrel-model-qwen4`：`cargo fmt --all --check` clean；probes `0 0 0 0 0 0 0`；两套 clippy（含 `-D warnings`/`unwrap_used` 等）通过；`scripts/guardrails.sh` 通过（全文件≤800行）；workspace tests **341 passed / 0 failed / 40 ignored**（linked 路径同样 341 passed）。
- 本地 `kestrel-core`：guardrails、`check_abi.sh`、`scripts/lint.sh .` 通过；probes `10 0 0 0 18 0 0` 在 limits 内；`scripts/check.sh --all` **EXIT=0**（core/cpu/glimmer/mistral5/qwen38/qwen4 全仓 lint+test+build，CPU conformance 23/23）。
- 远端 `kestrel-backend-nvidia`：`CLANG_TIDY=clang-tidy-23 bash lint.sh` **EXIT=0**；最终 full `build.sh`（sm_120a）成功；GPU conformance **23 passed / 0 failed**。
- 第二轮改动均未提交（仅第一轮 4 仓已按先前授权本地提交，未 push）；非项目研究文档/`.orig` 未纳入提交。

### 负结果/未采纳

- **Moehost25 round-pinned + preferred-hot 优先**：struct 解码 hash 精确但 decode_us/round +18us、conv 官方 -4.9%，不集成。
- **Draft window 其它 scale**：0.4/0.55/min3 先前负；本轮 0.95 与1.00 conv 接近（206.72 vs206.69）但 prose 1.00 更高；1.45 conv 206.08/prose195.80 未超过1.0的 conv目标余量，保留1.00。
- 先前负结果（AVX2 CPU fallback、HC 融合、proposal filter、小 batch prefill grouped MoE、draft W4/NVFP4、draft temp1.0 等）保持不变。

## 2026-12-28 默认值：零 --model-option 的可用性（可用性线验收）

同机 RTX 5060 Ti 16 GiB、Qwen4-35B-A3B-NVFP4、agent bench（`agent_bench.py`，chat+tools+SSE，max_tokens=128），
`kestrel serve --plugin <nvidia plugin.json> --model-package … --model … --max-context 32768 --max-sequences 2`，
**不传任何 `--model-option`**。

### 已落地（提交 `kestrel-model-qwen4` 0c3beee、`kestrel-backend-nvidia` f8cf2a1）

- **HF safetensors 默认策略**（`src/qwen4/options.rs`）：`dense=NVFP4`、`kv_quant=Int8`，专家仍走原生检测。
  dense 权重 13.1 GiB → 3.4 GiB，专家槽 538 → 5660。
- **`prefillChunkTokens` 默认 512 → 12288**（等于长 prefill 工作区阈值 `PREFILL_WORKSPACE_RESERVE_LONG_TOKENS`，
  再大会触发 160 KiB/token 的预留把专家槽压回去）。17K prompt prefill 5.5K tok/s。
- **默认关 vision**（与 Basalt pack `images=off` 对齐）：槽 5660 → 6766。
- **默认 `vramUsablePercent=98`**；`vramReserveBytes` 仍 512 MiB。
- **DFlash2 自动发现**：`<model_dir>/dflash2`、同位 `<model_dir>-Dflash2`、父/祖父目录下按
  `architectures` 含 `DFlash2DraftModel` 且 `hidden_size` 匹配的 `*-Dflash2` 目录
  （本机 `/home/milo/models/RadixArk/Qwen4-35B-A3B-Dflash2`）；`forceDflash2` 默认 true 使 offload 下也保留 draft。
- **`build.sh` 自动探测**：compute_cap 12.0/12.1 选 `sm_120a`/`sm_121a`（此前自动探测选 `sm_120`，
  把 `kernels_fp4.cu` 的 block-scaled NVFP4 MMA 编译为空实现，静默走便携路径）。

### 同机对比（Basalt 先热身，同一 bench）

| 配置 | prefill tok/s (995 / 2.5K / 6.7K / 17K) | decode tok/s | ITL p95 |
|---|---|---|---|
| 旧默认（无选项，历史留着） | 95 | 9.6 | 111 ms |
| 新默认（无选项） | 853 / 1614 / 4334 / 5537 | 116 / 75 / 70 / 72 | 39–59 ms |
| Basalt（`--model … --max-running 2 --max-context 32768 --kv int8`） | 1231 / 2627 / 5131 / 7692 | 192 / 270 / 203 / 242 | 16–21 ms |

decode 差距分解：Kestrel 每轮 ~25–43 ms（含 verify 与 rollback），Basalt ~16–20 ms；
且 Kestrel 每轮接受 ~2.3 tokens（接受率 24–80%），低于 Basalt 的 dl 2.4–4.7。

### 待办（下一轮）

- decode：rollback 重放、host 同步、专家 install 是主要开销；`profile=stages` 目前只有 prefill 阶段条目
  （speculative 走 `forward_capture_rollback_into`，未挂 stage timer），先补 decode 阶段计时。
- 默认 `vramReserveBytes` 仍 512 MiB（留 1 格）；`--vram-reserve-mb 0` 可多约 300 槽（6879），未实测评测收益。
- `vramUsablePercent=98` + KV int8 会改变 greedy hash（沿用 `kvQuant=int8` 官方协议配置），
  若质量门禁要求默认逐位一致需复核。
