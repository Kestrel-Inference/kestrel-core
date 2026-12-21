# 交付与跨仓验证

从 kestrel-core 运行。使用仓库锁定的 Rust 工具链、Git Bash 或 Bash、ripgrep、C99 和 C++20 编译器。开发时将独立仓库放在同一父目录，只拉取需要的插件和模型。

| 入口 | 验证内容 |
|---|---|
| `bash scripts/check.sh --guardrails` | 核心和同级仓库的架构依赖、Rust 行数、根通配导入、构建产物、路径、调试残留、插件版本及头文件同步 |
| `bash scripts/lint.sh .` | 单仓格式、全目标 Clippy、生产代码硬门禁和探针。可传入同级仓路径，NVIDIA 仓运行 Clang-Tidy |
| `bash scripts/install-hooks.sh` | 为核心和在场的同级仓启用共享 pre-commit，保留已有钩子配置 |
| `bash scripts/check.sh` | 快速门、ABI 编译探针、核心格式、Clippy、复杂度计数、测试、构建。设置 KESTREL_REF_PLUGIN_PATH 可额外验证插件 |
| `bash scripts/check.sh --all` | 构建同级 CPU 插件并注入测试，验证本地存在的 Rust 仓和插件一致性。没有 CPU 仓时需指定参考插件。GPU 实测通过 KESTREL_NVIDIA_PLUGIN 指定构建后的清单或共享库 |
| `bash scripts/linked.sh ../kestrel-model-qwen38 test` | 临时使用本地核心和 Qwen4，并检查依赖树。可把 test 替换为 tree 或 build。其他模型和 CPU 仓同理 |

独立构建按 Cargo.toml 的固定标签解析。联调仅在本次 Cargo 调用中使用路径补丁，会刷新插件仓忽略的 Cargo.lock。不要把本地补丁或本机地址提交到仓库。需要验证新标签时用常规构建再次确认解析结果。

## 机械检查和人工复核

安装一次钩子后，提交会检查暂存区空白、跨仓约束和本仓 lint。源码或门禁脚本有未暂存修改时，先把待提交的版本与验证的版本对齐。钩子依赖同级 kestrel-core。若拆分工作区，在受影响仓运行 `git config --local --unset core.hooksPath` 可解除本地关联。

生产代码禁止使用 panic 处理业务错误。常量布局、静态模式以及测试准备等确需抑制 lint 时，缩小范围并写出具体理由。门禁不允许修改上限掩盖新告警。跨仓接口同时核对 ABI、插件能力和数值对照。审查还要检查任务取消、异步拷贝完成前的数据可见性、缓存所有权和异常路径的资源释放。

[计数上限](../scripts/probes/limits.txt) 每行依次为仓名、超过 6 个参数、认知复杂度超过 15、函数超过 120 行、浮点比较、可能截断的转换、引用计数指针克隆和冗余克隆。生产目标逐仓统计，构建失败时计数无效。用 `bash scripts/probes/check.sh . --report` 查看核心，传同级仓路径查看插件。减少存量后同步下调上限。

生产目标的浮点比较、引用计数指针克隆和冗余克隆已列为硬错误。探针用 `--force-warn` 额外统计已标明理由的例外。用 `bash scripts/probes/check.sh . --details` 定位源文件。复核维度转换时区分外部输入、固定布局和数值内核的舍入点，保留 v1 回调签名。

全仓门禁在常规测试后，使用参考插件补跑 `dense_e2e`、`engine_behavior_e2e` 和 `gguf_quant_e2e` 中依赖插件的用例。统计时从常规跳过数中扣除补跑的用例。日志应同时包含各个仓的探针计数、插件一致性和最终退出状态。

[逐项复核记录](probe-review.md)按仓库和函数标明位置与理由。对照本次诊断的文件、行号、类别及同一行的出现次数。移动代码后同步更新位置。同类计数持平时也要检查是否替换了旧条目。

## 真机和外部权重

```bash
KESTREL_NVIDIA_ARCH=sm_75 bash ../kestrel-backend-nvidia/build.sh
KESTREL_NVIDIA_PLUGIN=../kestrel-backend-nvidia/build/plugin.json bash scripts/check.sh --all
```

按设备选择架构。`--all` 指定 NVIDIA 插件时还会检查同级 NVIDIA 仓的 C++ 和 CUDA 源文件。确保 Clang-Tidy、CUDA 和宿主编译器可用，可用 CLANG_TIDY 和 KESTREL_CUDA_ENV_SH 指定工具路径和环境脚本。多架构构建逐个选择 KESTREL_NVIDIA_ARCH 运行 lint。GPU 一致性、合成数据数值验证和真实权重生成分别报告。未提供权重或设备时记录跳过项。容量和性能验收见[分层推理](memory.md)。

以下命令使用支持 QSA 的后端和外部 `mini-qwen4-moe-160m` 检查点。将 KESTREL_REF_PLUGIN_PATH 设为共享库，KESTREL_TEST_MODEL_DIR 设为模型目录。使用默认的查询分块大小。

```bash
bash scripts/linked.sh ../kestrel-model-qwen4 test --lib mini_rebalances_actual_pool_and_replays_prefill -- --ignored --nocapture
bash scripts/linked.sh ../kestrel-model-qwen4 test --test qwen4_tiered_combined_e2e -- --ignored --nocapture
```

第一项检查不同批次间的槽位扩缩、上传、失效和重放结果。第二项对照常驻和文件后备下的多轮前缀复用、KV 换页和草稿候选。
