# 开发进度与 macOS 接续

2026-12-21 的代码基线。八个仓库使用同级目录，各自跟踪 `main`。核心代码基线为 `32792c8`，本页随后提交。后续以 [探针上限](../scripts/probes/limits.txt) 和实际运行结果为准。

## 在 Mac 上接续

开工前先读[核心工程约定](../AGENTS.md)中的「Java 式分层与 Rust 代码组织」，再读待修改仓的 `AGENTS.md`。清理 lint 时按职责整理目录和调用链，保留数值与跨仓回归测试。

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

## 已完成与待办

- 核心和模型仓保持 v1.0 C ABI。Qwen4 已移除旧 Rust 加载入口，统一使用 `Qwen4Model::load` 和 `Qwen4LoadConfig`。调用方随仓迁移。
- DFlash2 运行时归核心。Qwen4 的预算和加载共用草稿配置，计入工作区与每槽环形 KV。开启和关闭前缀缓存共用验证与回滚流程。
- 显存、主存、文件后备的职责见[分层推理](memory.md)。8 GiB 是规划覆盖目标。仍需用目标大模型实测生成、峰值占用和速度，记录权重格式、上下文和并发。

强制门禁已通过。额外 Clippy 探针从 703 条降至 623 条，含有理由的例外。Qwen4 可能截断的转换从 26 条降至 0 条。以下数字分别对应参数超过 6 个、认知复杂度超过 15、函数超过 120 行、可能截断的转换。

| 仓库 | 代码提交 | 参数 | 复杂度 | 行数 | 截断 | 优先检查的文件 |
|---|---|---:|---:|---:|---:|---|
| kestrel-core | `32792c8` | 55 | 17 | 37 | 121 | `crates/kestrel-vision/src/preprocess.rs` |
| kestrel-backend-cpu | `e6b8393` | 5 | 10 | 15 | 116 | `src/ops_qwen4/moe_offload.rs` |
| kestrel-model-glimmer | `09e547a` | 22 | 1 | 14 | 28 | `src/vision/geometry.rs` |
| kestrel-model-mistral5 | `5a21260` | 33 | 1 | 18 | 25 | `src/runtime/forward_ops.rs` |
| kestrel-model-qwen35 | `f9ab779` | 5 | 0 | 8 | 7 | `src/forward.rs` |
| kestrel-model-qwen38 | `3eae0bc` | 0 | 0 | 2 | 0 | `src/abi/helpers.rs` 和 `src/abi/protocol.rs` |
| kestrel-model-qwen4 | `24410de` | 51 | 1 | 31 | 0 | `src/qwen4/offload/load_experts.rs` |
| 合计 | | 171 | 30 | 125 | 297 | |

`kestrel-backend-nvidia` 的代码提交为 `45edb90`，使用 Clang-Tidy，单独统计。

建议先清理 Qwen38 的两个长函数，再检查核心和 CPU 的尺寸转换。按职责提取输入验证、规划和执行逻辑，保留 ABI、数值及插件测试。每批修改后运行对应仓的探针和 lint，按实测结果下调上限。完整流程见[交付说明](delivery.md)。

```bash
bash scripts/probes/check.sh ../kestrel-model-qwen38 --details
bash scripts/probes/check.sh ../kestrel-model-qwen38 --report
bash scripts/lint.sh ../kestrel-model-qwen38
```

## Windows 验证记录

- 八仓 `check.sh --all` 通过，Rust 测试通过 1,723 项，含 12 项补跑。常规测试标记忽略的 77 项中，连同后续专项共补跑 41 项，另有 36 项未跑，涉及外部权重、图捕获和专项插件等场景。六仓本地依赖联调通过 757 项，和独立构建有重复。
- 36 个 C++ 和 CUDA 文件通过 Clang-Tidy。CPU 和 NVIDIA 插件各通过 23 项一致性检查。
- GTX 1650 4 GiB、Mini Qwen4 MoE 160M 的 15 项 GPU 回归通过，覆盖 DFlash2、前缀、分层、KV 量化及回滚。组合测试中专家显存缓存为 0，KV 内存缓存为 1 MiB，发生 54 次写页和 21 次读页。第二轮复用 18 个前缀 token，7 个草稿候选与常驻基准一致。
- macOS 构建和运行尚未验证。新机器首次运行时先核对工具链和本地依赖解析。权重、缓存与构建物留在仓外。
