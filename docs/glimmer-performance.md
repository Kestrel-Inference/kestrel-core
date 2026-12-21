# Glimmer 单卡性能记录

2026-12-21，Linux，RTX 5060 Ti 16 GiB，驱动 620.70.10，CUDA 13.5，sm_120，PCIe 3.0 ×8。宿主和模型包使用核心标签 v1.0.0，插件和模型实现来自同级工作树。模型为 [Muse Glimmer 1.5 30B NVFP4](https://www.modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4)。本页记录固定本地样本，没有运行 Basalt 的评测器。

## 复测

在 Linux 的 Glimmer 仓执行。MODEL 指向完整检查点，KESTREL_CLI 为宿主路径，KESTREL_NVIDIA_PLUGIN 为插件清单路径。每个模式单独启动服务，使用新的日志。GPU 只运行一个模型。原始日志、输出和统计放在仓外。

```bash
set -eu
umask 077
run=$(mktemp -d)
echo "$run"
cargo build --release --lib --example profile_report
bin="${CARGO_TARGET_DIR:-target}/release"
"$KESTREL_CLI" serve --host 127.0.0.1 --port 38558 --name glimmer \
  --plugin "$KESTREL_NVIDIA_PLUGIN" --model "$MODEL" \
  --model-package "$bin/libkestrel_model_glimmer.so" \
  --compute-dtype bf16 --max-sequences 1 --max-batch 1 --max-context 2048 \
  --block-size 16 --model-option prefillChunkTokens=128 \
  --model-option tierRamMb=12288 --model-option promptLookupTokens=15 \
  --model-option profile=summary >"$run/serve.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until curl --noproxy '*' -fsS http://127.0.0.1:38558/v1/models >/dev/null 2>&1; do
  kill -0 "$pid"
  sleep 1
done
for i in 1 2 3; do
  curl --noproxy '*' -fsS http://127.0.0.1:38558/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"glimmer","prompt":"The capital of France is","temperature":0,"max_tokens":4}' >"$run/warm-$i.json"
done
TMPDIR="$run" bash scripts/bench-linux.sh "$run/serve.log" 3
"$bin/profile_report" requests <"$run/serve.log" >"$run/requests.csv"
```

用 `profile=stages` 重启，脚本轮数改为 1。再用 `"$bin/profile_report" stages` 和 `"$bin/profile_report" layers` 读取这轮的标准错误日志。测无预测基线时删除 `promptLookupTokens` 参数。脚本使用 Linux Bash 5、curl、GNU coreutils、grep、cmp 和 nvidia-smi。独占测试端口和日志，测试中不得轮转。按相同任务比较 .chunks 和 .sha256。请求失败、提前结束、并发日志或三轮输出不同都会中止。脚本保存固定测试的 SSE，不应用于采集生产流量。

## 吞吐与延迟

每次请求独立、贪心、无前缀会话。三轮取中位数。引擎首词时间从进入模型生成到首次回调，客户端首段从启动 curl 到首个非空文本事件。解码吞吐为首末交付间隔数除以首末时间差，不含加载和首词。P95 是每次请求内相邻回调耗时的第 95 百分位，再取三轮中位数。

| 任务 | 输入 / 输出 | 引擎首词 ms | 客户端首段 ms | 间隔 P95 ms | 修复图重放前 tok/s | 修复后 tok/s | 每轮接受 / 提议 | 图重放 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 重复首都短句 | 5 / 64 | 78.54 | 85.76 | 84.31 | 87.77 | 88.93 | 52 / 52 | 5 |
| 英文续写 | 20 / 128 | 138.40 | 145.68 | 42.08 | 22.95 | 23.99 | 0 / 0 | 125 |
| Rust 聚合程序 | 26 / 128 | 144.99 | 153.96 | 42.10 | 22.89 | 23.97 | 0 / 0 | 125 |
| 规律 CSV | 77 / 192 | 378.14 | 385.43 | 88.90 | 173.69 | 174.50 | 180 / 180 | 0 |

四组各三轮，1,536 个生成词元。各组文本分片逐一匹配此前禁用预测的基线。规律任务可批量交付，微秒取整后部分回调间隔为零，不能从 P50 推导吞吐。候选来自当前序列和词表的十进制映射，目标模型逐项验证。词表中的数字编号不保证连续。矩阵归约顺序变化可能影响其他提示的贪心选择。该样本没有验证整体质量或长上下文。

52/52 个 MLP 常驻，主存缓存 10,176,252,244 字节。三轮测试期间以 250 ms 周期采集整卡数据，观测峰值 15,122 MiB。模型加载事件耗时 14.35 秒，文件页可能已缓存。预热 5 入 4 出的模型内用时中位数 206 ms。历史 7.988 秒是同提示的 HTTP 总时间，见[旧版分层实验](progress.md#glimmer-分层加载实测)。

## 哪一步慢

诊断轮禁用图重放，每个算子阶段结束时同步设备。包含主机调度和同步等待，不能视作单个 CUDA kernel 的纯设备耗时。Rust 请求解码 127 步用时 5,863.63 ms，约 46.17 ms/步。下列占比以该解码段为分母。CSV 的 request_pct 列以整个请求为分母。

| 解码阶段 | 合计 ms | 每步 ms | 解码占比 |
|---|---:|---:|---:|
| MLP gate/up 投影 | 2,373.17 | 18.69 | 40.47% |
| MLP down 投影 | 1,224.08 | 9.64 | 20.88% |
| QKV 投影及前置处理 | 785.92 | 6.19 | 13.40% |
| 注意力输出 | 422.34 | 3.33 | 7.20% |
| 词表输出 | 235.48 | 1.85 | 4.02% |
| 滑窗注意力 | 219.95 | 1.73 | 3.75% |

每步 MLP 需要处理 52 × 3 × 6,656 × 19,968 个权重。NVFP4 每 16 个权重用 8 字节编码和 1 字节标度，每步约 11.66 GB。若每个输出都从显存单独读取一遍，按 [NVIDIA 448 GB/s](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) 计算，仅 MLP 就需约 26.03 ms，理想上限约 38.4 tok/s。该估算没有计入注意力等开销，也没有实测 DRAM 计数器。80 tok/s 要求平均每个词元 12.5 ms，需让多行共享一次权重读取，优先看自然文本的每轮接受数和验证耗时。当前 CUDA 多行路径将 NVFP4 解码至 BF16 后用 Tensor Core 做乘加，FP32 累加。

另测 112 × 112 纯蓝色 PPM，模型回答 blue，随后算术请求回答 4。正常模式模型内用时分别为 10.17 和 2.44 秒。图像诊断轮共 10.27 秒，其中切入视觉权重 6.45 秒，编码 0.103 秒，恢复文本权重 1.41 秒。优先减少两次切换，保留主存和显存预算校验。该图只能验证颜色样例和切换后的文本路径。

## 外部参照

[Basalt 社区](https://basaltllm.com/community/)及[原始记录](https://basaltllm.com/api/runs)的当次快照里，Glimmer 的 5060 Ti 记录为双卡 135.3 和 157.5 tok/s。后者启用 DFlash2、INT8 KV 和超频，分项为对话 65.1、结构化 329.4、散文 51.7 tok/s。没有同卡单卡 Glimmer 配对；双卡综合值不能直接除二作为实测值。单卡 16 GiB 的 Qwen4 35B NVFP4 共 27 条，综合中位数 296.2 tok/s。Mistral 5 Nano MXFP4 两条为 96.9 和 129 tok/s，其中一条仅供基准测试。当前未做同环境 Ollama 对照。

## DFlash2 与主模型放置

使用[官方 NVFP4 助手](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)与同级核心联调构建。下表为单卡、单请求、BF16 计算及 KV、2,048 上下文、64 token 预填充、64 MiB 预留的单轮实测。每次重新加载后先预热。吞吐按引擎首词后的交付间隔计算，四项均逐段对照目标模型的贪心输出。主模型投影和助手的 NVFP4 投影均保留原编码。W4 与 W8 表示草稿的稠密投影和候选码表。所有草稿权重都在显存里。

| 主模型嵌入 | 草稿 | 常驻 MLP | 短句 | 散文 | Rust | CSV |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 显存 | W4 | 45/52 | 36.89 | 5.40 | 14.67 | 41.22 |
| 主存 | W4 | 48/52 | 52.07 | 7.57 | 20.59 | 57.15 |
| 自动选择主存 | 自动 W4 | 48/52 | 52.11 | 7.61 | 20.64 | 57.28 |
| 主存 | W8 | 47/52 | 45.63 | 7.44 | 22.68 | 50.53 |

前两行仅改变嵌入的位置，各项的草稿轮数和接受数相同。嵌入从主存取锚点和掩码两行，节省 756,467,716 字节显存。自动 W4 的散文仅接受 60/956 个候选，CSV 接受 179/186 个。W8 首次试跑保留了 48 层，在 77 token 预填充时失败。增加驱动余量复查后退回一层，四项均完成。另以自动 W4 运行蓝色图像识别和后续加法，分别得到 blue、4。上述数据不代表长上下文 Agent 速度。

早期通过 `--model-option vramReserveBytes` 传入的预留量被 CLI 默认 512 MiB 覆盖。本表强制预留的对照组使用 `--vram-reserve-mb 64`，并核对加载日志。新版 CLI 只转发显式值，两个入口同时指定会报错。模型包接收的启动选项与环境变量见同级 Glimmer README。

## 长窗口代码 Agent

本节使用联入本地核心的 Linux release 构建、官方 NVFP4 主模型与 DFlash2 助理、BF16 计算、W4 KV、仅文本、并发 1、温度 0、256 token 分块，设备同上。读取 Rust 源码后调用 read_load_log。服务已预热，首次处理该会话，前缀命中 0。两个版本均输入 8,958，输出 68 并产生相同工具调用。每个配置测一次。Prefill 由各分块时间相加计算，Decode 从首个 token 到最后一个 token 计算。

| 配置 | MLP 常驻 | Prefill tok/s | 首词 s | Decode tok/s | 总耗时 s |
| --- | --- | ---: | ---: | ---: | ---: |
| 512K，旧内核，显式输出预算 160 | 45/52 | 122.13 | 73.35 | 7.09 | 82.92 |
| 1M，按需分配旋转表、并行归约和宽矩阵分块，未指定输出预算 | 47/52 | 137.72 | 65.05 | 10.01 | 71.85 |

1M 表示模型声明 1,048,576 个位置。此次输出预算 1,039,618，实际分配 16,384 个位置。512K 服务另验 524,288 token 分词和超界拒绝。未完成 512K 或 1M 满窗生成。旧版后两轮输出触及测试指定的 160 token 上限，不能视为完成三轮任务。

优化前另一次 1M 同步计时中，13 轮验证的 MLP 上传耗时 3.82 秒，完整和滑动注意力合计 3.90 秒，草稿提议 1.96 秒。同步计时会干扰吞吐。NVFP4 权重解码后走 BF16 MMA。32 行路径在四种 256 行输入投影微基准上分别加速约 1.14、1.18、1.16 和 1.38 倍。W4 注意力 12 个对照样本的最大绝对误差为 0.000236 以内。
