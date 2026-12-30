# 零选项默认值的精度/量化语义记录（2026-12-28）

针对 `kestrel-model-qwen4` 提交 `0c3beee`（HF safetensors 默认 `dense=NVFP4`、`kv_quant=Int8`、
`disableVision=true`、`forceDflash2=true`、`vramUsablePercent=98`、`prefillChunkTokens=12288`）所做的
「旧默认 vs 新默认」贪心输出对照。用途：证明默认值改动不是静默改精度，且与历史记录的官方协议输出对得上。

## 环境

- 设备：RTX 5060 Ti 16 GiB（单卡串行，全部在 `flock ~/gpu-bench.lock` 内完成，结束后 `nvidia-smi` ≤ 20 MiB）
- 模型：`/home/milo/models/nvidia/Qwen4-35B-A3B-NVFP4`；草稿 `/home/milo/models/RadixArk/Qwen4-35B-A3B-Dflash2`
- 服务器：`/home/milo/kestrel-build/target/release/kestrel`（15:17 构建）；插件 `kestrel-backend-nvidia/build/plugin.json`
  （sm_120a，f8cf2a1，17:50 构建）
- 负载：`/home/milo/kestrel-target-run/fixtures/struct.json`（98 个 prompt token，greedy，`max_tokens=8192`）
- 服务参数：`serve --max-context 8306 --max-sequences 1 --max-batch 1 --model-option profile=summary`（除表中列出的选项外不传 `--model-option`）
- 模型包：两次对照都是提交本身重新构建的 release `.so`（不是 21:19 的脏树构建）：
  - 旧默认：`e9c4f80`（`0c3beee` 的父提交）构建，`/tmp/acc-old/reltarget/release/libkestrel_model_qwen4.so`
  - 新默认：`0c3beee`（当前 HEAD）构建，`/tmp/acc-clean/reltarget/release/libkestrel_model_qwen4.so`

## 结果

| 配置 | 启动日志关键字段 | 输出 tokens / 字符 | 贪心输出 sha256 | 专家槽 | 耗时 |
|---|---|---|---|---|---|
| 旧默认 `e9c4f80`，零选项 | `prefill_chunk_tokens=512, dflash2=false` | 7630 / 18679 | `358a7a5c2832d45a8069f5f43d3e77e99cf2c19316bba4f798800660200adcec` | 579 | 616.1 s |
| 新默认 `0c3beee`，零选项 | `prefill_chunk_tokens=12288, dflash2=true` | 7230 / 18478 | `5551b25ed868b6e6b58251a7015c846dc206e8b3cf437df6c43b4676a943193e` | 6984 | 19.1 s |
| 官方协议记录（`results_final_r2_1..5`，2026-12-23，显式 `denseQuant=nvfp4` `kvQuant=int8` `vramUsablePercent=98` `vramReserveBytes=0` `prefillChunkTokens=66617` `forceDflash2` `dflash2DraftVocab=…`） | — | 7230 / 18478 | `5551b25ed868b6e6b58251a7015c846dc206e8b3cf437df6c43b4676a943193e` | — | — |

**新默认的贪心输出与历史官方协议哈希逐字节一致。** 旧默认（BF16 dense + fp16 KV）输出 7630 tokens，
哈希 `358a7a5c…`，与两者都不同。

## 归因（在 `0c3beee` 构建上，用显式 `--model-option` 把两个默认值分别切回）

| 用例 | 选项 | 输出 tokens | sha256 | 槽 | 耗时 |
|---|---|---|---|---|---|
| A：两个默认都切回旧语义 | `denseQuant=none kvQuant=none` | 7630 | `358a7a5c…`（与旧默认一致） | 1477 | 345.0 s |
| B：只切回 dense | `denseQuant=none kvQuant=int8` | 7230 | `5551b25e…`（官方协议） | 1524 | 317.8 s |
| C：只切回 KV | `denseQuant=nvfp4 kvQuant=none` | 7230 | `5551b25e…`（官方协议） | 6937 | 19.8 s |

读法：
- 新默认相对旧默认确实**改变了数值**（默认的量化语义变了），不是巧合，也不是静默：`0c3beee` 与
  `kestrel-core/docs/progress.md` 的「2026-12-28 默认值」一节记录了这些默认值。
- 改动不是 bit-exact 旧默认输出；`kvQuant=int8` 本身就会改变贪心选择（此前 `progress.md:314` 也写过）。
- B / C 两个单独的改动都落到官方协议哈希，说明在本次 fixture 上两个量化变化方向都推到了同一条贪心路径；
  没有逐层数值对照，**不能**据此主张任一单独改动「数值等价于官方协议」之外的结论。
- 合意的语义对照是「新默认 == 官方协议配置」这条，已由表格第 2、3 行直接验证。

## 默认值的其它语义说明

- **`disableVision=true` 是默认值**：零选项服务为纯文本（与 Basalt pack 的 `images=off` 对齐）。
  带图请求在默认下不会加载 vision tower；需要视觉能力时显式传 `--model-option disableVision=false`。
- **非白名单 dense 权重回退**：`denseQuant=nvfp4` 的 `resolve_dense` 白名单只覆盖 attention/GDN/QSA/
  shared-expert 投影；lm_head、embedding、router、HC/PLE、shared gate 等走 `dense_fallback()=W4Group32`
  （旧默认这些是 BF16）。这一点在 `qwen4/src/qwen4/options.rs` 的注释与单测里有明示；本表 A/B/C 的
  输出差异就是「NVFP4 + W4 回退」和「KV int8」两者叠加的结果。
- 本记录没有 KLD/top-1 质量数字：Kestrel 仓库目前没有质量套件，与 BF16 的分布距离**未确认**。

## 未覆盖

- 只测了一个 fixture（struct，98 token prompt，greedy）。conv / prose 采样场景与长上下文未做哈希对照。
- 没有与 Basalt pack 的同 prompt 输出做逐字节比较。

## 相关工具问题（同一轮发现，非本记录主题，记在此处备查）

- `kestrel-core/scripts/local_patch.sh` 此前只把 manifest 直接依赖的 core crate 写进
  `--config` patch；`kestrel-model-qwen38` 通过本地 qwen4 间接依赖另外 9 个 core crate，于是同一 crate
  以本地 path 和 git `v1.0.0` 标签两种版本出现，`check.sh --all` 在 qwen38 上 133 个 `E0308`。
  已修：qwen38 侧把本地 `../kestrel-model-qwen4/Cargo.toml` 里的 core 依赖一并补进 patch（qwen4 自身
  patch 输出逐字节不变）。修后 qwen38 在 `check.sh --all` 里 21 passed / 0 failed。
- 同一轮 `check.sh --all` 在 qwen4 上暴露 6 个失败（`tests/qwen4_dflash2_e2e.rs` 1 个、
  `tests/qwen4_media_engine_e2e.rs` 5 个），都是 `device kvQuant=int8 requires head_dim divisible by 64,
  got 16`：合成小 fixture 的 `head_dim=16`，而 `0c3beee` 的 `hf_default()` 让 `for_reader`/`for_model_dir`
  默认 `kv_quant=Int8`。在 `e9c4f80` 上同两组测试通过。属 `0c3beee` 引入的测试层回归，需在 qwen4 侧修
  （测试显式 `kvQuant=none` 或在默认策略里按 `head_dim` 判定）。
## DFlash2 selector pair 权重 0.6（temper，2026-12-30，kestrel-core）

改动：`crates/kestrel-dflash2/src/runtime/weights.rs` 在加载期把 `candidate_selector.successor_codebook`
乘 `SELECTOR_PAIR_WEIGHT = 0.6`（`load_matrix_scaled`）。等价于 selector 的
`score = unary + 0.6 * transition`（Basalt `src/models/qwen4exp/decode/dflash2_load.cpp` 的
`pair_weight_`，commit `15ac95124` "temper DFlash 2 pair scores before selecting drafts"）。
只作用于 draft 选稿分数与 `1/z` 置信度；**target logits 与 verify 规则未动**（verify 仍是精确贪心比对）。

**这不是 WINDOW_DIVERGENCE 的「窗口形状」类改动，而是 draft 选稿的数值语义变化。**
乘 0.6 发生在 W4/W8 量化之前（`prepare_f32_values`），所以是「重新量化后的 0.6×」而不是
「先量化再乘 0.6」：对 `successor_codebook`（248320×256，1,986,560 个 group-32）离线重算：

| 量 | 值 |
|---|---|
| 与「先量化再 ×0.6」逐 code 不同的组 | 109,777 / 1,986,560（5.5%），最大 code 差 6 |
| f16 scale 从 normal 落入 subnormal | 16,620 组 |
| scale 下溢为 0、整组被清零的非零组 | 1,098 组（0.056%） |
| 相对精确 0.6× 的能量偏差 | 约 1.4% RMS（rms dev 7.1e-4 vs rms ref 4.95e-2；相对 L2 误差由 9.6% 变为约 1.4% 能量偏差） |

原因：`quantize_w4_group32` 用 f16 存 scale（`scale_to_f16(max_abs/7)`），×0.6 把 scale 压到
f16 subnormal 甚至 0（下溢，不是溢出；纯 f32 运算，确定性）。

**实现路径选择**：Basalt 把 0.6 乘在 score 上（`us*lp + cs*v`，pick 与 q 同源）；Kestrel 不改
kernel、乘在 codebook 上。数学上 `Σ (pred·h)·(0.6·succ) = 0.6·Σ (pred·h)·succ` 等价，差异仅在
上面的重新量化偏差；它只影响 draft proposal 分布，不会进入 target 数值或 verify。

**输出影响**：greedy 输出在 p2/p8/p24/decode 与基线逐字节一致，p64 翻转（`533acbdb` → `72eded97`），
归因为高置信度窗口变宽（verify 行数变化）——这一类属 `WINDOW_DIVERGENCE.md` 已登记的窗口形状类；
temper 本身（codebook 重定量）是独立的数值语义变化，此处显式登记，不是静默改精度。

## DFlash2 stated-chance 先验（2026-12-30，kestrel-model-qwen4）

改动：`kestrel-model-qwen4` 的 `src/engine/speculative/cost.rs` 把 `ChanceRates::rate` 的先验从
`draft_cum_acc(p)`（DFlash2 分桶表下沿）改成 `stated = p.clamp(0.0, 1.0)`（Basalt
`DraftPolicy::chance_rate`）；`window.rs:195` 的 doc 同步改为 stated chance。只影响
`cost_window_rows` 选的 verify 窗口行数，**不改 target logits、不改 verify 规则**。

- **归到窗口形状类**（`WINDOW_DIVERGENCE.md`）：p2 的 greedy hash 翻转
  （`9f8da4d8…4f0c` → `3ac70c96…dca0`，ct 83→128）已归因为窗口行数变化导致多行 forward 的
  tiling 舍入翻转；p8/p24/p64/decode 干净跑与基线逐字节一致（#66 两次独立干净跑复现）。
- **`lookup_policy.rs:99` 保留分桶表**（`draft_cum_acc`）是**有意的**：它作为 suffix-lookup
  窗口必须超过的 yardstick（`MARGIN`），与 neural 宽度用的 `ChanceRates` 用途不同。统一后实测
  `live_step1` 从 4.11 掉到 3.52 tok/round（基线 3.36），不划算，所以两套先验并存并在此登记。
- **A/B（#66，同 L62 probe 口径，零 `--model-option`，RTX 5060 Ti 16G）**：`live_step1` 3.36 →
  4.11 tok/round（+22%，tok/s 154→181）；`replay_p2` 2.34 → 2.23 tok/round（−5%，但 tok/s
  89→101，out 83→128）；p8/p24/p64/decode 不变（2.35/3.21/2.12/7.37）。
- **门禁（#66 冻结副本）**：fmt 0、qwen4 clippy strict/prod rc=0、core clippy rc=0、probes qwen4
  `0 0 0 0 0 0 0` / core `10 0 0 0 18 0 0`、guardrails passed、qwen4 lib 304 passed / 4 ignored、
  行数最大 496。提交进主树时（#68）在全新 target 上重跑 `check.sh --all` 与 GPU conformance。
