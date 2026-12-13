# 双轨评测协议

## 输入

在首轮推理前冻结四个 JSONL 清单。每条有唯一 `id`、整数 `shard`。同一次比较的两个模型必须使用相同文件。环境重置采用场景种子 7，推理种子 0。正面和手腕图均为 512 × 512 RGB，按无损 WebP 存储。每个场景先检查原始初态和重置状态散列，再比对第一对渲染帧的散列。切换渲染环境可能会改变帧摘要，此时整组重新冻结后再比较。

| 文件 | 数量 | 必要字段 |
| --- | ---: | --- |
| `regular.jsonl` | 80 | `suite`、`task_id`、`trial_id`、`initial_sha`、`reset_sha`、`first_frame`。4 套件，每套件 10 任务，每任务 2 初态 |
| `plus.jsonl` | 80 | 常规字段加 `name` 和 `category`。其中 40 局为 `robot` 初态位姿变化 |
| `dynamic.jsonl` | 60 | `suite`、`task_id`、`kind`、`demo`、`source`、`initial_sha`、`reset_sha`、`first_frame`、`history`、`native`、`event`、`before`、`after`、`reset`。移位、滑落、回滚各 20 局 |
| `clevr.jsonl` | 128 | 含 system、user、assistant 短答的 `messages` 和指向单张 PNG 的 `images`。用户消息起始为图片标记及换行 |

动态面板使用冻结演示的物理前缀。每项历史包含动作前后的状态散列、状态、动作、反思、执行结果、物理步数及原生命令散列。事件包含 `kind`、`step`、`joint`、`qpos`、`qvel`。仅当原生步数和积分状态与记录吻合时才应用事件，之后要求任务仍未完成。学生看不到物理事件参数。这个测试与收集真实 27B 失败前缀的训练任务分开。

## 执行

根据清单内的分片编号分别运行 `scripts/eval.sh`，服务标签与目录名必须一致。示例中每个模型有 4 个分片。在正确的环境中逐面板执行。CLEVR 走独立的 EvalScope 环境，Plus 走对应 LIBERO-Plus 环境。

```bash
for shard in 0 1 2 3; do
  bash scripts/eval.sh "$PANEL" "$shard"
done
```

客户端默认不重试，非法响应计入失败。PEAR 原生 Episode 的终局标记和正奖励共同确定操作成功。常规、Plus、动态分别记录合法 JSON 数、可执行数、终止原因、上下文溢出、生成 token 和用时。问答要求词表内的单个短答完全匹配，格式不符仍保留分母。汇总器复算 EvalScope 的 predictions、reviews 和 reports，并从原生 PEAR 评测器复核分组和总分。

## 预算

| 场景 | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- |
| 常规短程 | 6 / 240 | 10 / 350 | 15 / 500 | 20 / 650 |
| LIBERO-10、Plus、动态 | 10 / 350 | 16 / 550 | 24 / 800 | 32 / 1050 |

每格依次为决策步和物理步上限。B1–B3 从同一条 B4 轨迹按两种步数截断计分，不能把跨越步数上限的终局算作成功。墙钟时间包含渲染、排队和生成。并发运行期间各局时间存在重叠。每个分片使用新目录，保留分片清单、请求时间窗、轨迹和最终结果。汇总将预检记录、缺漏和输入漂移视为错误。

## 离线还原模型请求

在原客户端环境和保留原文件路径的运行目录内，按面板复核。使用该环境可保持图像编码库及其参数一致。将 `CASES_SHA` 设为先前验收的 `cases.json` 摘要。依次取 `regular`、`dynamic` 和 `plus` 作为 `PANEL`。

```bash
CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.request_checks \
  --root "$RESULT_DIR" --rosters "$ROSTERS" --panel "$PANEL" \
  --cases "$REPORT_DIR/cases.json" --cases-sha "$CASES_SHA" \
  --output "$REPORT_DIR/$PANEL-requests.json" --workers 4
```

该步骤逐局校验原回执和奖励，用对应双视角帧、历史动作、状态与反馈重建消息，再逐字节还原 HTTP 请求并比对请求摘要。验证只读图片与已有结果，不调用推理服务。它可以发现图像顺序、压缩方式、模板、模型标签和采样参数的漂移。权重本身的身份另由部署方记录并核对。

## 重复运行的逐步差异

同一模型服务标签在两个输出目录中各跑完同一机器人面板后，先核对两次的检查点摘要和服务参数，再用 CPU 逐案重建请求。

```bash
CUDA_VISIBLE_DEVICES="" python -m real2sim_reflect.repeatability \
  --runs "$FIRST_RUN" "$SECOND_RUN" --roster "$ROSTERS/regular.jsonl" \
  --panel regular --model "$MODEL_NAME" --workers 2 --output "$REPORT/repeat.json"
```

每次运行都必须有完整的面板、相同的冻结题单和原始图像。工具复算 PEAR 奖励、每个请求的历史、帧与字节摘要。每局按两次运行共有的步数对齐，从第 0 步开始依次比较相机、状态、请求、回复正文、停止原因及合法性、动作与执行。结果给出首个可观测分歧、动作首次变化位置、成败变化与已复核的请求数，不保存画面和对话。路径、到达时间和延迟不参与内容比较。

`same_request_reply_change` 统计首次分歧为回复正文且请求摘要一致的局数。它无法单独判定具体算子、精度或并发是否为原因。服务标签本身无法证明权重相同。该输出用于诊断，不参与晋级计分。

## 跨次运行核对任务覆盖

同一检查点重复跑完常规面板后，用每次已核验的 `cases.json` 和模型归档摘要比较结果。`--run` 依次接收逐案文件、该文件的 SHA-256、模型标签和已核验的权重归档 SHA-256。可重复传入两次或更多次。每次须独立完成 80 局。

```bash
python -m real2sim_reflect.coverage \
  --run "$FIRST_CASES" "$FIRST_CASES_SHA" "$MODEL_NAME" "$FIRST_WEIGHTS_SHA" \
  --run "$SECOND_CASES" "$SECOND_CASES_SHA" "$MODEL_NAME" "$SECOND_WEIGHTS_SHA" \
  --output "$REPORT_DIR/coverage.json"
```

先从各批次的部署记录核实权重摘要与推理配置。此工具不加载模型。它逐局比对初态、重置状态、种子和双视角首帧，拒绝复用相同的结果文件。每个任务有两个初态，一次运行中至少一个成功就计为覆盖。每套任务分成每次都覆盖、部分运行覆盖、从未覆盖三组。单局结果变化单独统计。诊断报告保留每次运行自己的晋级判断，不拼接各次的成功局。即使某个面板可单独复核，未通过整轮验收的记录仍只作诊断。

只将这些统计用于评估覆盖与可复现性。生成训练样本、定任务配额和挑选成功轨时不读评测结果。
