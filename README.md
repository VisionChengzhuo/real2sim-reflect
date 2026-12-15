# Real2Sim Reflect

用双视角图像控制机械臂。模型每次输出一个相对末端动作。普通步骤留空反思，只在观察到异常后给出简短的定性纠正。

| 环节 | 执行框架 | 本仓库负责 |
| --- | --- | --- |
| 轨迹生成 | PEAR LIBERO 和 MotionController | 关键帧投影、原生动作闭环复现、终态核验与去重 |
| SFT | ms-swift 官方 `sft` 与 DeepSpeed ZeRO-3 | 数据导出、Qwen 模板插件、标签检查和参数模板 |
| 具身评测 | PEAR Harness | Episode、环境 rollout、冻结题单、逐案复算和官方聚合 |
| 视觉问答 | EvalScope `run_task` | CLEVR 多模态适配、精确匹配和短答格式检查 |
| RL | PEAR 的 verl GRPO | 学生协议适配、训练初态切分、晋级检查和配置组合 |

## 快速检查

只跑本地测试时无需权重、CUDA 或仿真数据。使用 Python 3.10 及以上版本，在独立环境中从仓库根目录运行。

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check src tests
ruff format --check src tests
for script in scripts/*.sh; do bash -n "$script"; done
```

训练、仿真、推理、视觉问答和 PEAR 汇总应分别使用匹配的运行环境。先阅读 [环境依赖](docs/environments.md)。把 [配置模板](configs/example.env) 复制到本地，按实际分配填写路径。复制品和运行产物默认忽略。

```bash
cp configs/example.env configs/run.local.env
# Edit the copy before sourcing.
source configs/run.local.env
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

## 准备 SFT 输入

[数据契约](docs/data.md) 说明如何从训练域 HDF5 经原生控制器生成物理回执。训练使用经过校验的成功轨。失败尝试和特权标注只用于筛选，不作为目标。Full 和 NoVQA 共用相同的动作行和顺序，Full 再加入独立的 CLEVR 训练题。

```bash
python -m real2sim_reflect.export \
  --proof "$PROOF" --proof-sha "$PROOF_SHA" --rosters "$ROSTERS" \
  --vqa "$CLEVR_ROOT" --count "$VQA_COUNT" --output "$EXPORT_DIR"

CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.audit_sft \
  --model "$MODEL" --data "$TRAIN_FILE" --sha "$TRAIN_SHA" \
  --output "$AUDIT_FILE" --workers 4
```

`PROOF_SHA` 是已复核的成功轨清单摘要。`TRAIN_SHA` 取自导出摘要中对应分支的 SHA-256。审核程序通过实际 ms-swift 模板核对标签和图像，缺图、超长、提示泄漏或分支错配都会中止。输出目录必须是新目录。

## 用 ms-swift 训练

```bash
STAGE=1 bash scripts/sft.sh --print-command
STAGE=1 bash scripts/sft.sh
```

第二条命令启动分布式训练，只能在已获分配、完成独立复核并已部署资源保护的 GPU 节点执行。编排、身份校验和守护由运行平台提供。脚本不接管设备，不管理保活服务。每个分支分配独立的输出目录。脚本使用已有的设备可见性，训练只读本地权重，默认使用 PyTorch SDPA。

| 配置 | SFT1 | SFT2 |
| --- | ---: | ---: |
| 学习率 | 1e-5 | 5e-6 |
| 全局 batch | 32 | 64 |
| 默认轮数 | 2 | 1.5 |
| 最大上下文 | 8192 | 12288 |
| 模板 | `reflect_qwen` | `reflect_qwen_s2` |

全参更新语言模型与投影层，冻结视觉编码器。每卡微批为 1。ms-swift 管理梯度累积、优化器、调度器、分布式执行和断点。每轮最后不足整批的更新仍计入步数。`SWIFT_PYTHON` 可指定安装 ms-swift 的解释器。设置 `RESUME_FROM` 需要包含训练状态和 DeepSpeed 分片的完整检查点。

默认在每轮结束时保存一次，最多保留两个检查点。要对比 SFT1 的三轮权重，在命令前同时设置 `EPOCHS=3 SAVE_TOTAL_LIMIT=3`。使用 `SAVE_STEPS` 时，保留数按检查点个数计算。启动前按分片模型和优化器状态的总量核对可用磁盘空间。

SFT2 先读 `BASELINE_REPORT` 和 `BASELINE_NAME`，确认 SFT1 达标。接管只监督成功恢复后缀，首步带入接管前最后 2–4 步的完整状态、动作、结果及双视角历史帧。历史与图片不参与损失。非空反思与其余输出分别占本条样本一半的 token 权重，普通动作保持均匀权重。具体检查见 [恢复与晋级](docs/data.md#恢复与晋级)。

## 验收一轮权重

从 ms-swift 的训练状态读取轮次和优化器步数。给每个分支分别填写 `EPOCH` 和 `STEP`，`OUTPUT_DIR` 指向该分支的训练目录。以下检查适用于完整的 BF16 分片模型，需要 NumPy 和 CPU，无需加载 PyTorch 优化器状态。

```bash
CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.checkpoint \
  --base "$MODEL" --checkpoint "$OUTPUT_DIR/checkpoint-$STEP" \
  --epoch "$EPOCH" --step "$STEP" --workers 2 \
  --output "$OUTPUT_DIR/verified-$STEP.json"
```

校验器核对分片索引、每个张量的边界、形状和有限值，并逐个比对 SHA-256。它要求视觉主干与基座逐字节相同，投影层和语言模型都发生过更新。基座可含训练时未加载的 `mtp.` 辅助头，推理检查点只包含实际训练的模型结构。将核验通过的分片和对应分词器、预处理配置一起用于评测，并保留完整断点以便接续训练。

## 双轨评测

一次实验为两个模型各保留一份独立输出。使用同一套冻结的场景与题目。给本地推理服务设置 `MODEL_NAME` 和 `PORT`，每个服务只能看到一张已分配的卡。在服务环境启动 `bash scripts/serve.sh`。在对应的 CPU 环境运行客户端，按题单逐分片执行。

```bash
# Each command runs one shard in the corresponding environment.
bash scripts/eval.sh regular 0
bash scripts/eval.sh dynamic 0
bash scripts/eval.sh plus 0
bash scripts/eval.sh clevr 0
```

传入第三个参数 `--preflight` 可独立验证少量场景和 EvalScope 模拟响应。预检与正式评测须使用不同目录。汇总会拒绝预检、缺项、重复场景、重置变化、图像变化和预测记录不一致。

```bash
PYTHONPATH="$PWD/src:$PEAR_ROOT" python -m real2sim_reflect.report \
  --root "$RESULT_DIR" --rosters "$ROSTERS" \
  --models "$FIRST_MODEL" "$SECOND_MODEL" --steps "$FIRST_STEP" "$SECOND_STEP" \
  --output "$REPORT_DIR"
```

`scores.json` 给出分组、预算、成对胜负与 SFT1 门槛。`cases.json` 用于复算与差异定位。见 [评测协议](docs/evaluation.md)。

推理提速开关默认关闭。固定请求回放、场景复用限制、闭环验收和正式评测的吞吐复算见 [27B 推理速度实验](docs/throughput.md)。

## PEAR 与 verl

先从独立训练域构造 PEAR EpisodeDataset 文件。每个任务保留一个开发初态，正式评测题单保持隔离。`bash scripts/rl.sh --config` 只组合官方 trainer 配置，不启动集群。`--train` 另需通过 SFT2 晋级检查和运行平台独立复核。配置与验证边界见 [环境依赖](docs/environments.md#强化学习)。

## 示例与代码同步

[二阶段数据飞轮与 27B 加速并线全量进展（2026-12-15）](docs/stage2-round2-progress-20261215.md)汇总 Phase-1 + Phase-2 全训练库 `1,495/1,495 (100%)` 九波次总账（258/259 确定性通过、2,502 监督行、72 条严标次级 QA `individual_pass`、合规扰动 `10.7×` 增产、全量 `publish_blocked=true`）与 SM80 唯一全 4 面板零掉分服务端突破 `SGLang-CG-BF16 (1.84×, 83/220) + G1 + G2`，配套[七条精选脱敏样例](examples/trajectories/sft2/round2-progress-20261215/README.md)。

[原动作补标与 Skill 回放](examples/trajectories/sft2/recovered-skills/README.md)对照学生旧记忆、教师纠偏与事后提炼的 Skill，展示哪两步可以省去，以及腕视变化何时会阻止压缩。

[同一句 Skill 遇到相反的纠偏方向](examples/trajectories/sft2/skill-transfer/README.md)对照 32 个起点的四组学生实测、教师原始纠偏和两种上下文压缩方法。

[教师接管后，学生下次该记住什么](examples/trajectories/sft2/teacher-skills/README.md)用十二条真实轨迹演示关键步短反思、双视角重复检查、上下文压缩和 Skill 改写。

[二轮成功与失败样例索引](examples/trajectories/sft2/review/more/README.md)汇总 T1 至 T4 共 128 个现场的结果，按失败类型对照 8 条成功示范、16 条拒收和 1 条暂缓轨迹，另列执行中止及反思不足的尝试。

[二轮通过与拒收对照](examples/trajectories/sft2/review/README.md)列出 T4 各阶段入选数，可逐步对照失败反思和纠正动作。

[SFT1 和 SFT2 轨迹示例](examples/trajectories/README.md)提供脱敏后的真实数据摘录。[第二轮飞轮](docs/flywheel.md)说明采集和监督行投影入口。

跟随验证结果按[公开同步流程](docs/public-sync.md)更新代码和示例。完整权重、图像、题单、原始轨迹、评测回执、日志、机器清单与凭据留在运行环境。
