# 训练数据契约

## 隔离与溯源

所有 JSONL 文件采用 UTF-8，每行一个对象。`sha` 字段是 SHA-256 十六进制摘要，调用方应从已核对的清单读取。清单内的文件路径由私有数据准备流程填充。跨机器移动后，先重新生成路径与摘要。训练域、开发域和正式评测域在生成动作前先按数据来源、任务、初态、重置态和近重复关系划分。程序做精确散列复验，近重复剔除由上游数据盘点完成。

- `protected.jsonl` 每行有一个 `sha256`，包括所有不得用于本轮补数的初态和重置态。对增量搜索还应加入现有训练集。
- HDF5 训练候选清单包含 `id`、`suite`、`task_id`、`demo`、`source`、`source_sha` 和 `initial_sha`。初态散列按小端 float64 顺序计算。每个演示需要原生状态、末端位姿、动作、奖励和结束标记。
- 原生 LIBERO 初态清单使用 `id`、`suite`、`task_id`、`trial_id`、`initial_sha` 和 `shard`。每个训练域场景只出现一次。
- 所有证据先在持久化磁盘生成，明确区分候选计划、物理成功回执和最终训练行。只提交代码，不提交这些文件。

## 动作生成与复验

在普通 LIBERO 的 CPU Mesa 环境执行。`project` 读取演示并搜索 6–14 个决策的相对末端动作。保留接触边界，用轨迹偏差、旋转和抬升选择其余关键帧。规划成功只产生候选。第二次在独立场景重新执行，逐步核对物理步数、原生命令散列、状态与奖励。相机使用同步的镜像场景，渲染不能改变执行中的物理状态。

```bash
export CUDA_VISIBLE_DEVICES='' LIBGL_ALWAYS_SOFTWARE=1
python -m real2sim_reflect.project \
  --roster "$HDF_ROSTER" --roster-sha "$HDF_SHA" \
  --protected "$PROTECTED" --protected-sha "$PROTECTED_SHA" \
  --output "$SEARCH_DIR" --workers 4
python -m real2sim_reflect.demonstrations \
  --roster "$SEARCH_DIR/plans.jsonl" --roster-sha "$PLANS_SHA" \
  --protected "$PROTECTED" --protected-sha "$PROTECTED_SHA" \
  --output "$REPLAY_DIR" --workers 4
```

`PLANS_SHA` 取自搜索输出 `summary.json` 的 `sha256`。成功重放的 `proof.jsonl` 及 `summary.json` 中的 `proof_sha` 可作为导出输入。新增轨迹要求终局奖励、打开的末端指令、实测张开、无残余指接触，并拒绝物理告警。

对已去除重复初态的训练演示，可给 `project` 增加 `--search contact`。它在第一次抓取前调整关键帧接近位置，也可在接近放置点的过程中张开夹爪。没有夹爪动作的推、拉演示仍会尝试不同的接近位置。可用 `--per-task 2 --tries 16` 限制初试规模，最大尝试次数为每个初态 48 次。所有尝试都从原始初态重置，交给同一 PEAR 控制器执行。

如果示范包含多次抓放，或接近放置点时尚未完全松爪，可以对仍未入库的初态使用 `--search phases`。它保留原示范的抓放顺序，分别调整首次和后续抓取前的接近位置，尝试在放置前提早张开夹爪。搬运中和松爪时都不施加接近偏移。松爪和移动共用一次决策，腾出的决策可以保留中途转弯和抬升。每个初态最多尝试 48 次，每条规划仍限 6 至 14 次决策和 520 个底层动作。每次扩充训练池前均需更新禁用初态及复位状态清单，排除已有轨迹、评测与接管预留场景。

成功且满足松爪条件的规划进入 `plans.jsonl`，仍需按上面的命令重新渲染和验收。若任务已经成功、全程未改变夹爪宽度、末态夹爪张开且仍有指部接触，搜索器会保留一份供诊断的备选轨迹。仅当该初态没有满足松爪条件的规划时，才会把备选写入独立的 `open_contacts.jsonl`。回执中的 `open_contact_sha` 对应这份文件。仅在 `open_contacts` 大于零时执行以下复验。

```bash
python -m real2sim_reflect.demonstrations --diagnostics-only \
  --roster "$SEARCH_DIR/open_contacts.jsonl" --roster-sha "$OPEN_CONTACT_SHA" \
  --protected "$PROTECTED" --protected-sha "$PROTECTED_SHA" \
  --output "$CONTACT_REPLAY_DIR" --workers 4
```

诊断复验同样检查每次原生命令、状态、奖励和终局接触。输出的训练清单必须为空。常规导出拒绝诊断标记与训练候选混用。

已预留接管或开发初态时，在筛选和导出两步都传入相同的 `--reserve "$POOL_ROSTER" "$POOL_SHA"`。此选项可重复指定，每份题单逐行包含 `initial_sha` 和 `reset_sha`。传入的摘要必须来自冻结时的记录。训练初态命中任何保留重置态，或两个轨迹的初态与重置态交叉重复，都会中止。单条轨迹重置前后相同允许保留。两步输出的 `separation` 字段分别记录参与筛选和实际导出的范围，核对其中的 `panels` 和 `reserved` 即可确认使用了相同的排除清单。诊断专用记录、非成功轨以及空的排除文件都会被拒绝。

合并已有回执时，`curate` 先校验来源摘要并检查初态与重置态互斥。按任务轮转采样，确保覆盖所有 40 个任务。默认只选保守松爪判定通过的轨迹。可选的 `--allow-uncertain-for-coverage` 只为无法覆盖的任务各保留一条终态不确定的成功轨，总占比不能超过 10%，并在摘要按任务单列。末次非零夹爪命令与物理松爪判定须分开报告。

```bash
python -m real2sim_reflect.curate \
  --proof "$ORIGINAL" "$ORIGINAL_SHA" --proof "$ADDITIONS" "$ADDITIONS_SHA" \
  --rosters "$ROSTERS" --target 800 --output "$SELECTION_DIR"
```

## 终态复验与来源配比

终局任务成功和松爪证据分别计数。只有电机命令和实测宽度均超过浮点容差 `1e-6`、无指部接触、末次非零夹爪指令未闭合且没有未松爪标记时，才记为保守松爪。积分器在零点可能留下极小正残差。任何旧回执参与重选时都按同一容差重新计数。导出增加 `--require-release-limit` 可以拒绝末态不确定率超过 10% 的候选集。

`refine` 在已验收的训练初态上尝试调整最后几步的松爪时机。先从原始初态重放未改动的前缀，校对每步物理结果，再调整动作。候选必须在另一个独立场景按原生命令重放成功，通过末态复验后才替换原回执。未解决的初态保留原回执及不确定标记。输出与原清单共享起点，不能直接拼接。重新规划的 Astra 来源在摘要中单列为 `astra_replanned`，保留原轨摘要和开始修改的步序。

重新规划的 Astra 轨迹在第 0 步读取 PEAR 执行稳定化最后一步时保存的两路图像。在另一场景重设同一个物理状态，可能生成略有不同的图像。已有清单可用下列命令复验。它对每条重新规划的 Astra 轨迹独立执行原生重置和完整动作回放。第 0 步两帧必须与原生观察逐字节相同，后续帧、物理状态、指令、动作、奖赏、终态和初态分区必须与输入一致。输出清单沿用原始顺序和未改动的轨迹，另存旧轨迹与新轨迹的摘要映射。使用新清单重新导出并核对标签，旧训练运行仍引用各自冻结的清单。

```bash
python -m real2sim_reflect.refresh_native \
  --proof "$MATCHED_DIR/proof.jsonl" --proof-sha "$MATCHED_SHA" \
  --rosters "$ROSTERS" --reserve "$POOL_ROSTER" "$POOL_SHA" \
  --output "$REFRESHED_DIR"
```

对原搜索仍未解决的放置轨，可另用 `--release-search split`。它保留最后一次抓取及之前的动作，尝试将最后一至两步拆成携物靠近和原地张开，每条最多 50 种方案。以闭合结束、未抓取、已经提前张开的轨迹不会走这条路径。每个方案都从原始初态开始，重放前缀、检查成功和松爪，再独立渲染复验。建议用已有的复验清单作为输入，输出到新目录。传入 `--reserve "$POOL_ROSTER" "$POOL_SHA"` 后，重规划前后都会核对保留初态和重置态。

如果最后一段平移在接近目标时提前停止，可再用 `--release-search withdraw`。先用最后一步的实测位姿和指令估计目的地，再从候选切点计算仍需移动的距离。夹爪保持抓取，接近目标后边张开边向上撤手。每条最多尝试 48 个方案，保留最后一次抓取，跳过已松爪的搬运段和含旋转的改动。达到成功终态后立即结束，禁止追加动作补写松爪。所有候选都要重新验证物理成功、终态和图像。

```bash
python -m real2sim_reflect.refine \
  --proof "$NATIVE_PROOF" --proof-sha "$NATIVE_SHA" \
  --rosters "$ROSTERS" --output "$NATIVE_REVISED"

python -m real2sim_reflect.refine \
  --proof "$DEMO_PROOF" --proof-sha "$DEMO_SHA" \
  --hdf "$HDF_ROSTER" --hdf-sha "$HDF_SHA" \
  --rosters "$ROSTERS" --output "$DEMO_REVISED"

python -m real2sim_reflect.curate --match-sft1 \
  --proof "$NATIVE_REVISED/proof.jsonl" "$REVISED_NATIVE_SHA" \
  --proof "$DEMO_REVISED/proof.jsonl" "$REVISED_DEMO_SHA" \
  --rosters "$ROSTERS" --output "$MATCHED_DIR"
```

`--match-sft1` 保留 200 个既有 Astra 训练初态，从经严格复验的 HDF5 轨迹中按套件补齐 600 个初态。优先补训练样本较少的任务。任何套件配额不足、缺任务或不确定率超限均停止。输入为合并好的分来源回执，各清单内部及彼此之间必须去重。

| 来源 | Spatial | Object | Goal | LIBERO-10 |
| --- | ---: | ---: | ---: | ---: |
| HDF5 | 132 | 131 | 132 | 205 |
| Astra 含经复验的重规划 | 39 | 95 | 58 | 8 |

## 预登记训练场景

在完整的训练域原生清单中先排除 PEAR 开发集的每任务一个初态，再按固定散列顺序选样。以下示例只在 CPU 渲染记录起始状态和双视角首帧。正式采集前仍需核验 SFT1 晋级条件和推理权重。

```bash
python -m real2sim_reflect.starts \
  --roster "$NATIVE_ROSTER" --roster-sha "$ROSTER_SHA" \
  --protected "$PROTECTED" --protected-sha "$PROTECTED_SHA" \
  --per-task 4 --shards 8 --output "$POOL_DIR"
```

## 核对真实失败前缀

只在 SFT1 达标并确认所选检查点与评测分数对应后采集。使用独立的训练起点清单 `pool.jsonl`。训练场景的首帧、初态和重置态与常规、动态、Plus 的评测面板分别比对。运行平台在加载模型时核对权重摘要，并保留对应服务的就绪、归属和完成记录。完成设备分配、资源保护和独立复核后，每个已分配的客户端在原 PEAR 环境执行一个分片。

```bash
ROSTERS="$POOL_DIR" bash scripts/eval.sh pool "$SHARD"
```

采集控制器需要独立记录以下字段并交付回执文件和其 SHA-256 摘要。摘要应来自已核验的采集记录。仅凭文件中的模型名无法证明服务的实际权重。

| 回执字段 | 取值或依据 |
| --- | --- |
| `model`、`step` | SFT1 评测报告中成对出现的服务名和训练步数 |
| `panel`、`preflight` | 固定为 `pool` 和布尔值 `false` |
| `scores_sha` | 所选阶段的 `scores.json` 文件摘要 |
| `checkpoint_sha` | 加载时已核对的 `checkpoint` 审计结果文件摘要 |
| `roster_sha`、`protected_sha` | 训练起点清单和排除清单的文件摘要 |
| `results` | JSON 对象，以全部采集场景 ID 为键，各自的 `result.json` 文件摘要为值 |

在原客户端环境中执行以下 CPU 复验。保留模型请求时使用的图像路径和编码库版本。

```bash
CUDA_VISIBLE_DEVICES='' LIBGL_ALWAYS_SOFTWARE=1 \
  python -m real2sim_reflect.takeover \
    --baseline "$BASELINE_REPORT" --checkpoint "$CHECKPOINT_AUDIT" \
    --receipt "$COLLECTION_RECEIPT" --receipt-sha "$COLLECTION_SHA" \
    --roster "$POOL_DIR/pool.jsonl" --protected "$PROTECTED" \
    --root "$RESULT_DIR/pool/$MODEL_NAME" --output "$TAKEOVER_DIR"
```

程序先按已冻结的请求顺序重建每一条图文请求，核对返回动作与 PEAR 的真实奖励、终止状态和分片计数。只有未成功、协议完整且出现可观察停滞或回退的轨迹才进入物理回放。切点最早在完成两个动作之后，最多取前四步的双视角帧。第一个恢复提示只可看到切点的当前观测和此前上下文。切点处原本失败的下一动作不进入提示或训练标签。

`checks.jsonl` 给出所有场景的核验状态。`indices.jsonl` 只保存可接管位置及回放证明，供恢复采样时按原记录取回。它们均不得用作 SFT 输入。成功恢复后仍需重新回放整个后缀并按下述规则筛选。

## 训练行

`export` 检查回执所指的 `result.json`、`trace.json`、`rows.json` 和每个视角文件。初态、结果、执行步、双视角图像和重建后的对话必须一致。终止前的非终局状态只能为 `reached` 或 `stopped`。一条行记录只含 `messages` 与 `images`，恰有 system、user、assistant 三个角色。所有机器人行用同一个系统提示。双视角顺序固定为正面、手腕。动作按 x、y、z、roll、pitch、yaw、width 排列，每项恰好一位小数。

Full 另需 `CLEVR_ROOT/train/rows.jsonl`、`train/proof.jsonl` 及 `validation/proof.jsonl`。训练行提供 `id`、`family=vqa`、一张图片和三条消息。训练回执提供 `id`、`split=train`、相对图像路径 `image`、文件 `sha256` 和像素摘要 `pixels`。验证回执至少提供 `pixels`。问答为独立的图像短答任务。Full 中问答行占比限定在 10% 到 15%，使用相同的像素排除集。

## 恢复与晋级

`recovery.project` 的输入为经独立回放核验的指令、真实模型接管前缀、成功恢复后缀、终态判定和目标分词器的计数函数。它只输出后缀的单步监督样本。调用方必须用冻结的模型标识和原始请求记录证明前缀来自当前 27B 学生，单元测试和人工标注的开发样例不得进训练集。

1. 失败轨不导出。恢复轨必须有成功终态、可信松爪、实际执行记录以及逐帧散列。
2. 触发仅限移交或扰动、抓取失败或滑落、停滞或受阻、回退。其余步骤的反思为空。非空反思限 40–60 tokens 和 25 个单词，拒绝数字、厘米毫米单位、特权描述和控制标记。对位移及夹爪变化超过半厘米的分量做双向方向检查，匹配率至少 98%。
3. 整轨和恢复段各自的反思比例均为 15%–30%。每次构造学生输入都只取允许的字段。首个恢复步保留最后 2–4 个先前决策的 7 维动作、状态、结果和每一步的两张历史帧。所有上下文、图片和模板文本的标签为 -100。
4. 先用 `audit_sft --stage 2` 检查真实模板。SFT1 晋级要求常规成功率至少 30%、零成功任务占比严格低于 25%、JSON 合法率至少 99%。
5. 进入 RL 前，同一题单的动态恢复率至少提高 15 个百分点，常规成功数不能下降。逐条核对反思，精度至少 80%，禁止含违规距离的输出。评审清单每行包含 `panel`、`case`、`trace_sha`、从零计数的 `turn` 与布尔字段 `correct`。缺项、重复、无反思或哈希不匹配时拒绝晋级。
