# 二轮高质量短返时成功样例（2026-12-15 Phase-1 精选）

> **状态声明**：本目录 4 份脱敏摘录均来自独立训练域，已通过确定性冷复放、ms-swift 投影、§6.4 关键状态门禁及原标准零放松次级多模态 QA（`individual_pass`），但主多模态 QA 通道 `antigravity-klink` 因配额 403 仍标 `【待补】`。全部样例均为 **`未入训 / publish_blocked=true`**、`training_published=false`、`batch_pass=false`，仅用于离线复查与结构验证，绝不授予训练入库资格。完整汇总见[二阶段进展总报告](../../../../docs/stage2-round2-progress-20261215.md)。

四条案例覆盖三套独立硬件轨迹来源（`CPU-Mesa` Cat A、`A800-SM80` Wave-1、`B300-SM103` Wave-2），展示二轮数据飞轮最核心的四项质量信号：

1. **§6.4 关键状态救回短返时扰动轨**：[受扰奶酪盒](cheese-perturbed-short.json) 与 [小盅上受扰黑碗](ramekin-bowl-perturbed.json) 均在 7 步内干脆完成恢复，仅在首步给出精准定性反思，普通搬运步保持 `reflection=""`；旧版硬计数门禁（扰动轨强制 3–6 条反思）会将其误杀，§6.4 双栏门禁将其无损救回。
2. **主动松爪脱离 + 零旁物位移**：四条案例终步均显式发出张爪指令（`width +7.5` 至 `+7.8`），冷复放核实 `open_clear`（无残留接触）且首尾外视角旁物零位移。
3. **40–60 Token Post-Success Skill**：四条事后提炼的 Skill 经锁定 `s1novqa` 分词器实测均严格落在 `[51, 52]` tokens（去标题行）/ `[59, 60]` tokens（含标题行），无省略号截断、无 `cm`/`mm` 数值、无特权词，且附显式 `abstain_if` 使用边界。
4. **双视角上下文折叠（离线复算 vs 在线 0 折叠）**：四例原始日志零修改，`online_omissions=0`；经 `loop_context.py` 双视角差值离线复算，四例均产生可复现的循环折叠事件，可用 `active_context` 逐窗对照。

## 四条精选案例总览

| 轨迹 | 来源波次（硬件） | 学生失败历史，折叠前 → 后 | 教师步数 | 门禁对照（旧计数 vs §6.4） | Skill 长度（含标题） | 终帧证据 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [受扰奶酪盒短返时](cheese-perturbed-short.json) | Cat A（`CPU-Mesa`） | 77 → 65 | 7 | 拦截 → **§6.4 救回** | 59 | 主动张爪，已脱离 (`open_clear`) |
| [小盅黑碗碗沿重抓](bowl-rim-release.json) | Wave-1（`A800-SM80`） | 73 → 69 | 7 | 通过 → 通过 | 60 | 主动张爪，已脱离 (`open_clear`) |
| [小盅受扰黑碗短返时](ramekin-bowl-perturbed.json) | Wave-2（`B300-SM103`） | 77 → 61 | 7 | 拦截 → **§6.4 救回** | 59 | 主动张爪，已脱离 (`open_clear`) |
| [木柜顶黑碗移盘](cabinet-bowl-release.json) | Wave-2（`B300-SM103`） | 57 → 38 | 8 | 通过 → 通过 | 60 | 主动张爪，已脱离 (`open_clear`) |

四例共 284 步学生失败历史，离线折叠 51 步（在线实际删除 0 步）。29 步教师动作完整保留，4 条首步短反思全部通过 7 轴双向一致性校验，无改写动作，无原始图像二进制与本地路径。

以 [受扰奶酪盒短返时](cheese-perturbed-short.json) 为例，教师 R0 首步短反思与动作同条返回，仅指出视觉偏移与即刻修正：

> 奶油奶酪受扰后向左前方偏移，夹爪再次下放后仍明显偏后、偏右且略偏高，导致抓取点不在全开的两爪之间。立即前移、左移。

事后提炼的 Skill（59 tokens 含标题 / 51 tokens 去标题，尚未回注源轨迹）：

```text
[已沉淀 Skill 记忆]
[场景/对象] 奶酪盒
[失败教训] 受扰左前移且爪偏右后
[可执行Skill] 全开前左移对准再合爪,试提离桌再入碗松爪。
```

## 本地复查

从仓库根目录运行，无需权重、GPU 或仿真环境，既不请求模型也不写训练数据：

```bash
cases=examples/trajectories/sft2/round2-progress-20261215
PYTHONPATH=src python3 -m real2sim_reflect.recovery_trace "$cases"/*.json
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/cheese-perturbed-short.json" --tier tier0 --after 10
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/bowl-rim-release.json" --tier skill --after 16
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/ramekin-bowl-perturbed.json" --tier tier0 --after 7
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/cabinet-bowl-release.json" --tier tier0 --after 8
PYTHONPATH=src python3 -m pytest -q tests/test_round2_progress.py
```

传入 `--checkpoint` 指向锁定学生检查点目录可额外复算 `s1novqa` 分词器精确 token 数。本目录文件仅包含脱敏后的可见末端状态、相对动作、定性短反思、双视角缩略图差值与复核标签；原图、仿真内部真值与私有回执留在实验环境。
