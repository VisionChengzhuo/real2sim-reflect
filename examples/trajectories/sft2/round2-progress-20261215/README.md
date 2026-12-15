# 二轮高质量短返时成功样例（2026-12-15 Phase-1 + Phase-2 精选）

> **状态声明**：本目录 7 份脱敏摘录均来自独立训练域，已通过确定性冷复放、ms-swift 投影、§6.4 关键状态门禁及原标准零放松次级多模态 QA（`individual_pass`），但主多模态 QA 通道 `antigravity-klink` 因配额 403 仍标 `【待补】`。全部样例均为 **`未入训 / publish_blocked=true`**、`training_published=false`、`batch_pass=false`，仅用于离线复查与结构验证，绝不授予训练入库资格。完整汇总见[二阶段全量进展总报告](../../../../docs/stage2-round2-progress-20261215.md)。

七条案例覆盖 Phase-1 与 Phase-2 全部核心技术里程碑（`CPU-Mesa` Cat A、`A800-SM80` Wave-1、`B300-SM103` Wave-2，以及 Phase-2 里程碑 **`SGLang-CG-BF16` + 合规训练域 `scenes.perturb`** 的 Wave-4 / Wave-4b），展示四项关键质量信号：

1. **§6.4 关键状态救回短返时扰动轨**：4 条扰动案例（[受扰奶酪盒](cheese-perturbed-short.json)、[小盅上受扰黑碗](ramekin-bowl-perturbed.json)、[盘盅间滑脱黑碗](between-dishes-slip.json)、[滑脱沙拉酱瓶入篮](dressing-slip-basket.json)）均在 7–8 步内干脆完成恢复，仅在首步给出精准定性反思，普通搬运步保持 `reflection=""`，由 §6.4 双栏门禁无损救回。
2. **终局接触诚实分列（`open_clear` vs `residual_contact`）**：6 条案例终步显式张爪脱离（`open_clear`）；Wave-4b [滑脱沙拉酱瓶入篮](dressing-slip-basket.json) 下探入篮即触发原生 `done`（无终步张爪指令），如实标为 `residual_contact`，不混为一谈；全部 7 例首尾外视角旁物零位移。
3. **40–60 Token Post-Success Skill**：7 条事后提炼的 Skill 经锁定 `s1novqa` 分词器实测均严格落在 `[50, 52]` tokens（去标题行）/ `[58, 60]` tokens（含标题行），无省略号截断、无 `cm`/`mm` 数值、无特权词，均附显式 `abstain_if` 使用边界。
4. **双视角上下文折叠（离线复算 vs 在线 0 折叠）**：7 例原始日志零修改，`online_omissions=0`；经 `loop_context.py` 双视角差值离线复算，5 例产生可复现的循环折叠事件，2 例无重复循环完整保留。

## 七条精选案例总览

| 轨迹 | 来源波次（硬件与引擎） | 学生失败历史，折叠前 → 后 | 教师步数 | 门禁对照（旧计数 vs §6.4） | Skill 长度（含标题） | 终帧证据 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [受扰奶酪盒短返时](cheese-perturbed-short.json) | Phase-1 Cat A（`CPU-Mesa`） | 77 → 65 | 7 | 拦截 → **§6.4 救回** | 59 | 主动张爪，已脱离 (`open_clear`) |
| [小盅黑碗碗沿重抓](bowl-rim-release.json) | Phase-1 Wave-1（`A800-SM80`） | 73 → 69 | 7 | 通过 → 通过 | 60 | 主动张爪，已脱离 (`open_clear`) |
| [小盅受扰黑碗短返时](ramekin-bowl-perturbed.json) | Phase-1 Wave-2（`B300-SM103`） | 77 → 61 | 7 | 拦截 → **§6.4 救回** | 59 | 主动张爪，已脱离 (`open_clear`) |
| [木柜顶黑碗移盘](cabinet-bowl-release.json) | Phase-1 Wave-2（`B300-SM103`） | 57 → 38 | 8 | 通过 → 通过 | 60 | 主动张爪，已脱离 (`open_clear`) |
| [酒瓶避顶上柜](wine-cabinet-release.json) | Phase-2 Wave-4（`A800-SM80 · SGLang-CG-BF16`） | 31 → 31 | 10 | 通过 → 通过（2 条反思） | 59 | 主动张爪，已脱离 (`open_clear`) |
| [盘盅间滑脱黑碗](between-dishes-slip.json) | Phase-2 Wave-4（`SGLang-CG-BF16` + `perturb`） | 75 → 56 | 8 | 拦截 → **§6.4 救回** | 59 | 主动张爪，已脱离 (`open_clear`) |
| [滑脱沙拉酱瓶入篮](dressing-slip-basket.json) | Phase-2 Wave-4b（`SGLang-CG-BF16` + `perturb`） | 52 → 52 | 7 | 拦截 → **§6.4 救回** | 58 | 下探入篮触发原生 `done` (`residual_contact`) |

七例共 442 步学生失败历史，离线折叠 70 步（在线实际删除 0 步）。54 步教师动作完整保留，8 条关键步短反思全部通过 7 轴双向一致性校验，无改写动作，无原始图像二进制与本地路径。

以 Phase-2 Wave-4 [酒瓶避顶上柜](wine-cabinet-release.json) 为例，教师在 R0 纠偏后于 R2 下探抵住瓶顶，当步即刻给出第二条短反思“先抬升再绕侧”并最终在 R9 主动张爪脱离：

> 夹爪在酒瓶上方下探时抵住瓶顶而提前停止，无法继续接近瓶身。立即抬升。

事后提炼的 Skill（59 tokens 含标题 / 51 tokens 去标题，尚未回注源轨迹）：

```text
[已沉淀 Skill 记忆]
[场景/对象] 酒瓶
[失败教训] 下探抵住瓶顶未及瓶身
[可执行Skill] 先抬离瓶顶再绕侧合爪,试提离桌再上柜松爪。
```

## 本地复查

从仓库根目录运行，无需权重、GPU 或仿真环境，既不请求模型也不写训练数据：

```bash
cases=examples/trajectories/sft2/round2-progress-20261215
PYTHONPATH=src python3 -m real2sim_reflect.recovery_trace "$cases"/*.json
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/cheese-perturbed-short.json" --tier tier0 --after 10
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/between-dishes-slip.json" --tier tier0 --after 8
PYTHONPATH=src python3 -m real2sim_reflect.active_context "$cases/cabinet-bowl-release.json" --tier tier0 --after 8
PYTHONPATH=src python3 -m pytest -q tests/test_round2_progress.py
```

传入 `--checkpoint` 指向锁定学生检查点目录可额外复算 `s1novqa` 分词器精确 token 数。本目录文件仅包含脱敏后的可见末端状态、相对动作、定性短反思、双视角缩略图差值与复核标签；原图、仿真内部真值与私有回执留在实验环境。
