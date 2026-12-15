# SFT2 二轮轨迹示例

[2026-12-15 Phase-1 & Phase-2 高质量短返时成功样例](round2-progress-20261215/README.md)精选 7 条通过严标次级 QA `individual_pass`、零旁物位移的脱敏样例（含 Phase-2 `SGLang-CG-BF16` + `scenes.perturb` 增产案例、§6.4 救回短返时扰动轨与离线双视角折叠复算，均标 `未入训 / publish_blocked=true`）。

[四条冻结动作补标与 Skill](recovered-skills/README.md)从奶酪盒第二次滑脱讲起。可以对比原回复、补标和动作，逐步回放上下文为何折叠或保留。

[同一句 Skill 遇到相反的纠偏方向](skill-transfer/README.md)对照 32 个起点的四组学生实测、教师原始纠偏和两种上下文压缩方法。

[从教师接管到可复查的 Skill](teacher-skills/README.md)展示如何确认关键动作、折叠重复尝试、检查终局，再把经验写给下一次重试。

[学生真实重试的 20 份摘录与反例](recovery/README.md)保留当时的注入内容与成功路径。

[二轮成功与失败样例索引](review/more/README.md)汇总 T1 至 T4 共 128 个现场的结果，按失败类型对照 8 条成功示范、16 条拒收和 1 条暂缓轨迹，另列执行中止及反思不足的尝试。

[通过与拒收对照](review/README.md)包含三组轨迹、一条扰动轨迹和一份反思计数不足的尝试记录，并分阶段解释 T4 的 32 个现场为何只入选 4 条。

## 第一波采集诊断

[wave-1-excerpts.json](wave-1-excerpts.json) 来自第二轮 E78 NoVQA 550 学生第一波复跑。同步时已有 4 条采集通道写出结算记录，已结算通道的训练行发布数为 0，整波尚未验收。下列样例均为已落盘的采集证据。

| 字段 | 含义 |
| --- | --- |
| `trajectories` | 两条各 15 步的 Tier 0 学生原生成功轨迹。两条均核对了复放回执、成功终局和动作记录摘要。 |
| `sample` | 发布时重新分配的示例编号 |
| `kind` / `phase` | 原始锚点类型及学生尝试阶段 |
| `steps[].state` / `steps[].action` | 决策前的学生可见末端状态及该次执行动作 |
| `steps[].outcome` | 原生动作结果；整轨是否成功由轨迹级 `status` 和 `success` 记录 |
| `diagnostics` | 一个零动作排除和一个 Skill 格式失败，含原阶段状态及记录的请求数 |

示例只保留可公开字段。Tier 0 成功用于诊断，教师接管的正式 SFT2 监督后缀将等到整波结算、独立原生复放、训练隔离与发布验收通过后再补入。参阅[第二轮飞轮](../../../docs/flywheel.md)。
