# 第二轮数据飞轮

最新 Phase-1 全波次数据总账、27B 加速消融与 Phase-2 扩产进展见[二阶段数据飞轮与 27B 加速并线进展（2026-12-15）](stage2-round2-progress-20261215.md)，精选脱敏高质量样例见[2026-12-15 Phase-1 精选样例](../examples/trajectories/sft2/round2-progress-20261215/README.md)。

[同一句 Skill 遇到相反的纠偏方向](../examples/trajectories/sft2/skill-transfer/README.md)对照 32 个起点的四组学生实测、教师原始纠偏和两种上下文压缩方法。

[教师接管后的十二份 Skill](../examples/trajectories/sft2/teacher-skills/README.md)对照学生失败、接管时的短反思和终局之后提炼的经验。要核对旧版重试时学生实际读到了什么，参见[学生重试记录与反例](../examples/trajectories/sft2/recovery/README.md)。下文的 288 步预算和正文长度校验属于第一波实现。

第二轮以 SFT1 NoVQA 550 步检查点为学生。采集从独立的训练域锚点开始，常规锚点与扰动锚点都要先精确复放。采集与 SFT2 训练发布分别验收。

SFT1 使用 [ms-swift SFT](../scripts/sft.sh)。550 步权重通过 [SGLang 配置](../scripts/serve.sh)以 `s1novqa` 名称提供服务。[PEAR 与 EvalScope 客户端](../scripts/eval.sh)执行具身和 CLEVR 面板。项目环境参数集中在[配置模板](../configs/example.env)。

| 入口 | 作用 |
| --- | --- |
| `flywheel.action_request` / `flywheel.decode` | 共用双视角评测请求，首轮带入最多四步接管历史。在线采集接受整数动作字面值，按同值解析后执行 PEAR 动作检查。正式评测继续要求一位小数。 |
| `flywheel.guidance_request` / `flywheel.decode_skill` | 为 Hint 和 Skill 构造双 PNG 请求。Skill 只接受完整的独立文本块，并用已验明的学生分词器约束记忆长度。 |
| `flywheel.recovery_funnel` | 分别从同一锚点恢复 Tier 0、Hint 和 Skill 尝试。未执行动作的首条失败单独记为排除，Skill 格式无效时终止此次采集。三个阶段均留下可用且符合重试条件的失败证据时，返回教师接管资格。 |
| `flywheel.training_rows` | 从独立复放确认成功的边界投影监督行，核对反思与动作属于同一次决策。历史仅进入用户上下文，输出使用已有 ms-swift 格式。 |

调用方负责验证锚点和图像内容、保存执行与传输回执、恢复模拟器以及处理教师传输错误。把模拟器恢复、学生 rollout、Hint 和 Skill 生成以回调传入。采集使用 32 次学生决策上限和锚点后 288 个原生步的预算，最多尝试三次教师接管。教师提供方、资源编排以及运行专用的注册表由实验环境提供。

公开实现来自第一波的独立复核运行时，包含同一系统提示的学生接入、双图像发包路径及零动作锚点排除规则。公开接口复用本仓库推理与学生协议，已用本地回归测试覆盖。运行时的现场复核和本地回归属于两份证据。

当前公开样例和训练行状态见[轨迹示例](../examples/trajectories/README.md)。正式 SFT2 训练仍使用 [SFT2 晋级和训练配置](../README.md#用-ms-swift-训练)。
