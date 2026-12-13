# 持续同步公开仓库

每次训练、评测、推理或飞轮代码通过验证后，同步可移植的变更。每批轨迹结算后，更新[示例目录](../examples/trajectories/README.md)和该批状态。一次更新对应一个可复查的 Git 提交。完整谱系、原件及验收回执保存在实验记录中。

1. 在实验记录中核对源码版本、输入摘要、环境和验收结果。把通用逻辑、依赖以及配置模板的变更移入仓库，使用参数或本地配置传入环境信息。更新后从公开入口复验。
2. 为轨迹重建一份白名单投影。逐字段选取任务文本、学生可见状态、动作、可公开的反思或终态。核对训练域与留出域隔离。使用新示例编号，剥离原始标识、地址、图像及其路径、教师侧输入与测量、模型原始回包。SFT2 正式成功后缀还须通过原生终态复放和训练发布门槛。
3. 新增示例时在同目录记录数据阶段、投影来源与字段含义。仍在采集时，注明实际结算状态，可附已落盘的诊断摘录。文件使用小型可读 JSON。原始训练 JSONL、二进制、权重和运行日志保存在实验环境。
4. 阅读暂存差异，核对凭据、存储、网络和个人信息。运行下方检查，提交后按最新公开基线扫描每个待推送提交的文件版本及提交信息。扫描器输出规则和文件位置，人工复核仍需核对语义、来源和未覆盖的敏感信息。
5. 通过检查后推送，核对公开分支的 HEAD，并在实验交接中记录公开提交、示例索引、检查结果和待补项。

```bash
git fetch origin main
git diff --cached --check
python3 scripts/check_public_release.py --staged
python -m pytest -q
ruff check src tests scripts/check_public_release.py
ruff format --check src tests scripts/check_public_release.py
# 提交本次公开变更后，再检查整个待推送范围。
python3 scripts/check_public_release.py --base origin/main
git push origin HEAD:main
git ls-remote origin refs/heads/main
```
