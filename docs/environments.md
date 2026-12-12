# 环境依赖

公共部分使用 Python 3.10 以上版本。以 [PEAR 源码修订](https://github.com/mit-han-lab/pear/tree/d604856a1b16fdccd47e22a27d4dd935e3a62014) 和该修订配套的 verl 为准。按上游安装说明准备独立环境，设置 `PEAR_ROOT`。不要在已登记的共享环境中原地安装或升级。每个环境可以从本仓库根目录运行 `python -m pip install --no-deps -e .`，也可在 `PYTHONPATH` 添加 `src`。

| 用途 | 依赖约束 | 运行说明 |
| --- | --- | --- |
| 开发 | `pyproject.toml` 的 dev 组 | 协议、标签、门槛、去重和数据切分测试 |
| SFT | [sft.txt](../requirements/sft.txt) | Python 3.12，CUDA 12.9 的 PyTorch 与 torchvision，ms-swift 4.6.2，ZeRO-3，bf16，SDPA |
| 仿真 | [sim.txt](../requirements/sim.txt) | PEAR、本地 LIBERO 资产、对应的 robosuite、Mesa EGL。普通和 Plus 分开安装 |
| CLEVR | [clevr.txt](../requirements/clevr.txt) | EvalScope 1.13.0，在独立环境读取本地图片与短答题 |
| 汇总及 RL | [pear.txt](../requirements/pear.txt) | PEAR 自带的 verl 与运行依赖。约束文件记录主要版本，不能单独代替上游安装 |
| 推理 | SGLang 多模态服务器 | 采用支持目标模型的构建，绑定回环地址。实测运行时使用 PyTorch 2.13.0 的 CUDA 13.0 构建与 sglang-kernel 0.4.6.post1 |

SGLang 运行时为本地源码构建，包元数据没有可复用的发行版本号。迁移时先校验 `python -m sglang.launch_server --help` 对 [服务参数](../scripts/serve.sh) 的支持，再做已复核的单卡试跑。内联传输适配只作用于该服务进程。也可接入同主机、兼容 OpenAI 多模态接口且能返回 token 用量的本地服务。不可把实验图像发往外部接口。

仿真环境要能找到 `LIBERO_CONFIG_PATH`、Mesa 动态库和驱动。运行前设置 `CUDA_VISIBLE_DEVICES=''`、`LIBGL_ALWAYS_SOFTWARE=1`、`GALLIUM_DRIVER=llvmpipe`、`MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl` 与 `EGL_PLATFORM=device`。隔离不同环境的缓存与输出，使用支持原子硬链接的持久化文件系统。训练和仿真使用磁盘临时目录，禁止将数据、模型、批次或缓存放进共享内存。

## 运行保护

每次 GPU 启动前核对真实任务归属、封存清单、原有守护、显存与内存预算。平台控制器在独占锁内执行现场检查和退出回补。代码仓库不携带任何特定平台的主机、进程清单和控制权限。工作内存及共享内存分别设置 85% 告警、95% 停止本实验的保护。共享内存计量上限取 8,000,000,000 字节与实际 tmpfs 容量中的较小值。推理时区分整卡采样和特定进程归属，不能把同卡保活的读数作为模型自身负载。

## 强化学习

[RL 入口](../scripts/rl.sh) 使用 `python -m pear.trainer.main`。配置为 PEAR 异步 rollout、verl GRPO、每组 8 个样本、默认 50 次更新，基于环境终局奖励和原生动作执行检查，另加高频反思与过长回答惩罚及 KL 锚定。RL 的额外系数是可调实验初值。当前仅配置 LIBERO，RoboDojo 扩展需要独立的任务白名单和留出集。

```bash
python -m real2sim_reflect.rl_split \
  --roster "$TRAIN_ROSTER" --roster-sha "$TRAIN_ROSTER_SHA" \
  --protected "$PROTECTED" --protected-sha "$PROTECTED_SHA" \
  --output "$RL_EPISODES"
bash scripts/rl.sh --config
```

`MODEL` 为本地权重目录，`OUTPUT_DIR` 为新目录。训练时设置 `RAY_ADDRESS`、`LIBERO_CONFIG_PATH`、`LIBERO_PYTHON`、`LIBERO_MESA_DIR`，由已有的 PEAR 集群分别提供 trainer、rollout 和仿真资源。`GPUS_PER_NODE`、`TRAINER_NNODES`、`ROLLOUT_NNODES` 取实际部署值。所有节点须能解析相同的代码与数据路径。

正式启动还需填写基线与候选报告名和目录、逐反思评审文件与摘要、EpisodeDataset 索引摘要，参数名见脚本。适配层与 PEAR 共用学生系统提示和裸 JSON 动作解析。PEAR 在 RL 中原生累计对话历史，SFT 和独立闭环评测使用压缩回执。现阶段只验证了原生配置组合、数据读取、解析器和检查逻辑。上卡前需另行确认完整 rollout 的上下文预算和分布式更新行为。
