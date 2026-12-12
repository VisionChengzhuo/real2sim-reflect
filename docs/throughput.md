# 27B 推理速度实验

默认运行不启用任何优化。每次实验只改变一个开关，使用已批准的空闲卡和独立的本地端口。启动前确认模型、代码、引擎版本、GPU 归属、内存保护、终止条件和回收流程。不要向正在服务其他评测的端口发送压测请求。

| 开关 | 作用 | 适用范围 |
| --- | --- | --- |
| `REUSE_FRAMES=1` | 每局保留两份原图字节与编码结果，跳过重复的 PNG 编码 | 机器人面板 |
| `SEQUENTIAL_SCENE=1` | 同一局、同一动作前缀下保留 PEAR 场景，按剩余物理步数继续调用原控制器 | regular、Plus 与 pool |
| `DECODE_GRAPH=1` | SGLang 在解码时捕获批量 1 到 4 的 CUDA Graph，预填充不捕获 | 支持对应参数的服务版本 |

场景复用依赖 PEAR 和 robosuite 的内部接口。强制取图会更新传感器时钟，适配层在临时传感器副本上完成该次取图。更换环境版本须重做逐步等价测试。不同分支、偏离前缀、已关闭场景一律报错。Plus 使用累计原生步数调用原有相机噪声函数。动态干预已有独立的持续场景，不接受此开关。

## 固定请求回放

从通过隔离检查的训练轨迹选取 32 个不同请求。先用 `inference.request_bytes` 保存原始请求字节，再用 `io.write` 写清单。清单含 `name="train-only"`、`model` 和按序排列的 `requests`。每项含 `id`（0 到 31）、`path`（与清单同目录，绝对或相对于工作目录）、`sha256` 和 `frames`（2 或 4）。将清单摘要独立封存。回放会核验清单和每个请求，训练来源及数据隔离须在导出时核验。

```bash
export PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.replay_bench \
  --manifest "$MANIFEST" --sha "$MANIFEST_SHA" --verify-only
```

两端使用完全相同的模型与请求，仅候选端设置解码开关。基线和候选均需返回实际的输入与输出 token ID。两端服务都就绪后，在各自的 CPU 客户端上执行以下命令，输出到不同的新文件。

```bash
CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.replay_bench \
  --manifest "$MANIFEST" --sha "$MANIFEST_SHA" --port "$PORT" --output "$LEDGER"
```

```python
from real2sim_reflect.io import read
from real2sim_reflect.replay_bench import compare

result = compare(read("baseline.json"), read("candidate.json"))
print(result)
```

每轮同时提交 8 个请求。首轮预热，后三轮分别计时。只在三轮都变快、全部响应有效、输入与输出 token、停止原因、原文与动作完全一致时通过固定回放。保留差异与失败记录，禁止通过缩短生成、改图、降低精度或重试筛选提速。

## 闭环验收

固定回放检查请求级性能。采用新配置前，还需在相同的独立训练初态做成对闭环复验，逐步对齐相机画面、学生输入、原生动作、模拟状态、奖励、终止与最终成功标记。以单位 GPU 小时完成的合规轨迹数为主指标，保留失败局，另报启动耗时、有效率、成功率、每局步数和尾延迟。单独的编码、仿真或解码耗时不能代表端到端收益。

## 从正式评测复算吞吐

仅当两个分支在同一台机器上运行，且每个模型分片全程独占一张不同的卡时，才能把各进程的单调时钟合并。先完成整轮双轨汇总，从单独保存的验收记录取得 `scores.json` 的 SHA-256。用 Python 3.10 或更高版本运行。

```bash
CUDA_VISIBLE_DEVICES='' python -m real2sim_reflect.throughput \
  --root "$RESULT_DIR" --rosters "$ROSTERS" --report "$REPORT_DIR" \
  --scores-sha "$SCORES_SHA" --output "$REPORT_DIR/throughput.json" \
  --single-node-one-gpu-per-shard
```

程序复核题单、逐局结果、轨迹和请求记录。每个机器人面板单独取所有分片最早发出请求至最后收到响应的区间。该区间乘以分片数得到 GPU 时间，包含分片间等待和尾部空档。面板间可能重叠，不能把三个面板的 GPU 时间相加当作整轮账单。启动、首个请求前的重置和末次响应后的收尾时间需另记。

- `valid_per_gpu_hour` 统计每 GPU 小时协议合规的轨迹数。每个动作都要通过校验且没有溢出。符合协议的任务失败仍计入，格式错误或溢出消耗的时间也保留。
- `http_share_of_case_time` 是所有请求耗时之和占所有局耗时之和的比例，包含排队、传输、预填充和解码。仿真与图像处理在请求外运行。
- `no_request_fraction` 表示该面板没有在途请求的卡时比例。同一张卡可能在服务其他面板，不能据此推算整卡空闲率。按并发度划分的秒数保存在 `gpu_seconds_by_inflight`。
- 延迟分位数使用最近秩法。比较优化方案时要固定权重、请求与题单。不同权重产生的动作、轨迹长度与输出长度可能不同，相关差异只作描述。
