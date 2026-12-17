# Efficient-R1

**How much does GRPO add after SFT, and which prompts are worth sampling under a fixed token budget?**

基于 Qwen2.5-1.5B-Instruct，在 Countdown 和 GSM8K 上实现 LoRA 监督微调、可验证奖励和分布式 GRPO。训练循环和损失函数用 PyTorch 编写。仓库也包含 REINFORCE、GAE 和 PPO 实现，主实验使用 GRPO。

[CPU 快速上手](#cpu-快速上手) · [GRPO 损失](src/efficient_r1/algorithms/grpo.py) · [采样策略](src/efficient_r1/sampling/) · [实验协议](configs/main_protocol.yaml) · [测试](tests/)

## 在 SFT 之后，GRPO 带来多少提升？

以各任务的 LoRA SFT 模型（M1）为起点，使用均匀采样的 GRPO（S0）继续训练。下表按同一四卡评估流程计算贪心准确率。每个任务使用 500 道验证题，M1 为共享起点，S0 取两个训练种子的均值。

| 验证集 | SFT 起点 M1 | SFT + GRPO S0 | 变化 |
| --- | ---: | ---: | ---: |
| Countdown | 28.0% | **32.7%** | +4.7 个百分点 |
| GSM8K | 72.0% | **75.3%** | +3.3 个百分点 |

## 固定生成预算，优先采哪些题？

每题生成 4 个答案。在二元奖励下，整组全对或全错时，组内相对优势为零。预算感知难度采样（BDS，S3）用训练历史估计每题的成功率和生成开销，优先抽取预计每个 token 更容易产生对错混合组的题目。所有生成的 token 都计入预算，包括过滤掉的回答。

Countdown 比较均匀采样、生成后过滤、难度采样和 BDS，每次上限 15 万 token。GSM8K 比较均匀采样和 BDS，每次上限 30 万 token。训练种子为 123 和 2026，12 次主训练共生成 2,329,999 个 token。

| 冻结测试集 | 题数 | 均匀采样 S0 | BDS S3 | S3 − S0 |
| --- | ---: | ---: | ---: | ---: |
| Countdown | 1,000 | 35.85% | 34.15% | −1.70 个百分点 |
| Countdown 分布外 | 300 | 56.50% | 52.83% | −3.67 个百分点 |
| GSM8K | 1,319 | 63.65% | 64.18% | +0.53 个百分点 |

表中为两种子的平均贪心准确率。GSM8K 上两个种子的变化方向相反。BDS 每百万生成 token 的混合组数在 Countdown 和 GSM8K 上分别下降 9.14% 和 5.66%。本轮实验未观察到 BDS 的稳定收益，保留均匀采样为默认基准。

![按题配对的准确率差与区间](docs/paired.png)

[逐种子配对结果](docs/paired.csv) · [按题配对 bootstrap 实现](src/efficient_r1/evaluation/bootstrap.py)

## 单机多卡性能

在 NVIDIA A30 24 GB 上固定全局工作量，每轮从相同的 Countdown M1 权重开始，计时覆盖生成、打分、验证和两次策略更新。1、2、4 卡端到端吞吐分别为 **19.01、36.14、72.07 token/s**。该基准下四卡加速 3.79 倍，并行效率 94.77%。完整训练还会受到生成长度、存档和验证频率的影响。

[性能图](docs/scaling.png) · [吞吐与显存数据](docs/scaling.csv) · [测量脚本](scripts/profile_ddp.py)

## CPU 快速上手

在仓库根目录和独立的 Python 3.11 环境中运行。示例只需 PyTorch、NumPy 和 PyYAML，无需模型、数据集或 GPU。已有依赖时可直接设置 `PYTHONPATH` 并跳过安装。

```bash
python -m pip install -e . pytest
export PYTHONPATH="$PWD/src"
python -B -m efficient_r1.cli train --config configs/toy.yaml --seeds 42
```

示例对比 REINFORCE 和 PPO 如何学习选择胜率更高的动作。左、右动作的胜率分别为 0.2 和 0.8。终端会输出 `final_p_right` 和本地运行目录。

```bash
python -B -m pytest -q tests/unit/test_grpo.py tests/unit/test_gae.py \
  tests/unit/test_ppo.py tests/unit/test_bds.py tests/unit/test_verifier.py \
  tests/unit/test_bootstrap.py tests/unit/test_budget.py
```

## 从代码读懂训练流程

| 环节 | 入口 | 关注点 |
| --- | --- | --- |
| 监督微调 | [SFT 数据](src/efficient_r1/data/sft.py) · [训练循环](src/efficient_r1/trainers/sft_loop.py) | 回答掩码、有效 token 归一化 |
| 生成与打分 | [rollout](src/efficient_r1/rollout/) · [验证器](src/efficient_r1/rewards/verifier.py) | token 对齐、EOS、数值与表达式校验 |
| 策略更新 | [GRPO](src/efficient_r1/trainers/grpo.py) · [PPO](src/efficient_r1/trainers/ppo.py) · [GAE](src/efficient_r1/algorithms/gae.py) | 组内优势、概率比裁剪、参考策略 |
| 训练题选择 | [BDS](src/efficient_r1/sampling/bds.py) · [预算](src/efficient_r1/sampling/budget.py) | 混合组概率、生成成本、预算边界 |
| 多卡与恢复 | [分布式归约](src/efficient_r1/distributed/reduce.py) · [检查点](src/efficient_r1/utils/checkpoint.py) | 全局损失分母、各进程随机状态与数据游标 |

## 大模型实验环境

实测环境为 Linux、Python 3.11、PyTorch 2.7.1+cu118、Transformers 4.57.6 和 PEFT 0.18.1。已准备好与锁文件匹配的本地 wheel 包时，可在独立环境中离线安装。

```bash
python -m pip install --no-index --find-links ./wheelhouse --require-hashes -r requirements.lock.txt
export PYTHONPATH="$PWD/src"
python -B scripts/prepare_assets.py --verify --config configs/assets.yaml
```

公开仓库仅提供代码、配置、测试和汇总图表。运行大模型实验需自行准备 [模型及数据](configs/assets.yaml)、本地 wheel 包和各任务的 SFT adapter。[RL 起点](configs/rl_start.yaml) 与 [主实验协议](configs/main_protocol.yaml) 固定了原实验的产物标识和校验值。独立重跑时应使用新生成的产物建立对应配置并重新核验。原始权重、检查点和逐题日志未随仓库发布。
