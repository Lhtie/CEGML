# Cryptography：按 GT 在线生成、按覆盖率控制训练

当前使用 **50 个代表性 setting，每个 tier 10 个**，按 tier 集中存放在
[`representative_50.json`](representative_50.json) 和 [CSV](representative_50.csv)。
原始 300 个 ID 保留在 `coverage_v1.json` 作来源记录；运行时不使用其中的 train 预览，
也不使用 raw 中的训练/OOD/noise IO。每个 task 使用固定的 **1,000 条 eval**：
原始 10 条保留为前缀，新增 990 条由 GT 生成并保存在代表清单。GT 参数来自代表清单。

每档包含 Caesar shift=1..5 各一个，Atbash/Keyboard 的额外副本按 3/2、2/3 轮换：
合计 Caesar 25、Atbash 13、Keyboard 12。固定 seed=43，并保留三个 `:0` ID。
筛选不使用模型结果，只覆盖全部七种 GT 并尽量贴近原覆盖率目标。

覆盖率为 input 中不同字母数（忽略大小写）除以 26：

| 难度 | 目标字母均值 | 50 个代表中的实际均值 | 目标覆盖率 | 每档任务数 |
|---|---:|---:|---:|---:|
| L1 | 26 | 26 | 100% | 10 |
| L2 | 19.75 | 19.8 | 75.9615% | 10 |
| L3 | 13.5 | 13.5 | 51.9231% | 10 |
| L4 | 7.25 | 7.2 | 27.8846% | 10 |
| L5 | 1 | 1 | 3.8462% | 10 |

每个 setting 固定整数覆盖量 K；十个任务的总覆盖字母数必须是整数，L2/L4
因此采用最接近目标的均值，偏差各 0.05 种字母。源 ID、GT、tier 和 K 均未重写。
`all` 使用这 50 个任务；`smoke` 只使用默认的一个 Crypto setting。
其他 250 个来源 ID 不进入当前 suite，直接加载也会报告不属于 active selection。

## 每次运行的训练生成

- 使用 setting ID 和运行 seed 选择 K 种字母，并由 GT 自动标注所有输出。
- 先生成八条不同的、长度为 10 的初始输入，合计恰好覆盖 K 种字母，并覆盖其大小写。
- std 后续样例也只使用这 K 种字母；增加样例数不会扩大字母覆盖率。
- std 和 CE 的前八条相同；直接 IO baseline 的 CE 模式也从相同初始样例开始。
- CE 后续 oracle 可以提供字母子集外的反例；覆盖率约束针对 std 数据和 CE 初始样例。
- 默认生成 384 条；`--tot_train_size N` 指定生成数量，None/0/负值采用默认 384。
  预算不足八条时使用全部生成数据作为共同初始样例；若长度不足以覆盖 K 种字母则报错。
- 输入唯一、长度 1–10，初始样例固定长度 10。所有随机 train 输入排除完整 1,000 条 eval，
  显式截断 eval 也不会放回其余 eval 输入。L5 仅有两种大小写字符，原唯一输入空间
  共 2,046 条，实际 train 容量还需减去其中的固定 eval 输入；超过容量报错，不复制样例。
- 非零 `--crypto-ood-ratio` 不再支持，避免退回旧训练数据。legacy 假设格式也使用新训练生成器。

例如：

```bash
python train_icl_gen.py --task_type cryptography --benchmark_id caesar:0 --tot_train_size 384 --seed 43
python train_icl_gen.py --task_type cryptography --benchmark_id caesar:0 --tot_train_size 384 --seed 43 --use_ce
```

训练协议为 `crypto_random_coverage_v1`，包含固定 eval 输入排除。
日志记录 seed、样例数量、实际覆盖率和 train/eval SHA-256；
文件后缀记录训练协议、eval 协议、tier、seed 与假设格式。

## 固定 1,000 条 eval

50 个 task 各有 1,000 条 eval，每档 10,000 条，总计 **50,000 条**。
每个 task 保留原始 10 条 IO，新增 990 条使用固定 seed=43 和 task ID 生成。
新增输入覆盖长度 1–10，按长度分配样本，并覆盖完整 52 个大小写单字母输入；
剩余字符串在对应长度内均匀采样、去重并固定打乱，输出全部由原 cipher GT 标注。
eval 使用完整 ASCII 字母表，不按训练 tier 缩小字母覆盖率。
训练 seed、预算和 rerun 不改变 eval；只在显式重建数据时重新计算。

评测协议为 `crypto_fixed_GT_eval_1000_v1`。每个 hyp 默认评测全部 1,000 条，
最后一个有输出 hyp 的分数作为最终分数。`--eval_size N` 可取固定 eval 的前 N 条；
`--eval_size 10` 可评测保留的原始 10 条。原始 raw 文件没有修改。
oracle 仍搜索原来的有界字符域；后续 CE 仍可能包含 eval 输入，train 隔离指随机生成的数据池。

## Python 生成接口

```python
from tasks.benchmarks import BenchmarkTask

task = BenchmarkTask("cryptography", "caesar:0", seed=43, train_size=1000)
assert len(task.train) == 1000
pairs = task.generate_examples(1000)       # 相同 seed、GT 和 tier 可复现
initial = task.initial_examples(8)        # 与 pairs[:8] 相同
```

`generate_examples` 自动使用当前 setting 的覆盖率。可指定 seed、长度范围和候选字母表；
初始样例使用给定最大长度。纯函数 `generate_training_io` 可以直接指定 GT 和覆盖字母数。
低层 `generate_io` 是不施加覆盖量的通用采样器，支持通过 `exclude` 排除已有输入。
这些函数不依赖 LLM 或 cvc5。

`coverage_v1.json` 和 `coverage_settings.csv` 保留原始 300 个 ID，便于追溯；
运行时读取 representative_50.json 中的 50 个 GT 配置。重建来源快照、代表清单和难度目录：

```bash
python -m tasks.benchmarks.cryptography
python -m benchmarks.difficulty
```

这些分档控制信息覆盖，不保证实测难度：Caesar 可能从一个字母对推断偏移，模型也可能
识别已知的固定 Atbash/Keyboard 规则。旧实验及其覆盖分档快照保留历史含义。
