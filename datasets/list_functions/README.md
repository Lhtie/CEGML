# List Functions：50 个任务与 GT 随机训练 IO

原始数据为 **250 个函数**，完整保留在 `raw/list_functions.jsonl`（未修改）。
当前启用 **50 个任务，五档各 10 个**，保存在 [extended_50.json](extended_50.json)，
按 tier 集中排列；[CSV 清单](extended_50.csv) 可查看 AST 分数、来源、组合顺序和数据量。
其中 L1–L3 是先前筛选的 30 个原始任务，L4、L5 各新增 10 个组合任务。
JSON 保存每个任务的 GT 函数与固定 **1,000 条 eval**：保留此前的 10 条作为前缀，
再由 GT 固定生成 990 条。原始 raw 数据和早期任务清单保持原样。

## 代表任务如何选择

先复现原有 50 个代表：原始 250 个任务按 weighted-AST score 排序分为五档，
每五个连续 source rank 选一个，兼顾操作标签的多样性。
L1–L3 沿用合并后的三档范围，从这 50 个候选中筛选，保持现有 30 个任务不变：

| 当前 tier | 原五档范围 | 原始 source rank | 候选数 → 保留数 |
|---|---|---|---:|
| L1 | 原 L1 + L2 | 1–100 | 20 → 10 |
| L2 | 原 L3 | 101–150 | 10 → 10 |
| L3 | 原 L4 + L5 | 151–250 | 20 → 10 |

L1、L3 各将相邻两个候选作为一个小区间，从中选一个：优先增加档内尚未覆盖的操作标签，
同分时用固定 seed 打破平局。保留各档端点和文档入口 `c102`、`c106`、`c170`；L2 全部保留。
这样既覆盖各档的复杂度范围，也保留规则多样性。`selection_rank_slice` 记录本次筛选区间。
weighted-AST 计算公式及复杂度顺序保留，筛选不使用模型成绩。
JSON 的 `source_level` 记录原五档编号，`level` 是当前三档编号；
合并后三档的旧 50 个任务清单保留在 `representative_50.json/.csv`，
更早的五档清单保存在 `representative_50_5tiers_v1.json/.csv`。
选中任务的 ID、GT 不变，原始 10 条 eval 完整保留在扩展 eval 的前十条。
这 30 个任务的快照保留在 `representative_30.json/.csv`，协议为 `list_representative_30_3tiers_v1`。
AST 是语法复杂度代理，不是已校准的 LLM 难度；同分函数仍可能跨档。

## 新增 L4、L5

仍采用同一个 weighted-AST 分数：

```text
score = nodes + 8*loops + 4*conditions + 3*calls + 2*subscripts + 5*comprehensions
```

原规则只定义了 L1–L3；新增两档按现有 L3 的分数范围 36–173 的跨度 **138** 向上延伸：

| tier | 规定 AST 分数区间 | 实际分数范围 | 新任务 ID | 数量 |
|---|---|---|---|---:|
| L4 | 174–311 | 177–290 | `synthetic_l4_01`–`synthetic_l4_10` | 10 |
| L5 | 312–449 | 332–382 | `synthetic_l5_01`–`synthetic_l5_10` | 10 |

L4 由两个原始规则依次组合，L5 由三个原始规则依次组合。构造时将每步代码直接内联到一个 `fn(x)`，
重命名局部变量以避免冲突；没有未调用的 helper 或用于凑分的无效语句。
`composition` 按执行顺序记录原始规则 ID，且在探测输入上核对每步都能改变完整规则的输出。
组合使用以下六种原始操作，具体语义以保留的 GT 源码为准：

| 原始规则 | 操作 |
|---|---|
| `c144` | 将最大值和最小值的所有出现替换为两者之差的绝对值 |
| `c152` | 小于 10 的数替换为 0；其他数替换为十进制表示前两位的乘积 |
| `c166` | 去重后按数位和稳定升序排序 |
| `c180` | 先升序排序，再将后续元素交替追加到末尾、插入开头 |
| `c200` | 每个元素取十位数，再升序排序 |
| `c227` | 从两端向中间交替访问，只保留首次出现的值 |

例如 `synthetic_l4_01` 为 `c144 → c200`，AST 分数 177；
`synthetic_l5_01` 为 `c144 → c166 → c227`，AST 分数 332。
这保证新增任务满足规定的语法复杂度区间；不代表最短等价程序复杂度或已测定的模型准确率。

新任务沿用相同的 IO 类型和训练机制：默认运行时生成 **384 条 train**，std 和 CE 初始均为 **8 条**。
因为新任务没有作者发布的 eval，此前用独立固定 seed、新 GT 和 **512 条候选 IO**，
挑出能区分完整规则与省略任一步规则的样例并补足 **10 条**。
这十条覆盖样例现在保留为 1,000 条 eval 的前缀，新增 990 条来自独立固定 seed。
这使每一步组合语义至少有一个固定 eval witness；eval 属于 GT 感知的覆盖设计，并非纯 IID 抽样。
改变训练 seed 或 train_size 不改变 eval。train 输入始终排除全部 1,000 条 eval 输入，
即使 `--eval_size` 截断评测也一样。
这 20 个任务各自的 train/eval 快照位于 [generated/manifest.json](generated/manifest.json)，
例如 [synthetic_l4_01.json](generated/synthetic_l4_01.json)。其中 train 快照为 seed=43、384 条；
运行时仍按实际 seed 和预算生成，不读取 train 快照。
完整选择协议为 `list_extended_50_5tiers_v1`，扩展 eval 协议为 `list_fixed_GT_eval_1000_v1`，
初始十条的生成协议保留为 `eval_original_protocol`。训练生成协议仍为 `list_random_GT_v1`。

## 随机生成的方法

每个 run 根据 setting ID 和 seed 创建独立 RNG。随机混合九种输入模式：
普通均匀整数、少数字母表式重复值、含零分段、升序、降序、常量、交替值、
数值边界、GT 整数常量标记。模式按随机顺序轮换，随后由 GT 计算 `output=f(input)`。
例如 `remove(7)` 的定义域需要出现 7，常量标记模式能避免只靠均匀采样等待罕见有效输入。
这些是 GT 感知的混合采样，不是纯 IID 均匀采样；模式名/GT 源码不会传给 learner。

默认设置：

- input 是长度 **3–10** 的整数列表，数值范围 **0–999**。
- 所有 input 唯一，并排除该任务固定 eval 中的全部输入。
- GT 无定义、运行超时、输出不是整数列表或输出超过 **512 个元素**时，拒绝该输入重采样。
  不截断 GT 输出；该限制使训练分布条件化于 GT 有效且输出长度不超限。
- 默认生成 **384 条**；`--tot_train_size N` 指定条数。None/0/负值采用 384。
- std 和 CE 使用相同 seed 的前 **8 条**作为初始样例；预算不足八条时使用全部。
- std 后续数据仍来自这个生成器。CE 后续由 oracle 给出 GT 反例。
- concrete oracle 不再把原 eval 加入搜索池，SMT 查询也排除原 eval 输入。
  搜索域为长度 3–10、整数 0–999，具体搜索沿用 GT 有效性/输出长度过滤；
  仍是 bounded/noisy oracle，不是全域等价证明。

所有生成都可复现，不改变全局 RNG，也不需要 LLM。函数接收副本，避免 GT 原地操作修改 input。

## 数据长什么样

以代表任务 `c106`（升序排序）为例，seed=43 的一条实际样例：

```text
Input:  [101, 2, 99, 101, 9, 11, 100]
Output: [2, 9, 11, 99, 100, 101, 101]
```

Python 接口返回 `(input, output)` 对：

```python
from tasks.benchmarks import BenchmarkTask

task = BenchmarkTask('list_functions', 'c106', seed=43, train_size=1000)
pairs = task.generate_examples(1000)
assert pairs == task.train
assert pairs[:8] == task.initial_examples(8)
```

低层 `generate_io(reference, count, ...)` 返回包含 `input`、`output`、`sampling_mode` 的字典。
日志协议为 `list_random_GT_v1`，记录 seed、输入/输出限制、GT 标记、训练 SHA-256 和选择协议。
新日志带独立后缀，原 250 任务的历史日志不重写。

## Eval 与最终分数

每个输出 hyp（包括 retry 和候选批次）默认在当前任务固定的 **1,000 条 eval** 上评分。
每档 10,000 条，50 个 task 总计 **50,000 条**。
L1–L3 保留原始十条，L4–L5 保留此前的十条 GT 覆盖样例；每个 task 再新增 990 条。
新增输入使用独立固定 seed=43、task ID 和现有九种模式生成，仍采用长度 3–10、整数 0–999、
GT 有效且输出至多 512 个元素的限制；所有 eval 输入去重。旧十条按原样保留，不受新增采样范围限制。
运行时不重新生成 eval，显式 --eval_size 仍可截断加载；`--eval_size 10` 只评原有前十条。
每次记录 `scoreEvalSet`，每个 run 的 `summary["run-N"]["final_accuracy"]` 取最后一个有输出 hyp
的分数，不取最高分或 oracle 的 Equivalent 标志。末轮没有 hyp 则保留前一个；评测不完整记 null。

```bash
python -m tasks.benchmarks.list_functions  # 重建 50 个任务及新增 20 个任务的 train/eval 快照
python -m benchmarks.difficulty
python -m benchmarks.run_suite --runner icl_gen --suite all --task list_functions --dry-run
python train_icl_gen.py --task_type list_functions --benchmark_id c106 --tot_train_size 384 --seed 43
python train_icl_gen.py --task_type list_functions --benchmark_id c106 --tot_train_size 384 --seed 43 --use_ce
python train_icl_gen.py --task_type list_functions --benchmark_id synthetic_l5_01 --seed 43 --use_ce
python -m unittest tasks.benchmarks.test_list_functions
```

导出任一任务的训练数据和固定 eval：

```python
from tasks.benchmarks.list_functions import generate_dataset

data = generate_dataset('synthetic_l4_01', seed=43, train_size=384)
assert len(data['train']) == 384
assert len(data['eval']) == 1000
```
