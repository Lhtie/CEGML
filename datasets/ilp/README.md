# ILP：五档任务、GT 随机训练数据与固定 eval

保留全部 **19 个原始 task** 及其目标语义，新增 **20 个任务，L4、L5 各 10 个**，共 39 个。
按精简的已知正确 Horn 程序的 body 原子总数 D
分档。辅助谓词的定义也计入；不按图大小、递归运行轮数或已有 LLM 成绩加权。

| Tier | D | Task |
|---|---|---|
| L1，6 个 | ≤3 | has_father、predecessor、undirected_edge、less_than、connectedness、member |
| L2，8 个 | 4 | adj_to_red、two_children、son、grandparent、grandparent_nlm、graph_coloring、cyclic、relatedness |
| L3，5 个 | 5–7 | even_succ、even_odd、buzz、length、fizz |
| L4，10 个 | 8–10 | 3 个数值、2 个图路径、2 个亲属、3 个链表任务 |
| L5，10 个 | 11–13 | 4 个数值、2 个图路径、2 个亲属、2 个链表任务 |

relatedness 使用等价的三条规则、四个 body 原子写法；已与原 train/eval 标签核对。
“最短已知”不是已经证明的全局最短程序，也不保证模型准确率按档位单调变化。
语义重叠的原生配置（even_succ/even_odd、grandparent/grandparent_nlm）仍分别保留。

所有 task 的生成、GT、规则执行、SMT oracle 和分档均在
[tasks/benchmarks/ilp.py](../../tasks/benchmarks/ilp.py)。

## L4、L5 如何构造

新增任务的规则遵守原有 DSL：每条最多两个 body atoms、三个变量，正的一元/二元 Horn 程序。
全部规则都参与目标推导，不增加无用的辅助谓词或重复规则凑分。

| 类型 | L4 | L5 | GT 与背景 |
|---|---|---|---|
| 数值 | 5、6、8 步的周期可达性，D=9 | 7、9 步 D=11；11、13 步 D=13 | zero/succ 链；按规定步数重复遍历 |
| 图路径 | 两种有序的 5 条边关系模式，D=8 | 两种有序的 7 条边关系模式，D=12 | 三种标记边的稀疏有向图；按顺序匹配路径 |
| 亲属 | 两种 5 步父母关系模式，D=8 | 两种 7 步父母/监护人模式，D=12 | 按时间排序的亲属 DAG；每种关系每个孩子最多一个父辈 |
| 链表 | 三步后继与两种/三种颜色约束，D=8/10 | 三步后继、三种颜色及末节点值检索，D=12 | 随机链表、节点颜色和 value 关系 |

数值任务先使用最短长度的 addition chain 构造步长谓词，再加入 zero 基例和递归规则，
故 D=2×addition-chain 操作数+3；步长 8 不会用八条重复 successor 来人为抬分。
有序图/亲属路径模式不重复相邻关系对，避免显而易见的重复子链展开。
图、亲属和链表背景会种入一个合法路径，保证存在正例；标签不翻转，所有查询仍由独立 GT 标注。
GT 使用数值遍历、带标签路径搜索和链表访问，不执行参考 Horn 程序来生成标签。

新增任务 ID 以 `synthetic_l4_` / `synthetic_l5_` 开头，全部 ID 与精确分数见
[generated/settings.csv](generated/settings.csv)。例如：

- `synthetic_l4_multiples5`：D=9，沿 successor 每五步可达的节点为真。
- `synthetic_l4_family_ffmmf`：D=8，依次匹配 father、father、mother、mother、father。
- `synthetic_l5_list_value_rgb`：D=12，从起点走三步，依次匹配 red、green、blue，返回末节点的 value。

这些是新构造的 ILP 任务，不是 HRI 原作者发布的配置。
新任务没有作者 eval，固定使用 seed=1043 生成完整 eval，并保存在 [synthetic/](synthetic/)。
训练 seed、训练数量变化不会改变 eval。原始 19 个任务仍直接使用原始 eval，不重新生成。

## 数据与生成方法

新的默认数据已导出到 [generated/](generated/)，每个 task 一个 JSON。
[settings.csv](generated/settings.csv) 列出精确 D、tier、train/eval 数量及正例数；
[manifest.json](generated/manifest.json) 记录协议、seed、文件哈希和初始 IO 预览。
根目录原来的 19 个 JSON 原样保留。train 使用生成器；原始任务 eval 直接读取各文件的
`scaleup.eval`，包括原背景、标签和样例顺序，不重新生成或打乱。
新增任务读取 `synthetic/<id>.json` 中的固定 GT eval。
运行时根据 seed 重新生成 train；导出文件中的 eval 是对应固定 eval 的副本。

| 目标类型 | Task 数 | Train 背景对象数 | 默认 Train IO | Eval 背景对象数 | 默认 Eval IO |
|---|---:|---:|---:|---:|---:|
| 一元 `target(X)` | 16（原 9＋新 7） | 384 | 384 | 512 | 512 |
| 二元 `target(X,Y)` | 23（原 10＋新 13） | 20 | 384（容量 400） | 24 | 576 |

train 沿用原数据的规模生成新背景，eval 使用原数据的背景，不把同一张图切成两半。每条输入中的 `num_constants`
指定对应背景，所以 train/eval 输入不同，且分别使用独立背景。

- **数值任务**：保留 zero/succ 数值链及 Buzz 的两步/三步偏移背景，随机抽取和排列查询。
  链结构由任务规定，不能随意随机加边；同一 seed 的数值 IO 可复现。
- **图任务**：根据原任务的图构造方式生成边、颜色和不等关系；保留方向、邻接、
  环、同色冲突等各自语义。AdjToRed 使用空间近邻图，TwoChildren 使用有向随机图。
- **列表任务**：打乱链表节点；Member 随机分配节点值，Length 保留长度与 successor 的对应。
- **亲属任务**：保留原有稀疏家族适配；原作者新增的家族变体使用时间顺序生育/婚配
  的标准库实现，生成各自所需的 father/mother/son/daughter/brother/sister/parent。
- train 标签由独立 GT 算法计算：图搜索、关系组合、链表遍历、周期可达性等。
  原始任务 eval 标签直接沿用原始数据，新任务 eval 标签由独立 GT 固定生成。
  **不调用 LLM，也不靠执行待学习的 Horn 程序生成标签。**
- 新 GT 算法已逐条复现原 19 个任务的 train/eval 标签；新背景上的结果另与参考
  Horn 程序执行核对。新采样器是原任务结构的 Python 标准库适配，**不是作者
  NumPy/Torch 采样器随机轨迹或分布的逐位复现**。

随机背景要求同时存在真、假标签，不人为将某些真实标签翻转。查询先在两个标签
类别内随机打乱，再交替取出，少数类别耗尽后继续使用剩余查询，不复制稀少正例
来凑 50/50。默认初始八条包含两种标签，但并非所有任务都能恰好提供四正四负。

Train seed 默认 **43**。改变训练 seed 会改变相应随机背景和查询顺序，改变
训练预算只改变取样前缀；eval 的背景、IO、标签和顺序始终来自对应固定 dataset。
`--tot_train_size N` 控制运行时 train 数量；None/0/负值采用 384。
唯一 IO 不足会明确报错（固定 train 背景下一元最多 384、二元最多 400）。
`--eval_size N` 可显式限制加载的 eval，默认使用完整固定 eval；截断时保留原顺序。

std 与 CE 从**同一批八条 GT 生成 train IO** 开始，std 后续仍来自生成器；
CE 后续在相同 GT 的已声明背景中找真实反例。每次非空 hyp 都在当前 eval 上评分，
最后一个实际生成 hyp 的分数作为最终分数。

## 使用生成器

```python
from tasks.benchmarks.ilp import generate_dataset, generate_io
from tasks.benchmarks import BenchmarkTask

data = generate_dataset("member", seed=43, train_size=384)
train_background = data["train"]["background"]
train_io = data["train"]["examples"]
eval_background = data["eval"]["background"]
eval_io = data["eval"]["examples"]

# 在同一个给定背景中，额外抽取可复现的 GT 查询。
more_io = generate_io("member", 400, context=data["train"], seed=43)
assert more_io[:384] == train_io

task = BenchmarkTask("ilp", "member", seed=43)
assert task.train == [(r["input"], r["output"]) for r in train_io]
assert task.eval == [(r["input"], r["output"]) for r in eval_io]
```

ILP 的 IO 必须与背景一起使用；单独的 `target(2,7)` 没有跨图统一的标签。
查询格式保持原样：`{"input":{"num_constants":20,"atom":"target(2,7)"},"output":true}`。
参考程序和 eval 标签不传给 learner；prompt 只提供必要背景、训练 IO 和规则语法。

```bash
python -m tasks.benchmarks.ilp                 # 导出全部 39 个生成 train，并附固定 eval
python -m tasks.benchmarks.ilp --seed 44 --output-dir /tmp/ilp_seed44
python -m benchmarks.difficulty               # 更新分档 catalog
python -m benchmarks.run_suite --runner icl_gen --suite all --task ilp --dry-run
python -m unittest tasks.benchmarks.test_ilp tasks.benchmarks.test_ilp_extensions
python train_icl_gen.py --task_type ilp --benchmark_id synthetic_l5_list_value_rgb --use_ce
```

原始任务日志名包含 `ilp_GT_train_original_eval_v1` 和 train seed；
新增任务日志名使用 `ilp_synthetic_GT_train_fixed_eval_v1`，记录固定 eval 来源和新规则配置。
每次 rerun 的 seed 和上下文哈希分别保存在 `RunTaskSettings` 中。
旧日志回填根据对应 run 记录的协议/seed 重建实际背景；旧静态数据日志继续使用原数据，上一版生成 eval 的日志也按旧协议重建，
不会用新的随机图悄悄重算旧结果。上下文哈希不符时拒绝回填。

## 规则语言与 oracle 范围

输出仍是正的、无函数符号的一元/二元 Horn 程序，可递归和构造辅助谓词。每条规则
最多两个 body atoms、三个变量；最多 32 条规则、12 个辅助谓词，不允许数字常量、
算术捷径和否定。定义基于有限最小不动点，不按参考程序执行了几轮判等。

cvc5 oracle 对全部 39 个任务检查**全部 train 和 eval 背景上的目标原子**，包括未被抽到 train
中的那 16 个二元查询、以及显式截断 eval 后未加载的查询。SAT witness 用真实程序
执行和独立 GT 标签回放验证；资源不足/unknown 返回 null，没有随机猜测的 fallback。
它证明的只是给定有限上下文中的等价，不是所有未来图和无限域上的程序等价。
CE 可能包含 eval 背景中的标签，这是现有 oracle-assisted 协议。

纯生成器不需要 NumPy、Torch 或 cvc5。真实 SMT oracle 仍需要 requirements 中的
cvc5；离线测试中的布尔 solver 替身仅测试查询范围/反例回放，不替代真实 solver 验证。

## 原始来源

参考 Glanois et al., *Neuro-Symbolic Hierarchical Rule Induction*（ICML 2022）。
作者仓库固定到 `1a3a0465a5a5305ad8fec958901710dc6ead76e4`，位于 `source/`。
原始文件及 CC0/Graph.py Apache-2.0 许可原样保留。本项目是 LLM+CE 适配，
不声称复现 HRI 的模糊优化器、R-star 参数化、Gumbel 噪声或论文训练实验。

显式重建旧静态归档使用 `python -m tasks.benchmarks.ilp --rebuild-archive`，仍需
原作者生成器的 NumPy/Torch 依赖；默认命令只写 generated/，不覆盖原始归档。
