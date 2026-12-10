# SCAN：partial-rule tasks 与 train/eval 生成器

当前启用 [representative_50.json](representative_50.json) 中的 **50 个 task**。
任务按**规则数从少到多**分为五档，每档十个 replicate。
规则集合定义**该 task 的合法命令语言**，train/eval 使用固定的 v1 协议生成并划分。

对规则集合 R，任务的 GT 为原 SCAN 解释器在以下输入域上的限制：

`D_R = {x in original SCAN grammar: composition_rules(x) is a subset of R}`

**train、eval、CE oracle 都只处理 D_R 内的命令。** 域外行为不参与评分或等价判断。
完整 SCAN 解释器是有效答案，也允许程序仅支持该 task 的 partial 语言。

| Tier | 平均规则占比 | 每个 task 的规则数 | task 数 |
|---|---:|---:|---:|
| L1 | 40% | 4 | 10 |
| L2 | 55% | 5 个用 5 类、5 个用 6 类 | 10 |
| L3 | 70% | 7 | 10 |
| L4 | 85% | 5 个用 8 类、5 个用 9 类 | 10 |
| L5 | 100% | 10 | 10 |

现在 L1 的任务范围最小、L5 最大，tier 越大规则数越多；指标仍是结构复杂度代理，
不保证 LLM 准确率单调。同一个 replicate 的规则集合逐档严格增加。
十个重复轮换规则身份，不依赖模型结果。

完整规则集合是普通动作的 `left/right`、`opposite_left/opposite_right`、
`around_left/around_right`、`twice/thrice`、`and/after`，共十类。
原子词义 `walk`、`look`、`run`、`jump`、`turn left`、`turn right` 始终可用。
`turn left/right` 本身不算普通动作的方向修饰；`turn opposite/around left/right`
则计入对应规则。合法性检查解析全部子句，不以字符串关键字过滤代替规则判断。

生成逻辑全部在 [tasks/benchmarks/scan.py](../../tasks/benchmarks/scan.py)：

1. 依据原始有限语法枚举 20,910 个命令，使用 GT 解释器生成输出，并过滤为 D_R。
   生成的 GT 已逐条核对官方 `tasks.txt`，不从原始 train IO 拼装提示。
2. 参考官方 simple split 的 **80% train / 20% eval** 比例，对每个 task 的 D_R
   做固定随机分区：train 容量 `floor(0.8*|D_R|)`，其余全部作为 eval。
   分区由 v1 协议、seed=43、replicate 和规则集合确定，不受运行 seed 或训练预算影响。
3. **同一个 `generate_io` 函数生成两边 IO**，`split='train'` 或 `'eval'`。
   运行 seed 只改变分区内部样例顺序，不能把 eval 输入放回 train。
4. 每个分区优先选取八条覆盖示例，共同展示该 task 的全部规则和六种原子词义。
   std 和 CE 使用同一批 train 初始 **8 条**；不足八条的显式预算记录实际覆盖率。
5. std 默认使用 **384 条唯一 train IO**，`--tot_train_size N` 控制条数。
   None/0/负值采用 384；超过有限容量明确报错，不复制 IO 凑数。
   相同 seed、task 和 split 可复现，改变请求数量保留原有前缀。
6. eval 默认使用该 task 的**全部生成 eval 分区**；`--eval_size N` 只截取其中的前 N 条。
   eval 的排序 seed 固定为 43，同一 task 改变训练 seed、预算或 rerun 都不改变 eval。
7. oracle 穷举 D_R，既不生成域外 CE，也不会因为程序不支持域外规则而拒绝。
   它仍可能返回 eval 输入及标签，沿用现有 oracle-assisted 协议；生成 train/eval
   分区互斥并不意味着 oracle CE 排除 eval。
8. 每次 hyp 都在当前加载的生成 eval 上评分，最后一个实际输出 hyp 的分数作为最终分数。
   原有每输入超时、阶段预算及 incomplete/null 语义保留。

默认每个 task 有 384 条训练 IO；全部 eval 条数如下，精确数量见 CSV：

| Tier | 生成 train 分区容量 | 默认生成 eval 条数 |
|---|---:|---:|
| L1 | 422–844 | 106–212 |
| L2 | 1,185–2,644 | 297–662 |
| L3 | 2,737–4,560 | 685–1,140 |
| L4 | 5,428–13,032 | 1,358–3,258 |
| L5 | 16,728 | 4,182 |

```python
from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks.scan import generate_io, composition_rules

train = generate_io(384, level=1, replicate=1, seed=43, split="train")
eval_io = generate_io(None, level=1, replicate=1, seed=43, split="eval")
task = BenchmarkTask("scan", "rules_k4_rep01", seed=43)
assert task.train == [(r["input"], r["output"]) for r in train]
assert task.eval == [(r["input"], r["output"]) for r in eval_io]
assert not {r["input"] for r in train} & {r["input"] for r in eval_io}
assert all(composition_rules(r["input"]) <= set(task.rule_configuration["allowed_rules"])
           for r in train + eval_io)
```

JSON 记录每个 task 的规则、域大小、分区容量、train 前八条和 eval 前八条预览。
CSV 提供 50 个 task 的完整列表及精确容量。
另在 [generated/manifest.json](generated/manifest.json) 导出 50 个 task 的实际数据文件：
每个文件包含默认 seed=43 的 **384 条 train** 和**完整 eval**，以及完整 train/eval 分区的哈希。
完整 train 分区仍可用 `generate_io(None, ..., split="train")` 获取。
运行时继续由同一个生成器按预算产生数据，与导出快照一致；eval 总计 78,196 条，按 task 累加、不去重。

```bash
python -m tasks.benchmarks.scan                 # 重建清单、v1 分区及 50 个 train/eval 数据文件
python -m benchmarks.difficulty                # 刷新 difficulty catalog
python -m benchmarks.run_suite --runner icl_gen --suite all --task scan --dry-run
python -m benchmarks.run_suite --runner icl_gen --suite all --task scan
python -m unittest tasks.benchmarks.test_scan_tiers
```

原始 **104 对官方 split** 保留在 `raw/`，固定版本及哈希在
[source_manifest.json](source_manifest.json)。显式指定 `simple`、`length` 等旧 ID
仍加载其原始 train/eval，使用完整 20,910 命令 oracle；不进入新的默认 suite。
恢复原数据使用 `python -m tasks.benchmarks.scan --restore` 或 `--archive /path/to/SCAN.zip`。

补充参考配置 `rule_coverage_representative_50_v1.json/.csv`、`jump_representative_50_v1.json/.csv`
和 `partial_rule_representative_50_v1.json/.csv` 不进入当前 suite。
选择/训练/分区协议分别为 `scan_partial_rule_tasks_50_v1`、`scan_partial_rules_io_v1`、
`scan_partial_rules_80_20_v1`。日志名包含训练协议 v1 和运行 seed。
旧日志不改写；backfill 根据已记录的旧 setting 保留其完整 oracle 范围。
