# Instruction Induction：每个 hyp 的 IO acceptance eval

train 使用原始 induce 数据，按 run seed 打乱。Std 默认从 3 条开始；
CE 从同一打乱顺序的前 8 条开始，后续每轮默认最多给 8 条反例。
此初始规则同时适用于 instruction generation 和 direct-IO CE。

每个实际提取到的非空 instruction hypothesis 都会在原始 `raw/execute/` eval 上评分，
包括 retry 和候选批次中的每个 hyp。评测方式是 **LLM 直接判断给定 IO 是否符合该 hyp**，
不再让 executor 另生成答案并做字符串匹配。默认每批 **8 条 eval IO**。

## Eval 数据量

保留原始数据及已有输入适配，不生成或扩充 eval。完整列表见
[eval_sizes.csv](eval_sizes.csv)。

| Task | Eval IO 数 | 默认每个 hyp 的 judge 批次数 |
|---|---:|---:|
| 除下列三个以外的 21 个 task | 每个 100 | 每个 13（最后一批 4 条） |
| cause_and_effect | 25 | 4（最后一批 1 条） |
| common_concept | 16 | 2 |
| informal_to_formal | 15 | 2（最后一批 7 条） |
| 总计 | 24 个 task / 2,156 条 | 每个 task 各一个 hyp 共 281 批 |

`--eval_size N` 可显式截断某个 task 的 eval，默认使用全部；
`--eval_batch_size N` 控制 `train_icl_gen.py` 的单次 judge 批量，默认 8。
这是 hyp 评测的 batch；direct-IO runner 的答案预测批量是另一个已有选项。

## Judge prompt 与结果

实现位于 [instruction_induction.py](../../tasks/benchmarks/instruction_induction.py)：
`EVAL_BASE`、`EVAL_ICL`、`EVAL_CHECKS` 和 `build_evaluation_prompt()`。
它参考 oracle 的接受关系定义，但不要求比较两个 instruction，也不请求 CE。

每次只提供：

- 当前 hyp instruction；
- 带有唯一 id 的 eval `(input, output)` pairs；
- 必要的输出计分等价约定（例如原有集合任务忽略输出顺序）。

不提供 GT instruction、人工标注、task notes 或 induce 示例，也不让 judge
从整个 batch 猜一个替代任务。输入中的指令式文字均视为被评数据。
每条 pair 独立判断：遵循 hyp 即 accepts=true，明确违背即 false，真正无法确定为 null。
允许多种答案时，只判断这一个输出是否被允许，不要求它是唯一答案。

ICL 为独立手写的合成例子，没有抽取 dataset IO。例如：

- “两个整数相乘”：`5 7 => 35` 接受，`5 7 => 12` 拒绝。
- “只删一个末尾 !”：`go!! => go!` 接受，`go!! => go` 拒绝。
- 礼貌请求的语义改写可以接受，不要求逐字一致。
- “返回任意整数”可以接受 17，即使还允许许多其他输出。
- 明确规定集合计分时，元素相同而顺序不同仍可接受。

judge 返回一个 JSON 对象：

```json
{"judgments":[{"id":0,"accepts":true,"reason":"The supplied output follows the instruction."}]}
```

必须覆盖该批每个 id 恰好一次，accepts 必须为 Boolean 或 null。
缺项、重复 id、非 Boolean 标签或格式错误会记录为 incomplete，而不是编造错误标签。
若有不确定判定或调用失败，本次 hyp 的分数为 null，并记录原因，不回退到之前高分。
每批的实际 prompt、响应、逐条判定、批量大小和 token usage 都写入
`EvaluationDetails.judge_logs`，调用计入对应 epoch 的 token 总量。

## 分数的含义

在完整且明确的判定下：

`accuracy = 被 hyp 接受的 eval IO 数 / 已加载的 eval IO 总数`

这些原始 eval IO 都是 GT-positive pairs，因此分数衡量的是正例 IO 符合率。
它不证明接受关系严格等价：例如一个过于宽泛的 hyp 也可能接受全部正例。
**严格等价和反例仍由独立 oracle 判断**，oracle 仍只读取 induce 和人工 GT 上下文，
不把 execute IO 用作 teacher 示例。

最终分数取最后一个实际生成的 hyp 的 eval 分数，不取历史最高分；后续没有输出
新 hyp 时保留上一个，最后一个 hyp 评测未完成则最终分数保持 null。
新日志名包含 `instruction_IO_acceptance_eval_v1`，与此前 executor 分数区分。

```bash
python train_icl_gen.py --task_type instruction_induction --benchmark_id sum --eval_batch_size 8
python -m unittest tasks.benchmarks.test_instruction_induction
```

LLM judge 的语义判断仍是启发式，离线测试验证调用、schema、计分及日志流转，不证明
真实模型的所有接受判定都正确。数据的原有 LICENSE 保持不变。
