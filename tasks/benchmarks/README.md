# Benchmark task modules

Each benchmark owns its data, prompt, oracle and evaluation behavior:

| Module | Responsibilities |
|---|---|
| `cryptography.py` | Coverage-data generation and CSV export; train/eval loading; Python compiler; cvc5 symbolic execution; legacy substitution oracle; equivalence and CE; coverage tiers |
| `list_functions.py` | 30-of-250 original representatives plus 20 new compositions, ten per AST tier; train/fixed-eval dataset export; GT random training IO; list-output execution; symbolic and concrete CE search; bounded-equivalence policy; AST difficulty |
| `instruction_induction.py` | Induce/execute IO loading; learner and judge prompts; GT contracts; exact accepted-IO relation semantics; acceptance-labeled CE validation and formatting; task tiers |
| `ilp.py` | GT-random train and fixed eval for 19 native + 20 new tasks; five body-atom tiers; archived author generators; Horn parsing/inference; grounding budgets; cvc5 finite-model oracle; CE replay; ILP adapter and metrics |
| `scan.py` | GT grammar/IO generation; 50 partial-rule tasks in ascending rule-count tiers; v1 disjoint train/eval partitions and dataset export; task-domain oracle; archived split loading/restoration; interpreter execution and exhaustive finite-domain oracle |

`_base.py` defines the shared `BenchmarkTask` contract, result serialization,
training/evaluation loops and bookkeeping. `_python.py` and `_smt.py` are shared
execution/query utilities. ILP implementation and its runner adapter both live
in `ilp.py`.

The stable entry point remains:

```python
from tasks.benchmarks import BenchmarkTask

task = BenchmarkTask("instruction_induction", "sum")
examples = [task.format_pair(x, y) for x, y in task.initial_examples(8)]
verdict = task.verify("Add the two integers.", limit=8, llm_call=judge)
```

Override points are `_load`, `predict`, `reference_output`, `_counterexamples`,
`format_pair`, `equal_prediction`, and task-specific hooks when needed.
`utils.py` provides direct-IO ICL helpers, `run_icl`, and `BenchmarkEpisodeAdapter`
for the shared regex episode controller. Suite and maintenance commands remain
in `benchmarks/`; `prompting/benchmarks.py` only assembles
task-owned prompt constants. Import implementations directly from `tasks.benchmarks.<task>`. SCAN data restoration
uses `python -m tasks.benchmarks.scan --restore`.
Data files stay in `datasets/`.

```bash
python -m unittest tasks.benchmarks.test_scan_tiers
python -m tasks.benchmarks.cryptography       # regenerate coverage JSON and CSV
python -m tasks.benchmarks.scan              # regenerate SCAN representatives
python -m tasks.benchmarks.scan --help       # optional official data restoration
python -m tasks.benchmarks.ilp               # export fresh GT-generated ILP datasets
python -m unittest tasks.benchmarks.test_ilp
python -m benchmarks.difficulty             # rebuild the shared metadata catalog
python -m benchmarks.run_suite --runner icl_gen --suite all --dry-run
```

Crypto and ILP import cvc5 only when requesting solver execution.
Offline adapter tests mock that backend; they do not certify the solver itself.

## Per-hypothesis eval and final accuracy

Every extracted nonempty hypothesis is evaluated on the full loaded eval pool
before validation/oracle checks. Explicit --eval_size still controls loading.
Candidate batches record a separate score for every member, including those the
training repair loop does not select. Each checked candidate logs scoreEvalSet
and EvaluationDetails; validation/oracle failures do not discard those scores.

Epoch Accuracy is the selected hypothesis's eval accuracy. OracleAccuracy keeps
the controller's equivalence flag; stopping/repair selection still uses the
original oracle and training rules, not held-out accuracy.
Each run's summary["run-N"] records final_hypothesis and final_accuracy from the
last actual generated hypothesis (including retry/batch outputs), never the
maximum score. A later response with no extracted hypothesis preserves that
last result. No output means null; an incomplete latest evaluation also remains
null instead of inheriting an earlier score. The final epoch additionally has
FinalHypothesis and FinalAccuracy. Existing historical logs are not rewritten.

Instruction Induction uses an LLM IO-pair acceptance judge for each hypothesis.
Each default batch of eight contains the hyp and held-out input/output pairs;
no GT instruction or teacher annotations are supplied. Synthetic ICL calibrates
acceptance, rejection, paraphrases, broad instructions and set scoring. The
metric is accepted eval pairs divided by all loaded eval pairs, not execution
exact match or proof of instruction equivalence. Strict equivalence remains the
separate oracle's responsibility. Raw batch prompts, responses, id-aligned
judgments and usage are recorded in EvaluationDetails.judge_logs. Uncertainty,
malformed results or failed calls leave an incomplete/null score. Judge calls
are included in epoch token accounting. See the [dataset README](../../datasets/instruction_induction/README.md).
