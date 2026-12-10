# Program-induction benchmarks

`python -m benchmarks <name> [options]` runs one of the registered datasets through `train_icl_gen.py`.

| Name | Oracle |
|---|---|
| `cryptography` | cvc5 symbolic execution of a generated Python string program |
| `list_functions` | cvc5 sequence query and bounded search |
| `instruction_induction` | LLM judge |
| `scan` | Exhaustive enumeration |
| `ilp` | cvc5 finite Horn least-model encoding and replayed counterexamples |

```bash
python -m benchmarks --list
python -m benchmarks cryptography --benchmark_id caesar:0 --mkey gpt5 --use_ce
python -m benchmarks list_functions --benchmark_id c170 --mkey gpt5 --use_ce
python -m benchmarks instruction_induction --benchmark_id antonyms --mkey gpt5 --use_ce
python -m benchmarks scan --benchmark_id rules_k10_rep01 --mkey gpt5 --use_ce
```

The existing regex task continues to use `train_icl_gen.py` directly. Dataset sources, IDs, and oracle limits are documented in [`datasets/BENCHMARKS.md`](../datasets/BENCHMARKS.md).

To run all registered default benchmark IDs with `gpt-oss-120b`, regularization, and both standard and CE settings, use [`datasets/benchmarks/run_gpt_oss_120b.sh`](../datasets/benchmarks/run_gpt_oss_120b.sh). It runs direct ICL by default; pass `--runner icl_gen` to use rule generation, or `--runner both` for both runners. The default smoke suite executes ten jobs per runner. Add `--suite all` to discover and run every locally available task ID and SCAN split. Logs go under `logs/benchmarks/`.

## Direct ICL prediction

Use `train_icl.py` for the same direct input/output ICL experiment as the regex task. Omit `--use_ce` to add each scheduled training example. Add `--use_ce` to predict each scheduled candidate with the current examples and add only mistakes as counterexamples. This CE mode uses the benchmark's labeled training pool; the symbolic and LLM equivalence oracles belong to `train_icl_gen.py`.

```bash
# Baseline
python train_icl.py --task_type cryptography --benchmark_id caesar:0 --mkey gpt5
# Counterexample ICL
python train_icl.py --task_type cryptography --benchmark_id caesar:0 --mkey gpt5 --use_ce
```

Replace `cryptography --benchmark_id caesar:0` with `list_functions --benchmark_id c170`, `instruction_induction --benchmark_id antonyms`, or `scan --benchmark_id rules_k10_rep01`. The regular `--tot_train_size`, `--start_size`, `--scale_factor`, `--eval_size`, `--eval_batch_size`, `--retries`, and `--seed` flags apply. Logs go to `logs/icl_<task_type>/model=<mkey>/std|ce/...`.

## Full dataset suites

Run the local readiness check in the intended Python environment before launching experiments:

```bash
python -m benchmarks.check --runner icl_gen --mkey gpt-oss
python -m benchmarks.check --runner icl_gen --mkey gpt5
python -m benchmarks.check --data-only
```

The check validates the active data/catalog, Python dependencies, provider credential presence and,
for local `gpt-oss`, the two CUDA-visible GPUs required by its tensor parallel configuration.
It never loads model weights or calls a paid API. Real suites fail before starting jobs if these
local requirements are missing. `--data-only` skips model-environment checks.
Use `--runner icl_gen` for instruction/program hypotheses and teacher-oracle CE;
`--runner icl` is the separate direct-IO prediction baseline.

The full suite currently contains 213 settings: 50 representative cryptography instances (25 Caesar, 13 Atbash, 12 keyboard), 50 list functions (30 original representatives plus 20 new compositions), 24 instruction-induction tasks, 50 generated SCAN conditions, and 39 ILP configurations (19 native plus 20 new). Every setting runs both standard and CE by default: 426 jobs per runner, or 852 with `both`. IDs are discovered from local data files rather than inferred from a numeric difficulty order.

```bash
# Preview the complete rule-generation run without calling any model.
python -m benchmarks.run_suite --runner icl_gen --suite all --dry-run

# Run all rule-generation settings (std and CE, with regularization).
python -m benchmarks.run_suite --runner icl_gen --suite all

# Run all settings for direct input/output ICL.
python -m benchmarks.run_suite --runner icl --suite all

# Run both experiment types.
python -m benchmarks.run_suite --runner both --suite all

# Restrict to a benchmark; repeat --task to select more than one.
python -m benchmarks.run_suite --runner icl_gen --suite all --task list_functions

# CE only, continue after failed jobs, and pass additional runner arguments.
python -m benchmarks.run_suite --runner icl_gen --suite all --mode ce --keep-going -- --retries 3 --eval_size 64
```

The existing invocation without `--suite all` still runs the five-instance smoke suite. `--mode std|ce|both` controls methods; `--mkey` controls the model. `PYTHON_BIN` and `OUTDIR` remain supported (also available as `--python` and `--outdir`). Use `--outdir logs/benchmarks_full` to keep a full experiment separate from existing smoke logs: the underlying runners overwrite the same task's output path when rerun. Generation defaults to one run per job, as before; override with `-- --rerun 3` for `icl_gen` only. Options after `--` apply to every selected runner and must be supported by each of them.

“All” means all active task IDs/splits, not an automatic expansion of model, regularization, seed, training-size or evaluation-size settings. The existing runner defaults still apply, including the evaluation cap. Jobs run sequentially; a failed job stops the suite unless `--keep-going` is supplied, and any failed job yields a nonzero final exit status. Dry-run only discovers data and prints commands; it does not create result logs or call models. The launcher can also be used directly with `python -m benchmarks.run_suite`.

## Suite inventory and difficulty

To run each domain once under std, single-inference CE and full agentic CE, use
[`run_std_single_full.sh`](../datasets/benchmarks/run_std_single_full.sh):

```bash
bash datasets/benchmarks/run_std_single_full.sh --dry-run
bash datasets/benchmarks/run_std_single_full.sh
bash datasets/benchmarks/run_std_single_full.sh --benchmarks scan
bash datasets/benchmarks/run_std_single_full.sh --conda-env cegml --mkey gpt-oss-api --benchmarks cryptography list_functions instruction_induction scan ilp --settings std single full
```

The default covers all 213 active tasks under three settings, for **639 jobs**.
Every task has one run (`--rerun 1`), ten rounds, seed 43, complete eval, and the
task's default training pool. Std uses scheduled data and one attempt per round;
single uses CE with `single_inference` and one attempt per round; full uses CE
with `agentic_reflection` and up to three attempts per round (`--full-retries 3`).
Oracle acceptance and training-fit repair stopping remain active. CE initializes
with eight examples and requests at most eight CE per later round.
Logs are isolated under `logs/benchmarks_std_single_full/{std,single,full}/`.
All configuration is passed as command-line arguments: `--python`, `--conda-env`,
`--mkey`, `--outdir`, `--seed`, `--rounds`, `--rerun`, `--full-retries`,
`--tot-train-size`, `--ce-start-size`, `--ce-batch-size`, `--eval-batch-size`, and `--eval-size`.
Use `--benchmarks DOMAIN ...` to select benchmarks and `--settings std single full`
to select methods, `--suite smoke` for one task per selected benchmark, or
`--keep-going` to finish remaining jobs after failures.

Only `--suite all` and `--suite smoke` are available. `all` runs all 213 active
settings (426 std/CE jobs per runner); `smoke` runs one default setting per task
(5 settings / 10 jobs). Use `--task` to restrict either suite.

| Task | Active levels × setting counts |
|---|---|
| Cryptography | 5 × 10 = 50 fixed representatives |
| List Functions | 5 × 10 = 50 (30 original + 20 synthetic) |
| Instruction Induction | 3 × 8 = 24 |
| SCAN | 5 × 10 = 50 |
| ILP | 5 tiers: 6/8/5/10/10 = 39 |

Difficulty tiers are task-specific supervision or structural proxies. Crypto's fixed [representative list](../datasets/cryptography/representative_50.json)
keeps ten IDs per tier; its seed is part of dataset construction. All active
annotations are in the [catalog](../datasets/benchmarks/difficulty_catalog.json).

```bash
python -m benchmarks.run_suite --runner icl_gen --suite all --dry-run
python -m benchmarks.run_suite --runner icl_gen --suite all --task cryptography
python -m benchmarks.run_suite --runner icl_gen --suite smoke --dry-run
```

## Equivalence logging for rule generation

`train_icl_gen.py` checks every valid standard **and** CE candidate with the same task oracle. Epoch logs contain `Equivalent` and `OracleCounterexamples`; the latter are verification evidence, not standard training examples. Instruction Induction also records `OracleResponse` (an additional LLM judge call per valid candidate). Both standard and CE stop the current run as soon as a candidate receives `Equivalent: true`, after saving the epoch log. Until that point, standard follows its scheduled samples and never receives oracle witnesses in prompts. `false` or `null` does not trigger equivalence-based early stopping.

Oracle failures are recorded as `OracleError` (and the legacy `Error`) with `Equivalent: null`; test-set scoring is attempted independently. List Functions now returns `true` when a completed nonempty bounded search finds no witness, as a noisy operational oracle, while Instruction Induction uses a heuristic judge. Neither is a global equivalence proof. `OracleDetails` records list search scope and policy; solver unknown/errors and empty searches remain `null` when no counterexample is found. Mutable list inputs are copied before candidate/reference execution so verification cannot change training data, test data, or recorded witnesses. Existing logs are not backfilled: these fields and protections apply to future runs.

## Backfill verification in existing standard logs

```bash
# Offline cryptography/list/SCAN; language candidates explicitly marked deferred.
python -m benchmarks.backfill_oracles --logdir logs/benchmarks_balanced

# Include the original language judge on its original two-GPU compute host.
python -m benchmarks.backfill_oracles --logdir logs/benchmarks_balanced --instruction-model gpt-oss
```

Each invocation backs up all matching std/reg files under the log directory's analysis folder before atomic in-place updates. Existing prompts, candidates, scores and training entries are preserved. Invalid original attempts remain unverified with an explicit status. Previously checked candidates are skipped unless `--force` is supplied. Instruction tasks require an explicit judge model and may incur additional model calls; there is no automatic provider substitution. Post-hoc searches use `--seed 43` by default and are distinct from the original run's random state. The report records per-epoch provenance and errors.

## Shared regex episode pipeline

All registered benchmarks call the **same `train_icl_gen.py::run_episode` used by the existing regex experiments**. There is no separate benchmark epoch/retry/selection loop. `run_benchmark` only loads data, constructs the domain adapter, calls `run_episode`, and converts checkpoint callbacks to the existing benchmark log format.

The regex entry point still calls `run_episode` without an adapter. Its data scheduling, initial CE failure fallback, reflection modes, training-fit repair loop, candidate-batch mode, best-retry selection, callback order, and acceptance-based stopping behavior are retained.

`BenchmarkEpisodeAdapter` supplies only domain hooks:

- JSON input/output example formatting and task-specific prompt text.
- A teacher implementation: `task.verify` returns oracle verdicts and witnesses; executable training examples provide repair feedback; supported test execution supplies diagnostic scores.
- Reflection/repair prompts that describe programs or instructions rather than regex syntax.
- Serialization of the shared epoch result. Flat benchmark fields remain available, with detailed attempts in `Logs` and the selected `CurrentGuess`/`CurrentGuessReasoning`.

The shared controller decides when to sample examples, reflect, retry, stop repairing a training-consistent candidate, select the best retry, emit checkpoints, and finish the run after oracle acceptance. Default benchmark configuration follows the same `agentic_reflection` semantics as regex. Increase `--retries` to allow within-epoch repair, or choose another `--reasoning_mode` using the existing runner options. Candidate-batch repair is supported through the same shared controller. Natural-language instructions do not have executable training-fit scores; their semantic failures come from the LLM oracle at the next CE epoch.

Oracle backends differ in evidence, not the controller: bounded cvc5 symbolic execution (Cryptography), bounded noisy search (List Functions), LLM judgment (Instruction Induction), and finite command enumeration (SCAN). A `true` verdict ends the run for either std or CE; `false` and `null` do not. Standard never receives oracle witnesses in its training prompts.

CE can reuse witnesses from verification of the selected candidate. When an oracle is inconclusive, labeled supplemental examples are obtained by the task adapter; oracle errors use the **original regex controller's epoch-slice fallback**. `TrainingExampleSource` records initial/counterexample/supplemental/fallback/scheduled, while the legacy `Counterexamples` field is retained for compatibility. Samples accumulate with the original regex controller's semantics, without the old benchmark-specific deduplication or no-new-example early exit. Only oracle acceptance or the configured budget ends a normal run.

`BenchmarkHandle` and the post-hoc backfill tool use the same `task.verify` contract. Existing logs and analysis snapshots have not been rewritten. Future benchmark runs may differ from old runs because they now use the original regex repair/selection flow, preserve previous reasoning, request a short reasoning summary, and follow its fallback/data-accumulation behavior.

## Migrate historical benchmark logs to the shared episode schema

```bash
# Preview the default scope: both logs/benchmarks and logs/benchmarks_balanced.
python -m benchmarks.migrate_logs --dry-run

# Back up and migrate those historical files in place.
python -m benchmarks.migrate_logs

# Limit the scope to a single experiment directory.
python -m benchmarks.migrate_logs --logdir logs/benchmarks_balanced
```

Migration reconstructs `Logs`, `Attempts`, `CurrentGuess`, `CurrentGuessReasoning`, `Accuracy`, and source/status fields from recorded evidence. It preserves prompts, responses, scores and candidate selection; it does not rerun the model, oracle or new repair algorithm. Only an existing `Equivalent: true` triggers truncation after that epoch. Older `null` values are not reinterpreted under the newer bounded-acceptance oracle policy.

`LogMigration` explicitly identifies historical execution with a new log schema. Unrecorded reasoning summaries, training scores, repair examples and earlier retry prompts remain null; the complete original Response remains available. Ambiguous historical CE/fallback entries use `TrainingExampleSource=unknown_legacy`. Generation-free terminal events are preserved in migration metadata rather than turned into fictitious LLM attempts. An accepted recheck of the same preceding candidate is attached as `OracleAuditEvents` to that candidate. All source files are archived and byte-verified before the first update, under `logs/benchmark_log_migrations/`. The migration report records original/migrated hashes and removed epoch indices. Re-running migration skips already migrated files.

## Cryptography: controlled coverage with the paper task interface

Cryptography rule generation now defaults to the task interface from *Patterns Over Principles* ([author prompt](https://github.com/HKUST-KnowComp/Robust-Rule-Induction/blob/main/prompts/crypto_prompt.py), [author data mixing](https://github.com/HKUST-KnowComp/Robust-Rule-Induction/blob/main/tasks/base.py)):

- The model starts with 8 runtime-generated input/output examples with controlled coverage and generates a complete **Python function `fn(x)`**, taking a string and returning a string. Bare functions, Python fences, and explicit ans wrappers are parsed. JSON cipher names are not accepted in this setting.
- The prompt does **not** reveal Caesar/Atbash/Keyboard, enumerate candidate rules, give a shift parameter example, or provide an implemented encryption function.
- Examples use the author's `Input: ...` / `Output: ...` format and clean base prompt. Only clean labels are supported: all std training examples and CE initial examples are generated from GT at runtime. The default pool is 384 and --tot_train_size sets its size. Nonzero OOD ratios are rejected; original train IO is not used. There is no noise option; published noise examples are never loaded into the observed training set.
- The task defaults override the incremental benchmark sample schedule: std and CE start with the same 8 generated examples. Standard grows to its training budget within the same selected letter alphabet; oracle CE may introduce other letters. Default eval contains 1,000 fixed pairs per task: the original ten followed by 990 GT-generated pairs spanning lengths 1–10 and the complete case-sensitive alphabet. Random train excludes the full eval pool, even under eval caps. Every hypothesis is scored on all loaded pairs; `--eval_size 10` evaluates just the preserved original ten. The evaluation and training protocols are `crypto_fixed_GT_eval_1000_v1` and `crypto_random_coverage_v1`.
- The prompt requests a concise summary in `<reasoning>...</reasoning>` and the complete Python function in `<ans>...</ans>`, using the shared benchmark output instruction. This output format extends the original paper prompt. No extra regularization preamble is appended, even if the suite passes `--use_reg`. Within-epoch repair, CE refinement and acceptance stopping continue to use the shared regex episode controller.

```bash
# Clean paper task interface, std and CE, 50 representative Cryptography IDs.
python -m benchmarks.run_suite --runner icl_gen --suite all --task cryptography --outdir logs/benchmarks_crypto_paper

# Explicit runtime-generated training budget.
python -m benchmarks.run_suite --runner icl_gen --suite all --task cryptography --outdir logs/benchmarks_crypto_random -- --tot_train_size 1000
```

These are rule-generation (`icl_gen`) options. The original paper's SRR/SC/SR methods, model choice and noise-consistency aggregation are **not reproduced by our shared CE method**. The current synthetic training data extends the paper task; it does not label our method as a reproduction of every paper experiment. Direct IO ICL remains a separate experiment type.

The Cryptography oracle now uses the **cvc5 Python API** to symbolically execute the candidate `fn(x)` and assert that it disagrees with the known reference transformation. Every position is an arbitrary ASCII letter (`A–Z`, `a–z`); lengths 0 through 10 are checked, without enumerating mappings or sampling words. Neither training words nor held-out test words are used in this query. A SAT model is replayed through the Python executor before being returned as an input/output counterexample. Runtime failures also count as disagreements.

If all lengths are UNSAT, `Equivalent: true` means equivalence **only on this bounded domain**, and the shared std/CE controller stops. Unsupported Python constructs and solver unknown/timeout yield `null`, with no random-search fallback. Each solver check has a 10-second limit. `OracleDetails` records the backend, domain, policy, searched/proved lengths, query count and status. Supported constructs include bounded `for` loops, branches, arithmetic and modulo, character indexing, `ord`/`chr`, ASCII case operations, string concatenation, `join` comprehensions and translation tables. Arbitrary Python (for example `while`, nested helper functions or symbolic comprehension filters) is intentionally inconclusive. The closed-JSON SMT oracle remains only for explicit compatibility with historical logs; the backfill tool selects that mode for old files without paper-task metadata. Existing logs are not rewritten by this change.

## List Functions: original clean task protocol

List Functions uses the clean task interface from *Patterns Over Principles* ([author prompt](https://github.com/HKUST-KnowComp/Robust-Rule-Induction/blob/main/prompts/list_function_prompt.py), [author generator](https://github.com/HKUST-KnowComp/Robust-Rule-Induction/blob/main/tasks/list_function.py)). The 250 original functions and IO remain archived. L1–L3 retain the selected 30 original representatives: old L1/L2 form L1, old L3 forms L2, and old L4/L5 form L3. L1/L3 select one per adjacent candidate pair using operation-tag diversity; L2 retains all ten. L4 adds ten two-rule compositions with weighted-AST scores in 174–311; L5 adds ten three-rule compositions with scores in 312–449. These equal-width extensions follow L3's 36–173 span. Stages are inlined into one function, without using model scores. The active 50-task inventory is [extended_50.json](../datasets/list_functions/extended_50.json); earlier 30/50-task inventories remain archived. All std training IO and CE initial IO are generated from GT at runtime using a seeded mixed-pattern sampler; both start from the same eight examples, with a default pool of 384 controlled by --tot_train_size. Each task now has 1,000 fixed eval pairs: its previous ten retained as a prefix, plus 990 independently seeded GT-generated pairs using the same mixed-pattern input sampler. Train and CE search exclude the complete eval input set, even under eval caps. The 20 new train/eval snapshots under `datasets/list_functions/generated/` also contain 1,000 eval pairs. Every hypothesis is scored on the complete loaded eval; `--eval_size 10` evaluates only the preserved previous ten. Logs include `list_fixed_GT_eval_1000_v1` to distinguish new scores.

The model generates `fn(x)`, taking and returning a list of integers. The prompt does not disclose the reference function or restrict the Python language to arithmetic/list operations. Normal Python constructs, helper functions and imports are executed in a fresh namespace with a 10-second timeout per call, like the author execution approach. This executor is not a security sandbox. Historical `transform(x)` candidates remain executable. Fenced code and ans-wrapped code are extracted before execution.

As requested for our experiments, the shared prompt still requests concise `<reasoning>` and `<ans>` blocks; these tags extend the original prompt. Extra regularization is disabled even when the suite passes `--use_reg`. TaskSettings records the clean paper task protocol. Shared retry/CE/acceptance control and the existing bounded noisy list oracle remain our method, not a reproduction of the original paper's SRR algorithm or a global equivalence proof. The list oracle excludes held-out inputs and uses length 3–10 / integers 0–999. Its symbolic fragment is unchanged in expressive scope: an unsupported SMT translation uses the existing concrete search, rather than rejecting valid Python. Existing logs are not rewritten.

## SCAN: partial-rule tasks and generated train/eval

SCAN uses [50 partial-rule tasks](../datasets/scan/README.md), with ten replicates per tier in increasing rule-count order. Each subset defines a legal command language: every operator used in every subclause must belong to that task. GT is the original SCAN interpreter restricted to that language. Train, eval and the exhaustive oracle all use this same domain; behavior on other constructions is not evaluated.

The ascending tier means are 40%, 55%, 70%, 85%, 100% of the ten composition rules (plain directions, opposite, around, repetition, and/after): L1=4, L2=5/6, L3=7, L4=8/9, L5=10. L1 has the smallest task language and L5 the largest; this structural score does not guarantee monotonic model accuracy. All six lexical actions remain available. Every initial eight train IO cover the task's entire rule set and lexical actions, identically for std and CE.

The generator mirrors the original simple split's 80/20 ratio inside each task's domain. The v1 protocol uses a fixed reproducible shuffle. The same `generate_io(..., split='train'|'eval')` API labels both splits using GT. Runtime seed and requested sizes change sample order/count without changing membership or permitting overlap. Default train size is 384 unique IO; default eval is the full generated eval partition, varying from 106–212 in L1 up to 4,182 in L5. The 50 default train/full-eval snapshots and complete partition hashes are exported under `datasets/scan/generated/`. A positive `--eval_size` caps the fixed partition. Every hypothesis is scored, and the last actual hypothesis determines the final score.

The oracle enumerates only that task's legal domain, including its generated eval, so CE can expose held-out labels but never out-of-scope rules. Candidate execution remains normal Python with a 10-second per-input timeout and 30-second stage budgets; incomplete checks report null with completeness details. No rejection is based on behavior outside the partial task. The prompt requests the same Python `transform(x)` function and states that only the task's language is evaluated.

`python -m tasks.benchmarks.scan` rebuilds the inventory and 50 exported datasets without downloading. All 104 original split pairs remain archived and explicitly loadable with their original train/eval and full oracle. Restore original files with `python -m tasks.benchmarks.scan --restore` or `--archive /path/to/SCAN.zip`. Log names contain `scan_partial_rules_io_v1`. Supplementary reference configurations do not enter the active suite; historical full-GT backfill retains its original oracle scope.

## Instruction Induction: grounded semantic teacher (v1)

The teacher now uses the official human annotations under `datasets/instruction_induction/annotations`, induction-only reference examples spread across the whole induction pool, and task-specific acceptance rules. The learner still sees IO examples only. `cause_and_effect` is corrected to selecting the cause from two sentences in alternating order, matching the official prepared induction prompts; historical cause-to-effect logs describe a different task and are not rewritten.

Prompt construction and CE validation live in `tasks/benchmarks/instruction_induction.py`. Independent synthetic calibration examples cover shortcuts, equivalent instructions, set ordering, and both directions of accepted-IO disagreement. `Equivalent` requires equality of the accepted IO-pair relations, with neither extra nor missing pairs; the LLM judgment remains heuristic, not a formal proof. Each CE specifies one IO pair with opposite GT/hypothesis acceptance labels. Each inferred instruction is evaluated by an LLM judge given the hyp and batches of original eval IO pairs. The judge returns one acceptance label per pair, with default batch size 8 (`--eval_batch_size`). Handwritten synthetic ICL calibrates direct pair acceptance; no GT instruction or task-specific teacher context is supplied. The score is the fraction of positive eval pairs accepted by the hyp, so it does not establish exact instruction equivalence. CE schema, known answer aliases, deterministic labels for supported tasks and simple-past passive domain are checked before feedback. Invalid witnesses cannot cause rejection, and an unsubstantiated `false` or contradictory JSON yields `null`, not automatic acceptance. Novel open-language CE semantics still depend on the same LLM; there is no independent executor certifying its proposed candidate output.

Future logs include policy, actual oracle prompt, raw verdict, rejection reasons and GT source under `OracleDetails`. No execution/test examples are used to build or validate teacher context. The shared regex episode controller is unchanged. Historical audit, reviewed cases, prompt snapshots and gpt-oss-api replays are in `analysis/instruction_oracle_review/`; original benchmark logs are preserved. The replay results are selected diagnostic cases, not an unbiased estimate of oracle accuracy or updated experiment success rates.

## ILP: structural difficulty and GT-generated contexts

All 19 native task definitions are retained. Difficulty uses one structural score: the total body atoms in a shortest-known correct Horn GT program, including auxiliary definitions. L1 1–3 (6 tasks), L2 =4 (8), L3 5–7 (5), L4 8–10 (10), L5 11–13 (10). New L4/L5 each cover numeric stride reachability, ordered typed graph paths, multigeneration family relations and colored-list rules. References contain useful rules only; numeric strides use minimal-length addition chains. Relatedness retains its equivalent four-body-atom program. The score is relative to the provided background and rule language, not a proved global minimum or calibrated LLM accuracy.

[GT generation](../datasets/ilp/README.md) creates fresh task-specific train backgrounds and labels. Native eval uses the original dataset’s `scaleup.eval` without resampling. The 20 new tasks have independent fixed GT eval at seed 1043, stored under `datasets/ilp/synthetic/`; these are new constructions, not author-published configurations. Independent GT algorithms are checked against reference-program execution; native labels also match their original data. The generator needs only the standard library. Native sampling adapts the original constructions without claiming bitwise reproduction. Numeric chains retain their prescribed structure while query order is randomized.

Original context sizes are retained for all 39 tasks: unary tasks train on 384 objects/evaluate on 512, binary tasks use 20/24 objects. Default training is 384 unique queries; default eval covers all 512 unary or 576 binary queries. Runtime train seed defaults to 43; fixed eval is independent of training seed/budget. Both std and CE start with the same eight generated IO. Every extracted hypothesis is scored, and the last actual hypothesis determines final accuracy. All target atoms in both declared contexts are checked by the oracle, including queries beyond the sampled/capped pools.

Run `python -m tasks.benchmarks.ilp` to export all 39 datasets and manifest/CSV under `datasets/ilp/generated/`, then refresh `python -m benchmarks.difficulty`. The original root JSON files remain archived; `--rebuild-archive` explicitly regenerates only native data using the optional author dependencies. Native logs retain `ilp_GT_train_original_eval_v1`; new tasks use `ilp_synthetic_GT_train_fixed_eval_v1`. Historical backfill reconstructs each logged seed/context/protocol. The rule language remains positive function-free unary/binary Horn with recursion and auxiliary predicates, not Python classifiers or arithmetic shortcuts. Optional cvc5 is required for real finite SMT verification; data generation needs only the standard library.

```bash
python -m benchmarks.run_suite --runner icl_gen --suite all --task ilp --dry-run
python -m benchmarks.run_suite --runner icl_gen --suite all --task ilp
```


## Token accounting (regex and benchmarks)

New round logs include `InputTokens` and `OutputTokens`. `TokenUsage` contains the same totals, `TotalTokens`, `ModelCalls`, `UsageComplete`, known partial totals, and a `Calls` array. Round totals include every LLM call within that round: candidate generation, retries/repairs, CE generation and LLM oracle verification where applicable. Judging multiple candidates from one response does not multiply its token count. Each generation attempt/query also retains its own `TokenUsage`.

API calls use provider `prompt_tokens`/`completion_tokens`; output tokens therefore include reasoning tokens when the provider includes them. Provider-reported reasoning counts are preserved per call when available. vLLM uses actual prompt/completion token IDs; Transformers uses actual input/generated sequence lengths. Counts include model input formatting and generated special tokens, not just visible response text. No extra generation, tokenization pass or model call is made to collect usage.

When exact usage is unavailable or a call fails without usage, the corresponding total is `null`, `UsageComplete` is false, and known partial totals remain available. Missing usage is never treated as zero. Round scopes are restored after early stopping or exceptions. Existing model callers continue receiving string-compatible responses. Historical logs are not backfilled.

`NumTrainingSamples` already records accumulated training entries used by the round, including added CE, and is not a unique-example count or number of tokens. Generation logs and benchmark direct-IO logs store an integer; the original regex direct-IO runner retains its existing `{positive, negative, total}` schema. Validation queries, oracle inputs and repeated presentations across retries are not additional training entries.


### ILP SMT oracle

ILP uses the cvc5 Python API (no `cvc5` executable). `finite_Horn_ranked_smt_v1` checks every target atom in the generated train context and fixed eval context for all 39 tasks, independently of sampling/eval caps. A resource-bounded relevance grounder builds ground rule supports; query-directed slicing then removes auxiliary atoms irrelevant to these targets. The grounder does positive support closure, so SMT does not eliminate finite grounding cost. The oracle does not compare Python prediction labels and merely wrap that verdict in SMT: candidate atoms are Boolean variables; Horn closure and well-founded integer derivation ranks encode their exact least-model truth. A mismatch query against the GT labels drives SAT counterexample extraction or UNSAT acceptance.

SAT witnesses are replayed through the independent Horn executor and stored with their background `num_constants`. `true` requires UNSAT for the complete combined domain; `false` requires a replayed witness; SMT unknown, time/grounding limits or a failed replay do not turn into acceptance. `OracleDetails` records context sizes, support/encoded-atom counts, status, solver query count, elapsed time and proof scope. Defaults: 10 seconds per SMT query, 30 seconds for the whole search, 10 million grounding/join work items, 300,000 facts/supports and 200,000 intermediate bindings. Runtime scoring has its own bounds; an oracle resource-limit result skips repeated expensive scoring. Empty background relations retain their declared arity.

This remains finite-context equivalence, not a proof over arbitrary graphs or arbitrary domain sizes. The generated samplers retain each task's GT, including GraphColoring's unary same-color-neighbor target. Previously generated logs retain their original oracle policy. See [implementation and validation](../analysis/ilp_integration/smt_oracle_implementation_zh.md).


## Full difficulty inventory and recorded selections

`python -m benchmarks.difficulty` regenerates the catalog, including source SHA-256 checksums. The catalog covers every `--suite all` ID. New benchmark logs record `TaskSettings.Difficulty`; Crypto logs record runtime coverage generation; legacy hypothesis format uses the same generated inputs, and nonzero published OOD mixtures are disabled. Classification metadata is not inserted into learner prompts.

Each normal suite run writes `suite_manifest_<suite>_<mode>_<plan-hash>.json` to its output directory. It records all selected IDs, difficulty metadata, model/mode/runner and extra arguments. Override the path with `--manifest PATH`; explicit manifests can also be exported with `--dry-run`. No model calls are made by catalog generation or dry runs. Historical logs remain unchanged.

```bash
python -m benchmarks.run_suite --runner icl_gen --suite all --dry-run --manifest analysis/benchmark_difficulty/all_settings.json
```


## Native dataset coverage

Instruction Induction has 24 native task types, containing 67,662 induce IO and 2,156 execute IO in this checkout. Full execute IO is now loaded by default; a positive `--eval_size` explicitly limits supported tasks. Regex keeps its existing default of 32 evaluation examples. Direct-IO ICL evaluates all loaded IO; instruction generation separately judges IO acceptance over the execute split and uses its semantic oracle for exact-equivalence decisions.

SCAN keeps all 104 official splits archived and uses 50 generated partial-rule tasks in `all`. Each active task generates disjoint train/eval within its own partial rule language, and its oracle checks only that legal domain. ILP covers all 19 native configurations plus 20 new L4/L5 tasks; all generate fresh GT-labeled train contexts. Native eval remains original; new tasks have independent fixed GT eval. WN remains a separate unsupported knowledge-graph task.

Crypto, List Functions, SCAN and ILP generate 384 training IO by default. Other benchmarks retain their available training pools; `-- --tot_train_size 0` explicitly selects this same default (fixed paper protocols retain their task-specific defaults). Equivalence early stopping remains active, and large training pools can exceed model context limits if reached. Logs distinguish `TrainingPoolSize`, `ScheduledTrainingBudget` and `EvaluationPoolSize`. This change does not concatenate every original IO into the first prompt.

Supplementary dataset references: see [native coverage and per-task counts](../analysis/benchmark_difficulty/native_dataset_coverage_zh.md) and the [full difficulty inventory](../analysis/benchmark_difficulty/setting_difficulty_catalog_zh.md).


## Default budgets: full training pool, ten rounds

Crypto, List Functions, SCAN and ILP default to 384 generated training IO; None/0/negative budgets use that generated default. Std starts with eight samples and uses ten geometrically spaced cumulative counts: 8, 12, 19, 29, 45, 69, 106, 162, 250, 384. Instruction Induction uses its original induce pool and starts std at three by default. CE in all five benchmarks starts with eight seeded training pairs; later rounds give at most eight counterexamples by default. Its initial pairs use the same seeded training order as std. A one-round direct-ICL CE run still initializes with eight rather than consuming the full pool. Every method may stop earlier on oracle acceptance. `--scale_factor` applies to the natural schedule restored by `--rounds 0`; positive round budgets determine the effective geometric growth ratio.

CE has ten rounds by default and adds oracle counterexamples as before; it does not forcibly consume the whole training pool. Explicit `--ce_epochs` overrides CE rounds. Explicit positive `--tot_train_size` sets a sample cap for tasks without fixed paper-protocol overrides. Equivalence early stopping remains active. Large full pools can exceed model context limits if reached; no silent truncation is added. New logs record TrainingPoolSize, ScheduledTrainingBudget, RoundBudget and StandardSampleSchedule.

Original regex has no fixed finite native IO pool, so its omitted sample-budget default remains 384; its ten-round schedule also fits the chosen budget. Direct-IO benchmark runners use the same full-pool/ten-round defaults.

## Task module layout

All five benchmarks now live in [`tasks/benchmarks/`](../tasks/benchmarks/README.md), one same-name module per task. That directory owns data loading/generation, prompts, oracle construction, equivalence/CE rules, eval settings and difficulty definitions. This directory retains shared runners and the public benchmark registry. Task implementation imports use `tasks.benchmarks.<task>`.

## Per-hypothesis held-out scoring

Every generated hypothesis records scoreEvalSet over the complete loaded eval
pool, independently of oracle acceptance. Each run records final_hypothesis and
final_accuracy under summary["run-N"]; the final epoch also records FinalAccuracy.
The final score comes from the last actual hypothesis, not the best historical
score or the Equivalent flag. Empty later outputs preserve the last hypothesis;
incomplete evaluations remain null. See the task-module README for batch,
Instruction Induction IO-acceptance judging and token-accounting details.

List Functions generation and task construction are documented in [the dataset README](../datasets/list_functions/README.md); original eval IO is preserved, new compositional tasks have fixed GT-generated eval, and old logs remain historical.
