"""Shared benchmark ICL runners and regex-controller episode adapters."""

from __future__ import annotations

from copy import deepcopy
import json
import random
import re
from pathlib import Path

from prompting.benchmarks import ICL_PROMPT, ICL_TASKS
from tasks.benchmarks import BenchmarkTask, get_task_class, default_benchmark_ids
from scheduling import geometric_sizes, round_schedule
from modeling.usage import track_token_usage, response_usage, call_with_usage


DEFAULT_IDS = default_benchmark_ids()


def _schedule(total: int, start: int, factor: float) -> list[int]:
    return geometric_sizes(total,start,factor)


def _parse_answers(response: str | None, count: int):
    if not response:
        return None
    blocks = re.findall(r"<ans>\s*(.*?)\s*</ans>", response, flags=re.DOTALL)
    if not blocks:
        return None
    try:
        answers = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    return answers if isinstance(answers, list) and len(answers) == count else None


def _equal(kind: str, predicted, expected) -> bool:
    return get_task_class(kind).equal_prediction(predicted, expected)


def _prompt(task: BenchmarkTask, seen, inputs, regularize=False):
    examples = "\n".join(task.format_pair(x, y) for x, y in seen) or "(none)"
    queries = "\n".join(json.dumps(x, ensure_ascii=False) for x in inputs)
    return (ICL_PROMPT.replace("{task}", getattr(task, "icl_instruction", ICL_TASKS[task.kind]))
            .replace("{regularization}", "Prefer the simplest rule consistent with the examples." if regularize else "")
            .replace("{examples}", examples)
            .replace("{count}", str(len(inputs)))
            .replace("{inputs}", queries))


def _query(task, seen, batch, call_model, regularize=False):
    prompt = _prompt(task, seen, [x for x, _ in batch], regularize)
    response = call_with_usage(call_model, prompt)
    answers = _parse_answers(response, len(batch))
    correct = None if answers is None else sum(
        _equal(task.kind, prediction, expected)
        for prediction, (_, expected) in zip(answers, batch)
    )
    return {"Prompt": prompt, "Response": response, "TokenUsage": response_usage(response), "Prediction": answers,
            "GroundTruth": [y for _, y in batch], "Correct": correct}


def run_icl(args, response_fn=None):
    """Run baseline or mistake-driven CE ICL; response_fn enables offline checks."""
    kind = args.task_type
    benchmark_id = args.benchmark_id or DEFAULT_IDS[kind]
    task = BenchmarkTask(kind, benchmark_id, seed=args.seed, eval_size=args.eval_size, train_size=args.tot_train_size)
    if response_fn is None:
        from benchmarks.check import require_environment
        require_environment([kind],args.mkey,'icl')
        from keysecrets import api_key
        from modeling.llm import load_model_and_tokenizer, run_model
        model, tokenizer = load_model_and_tokenizer(args.mkey, api_key)
        response_fn = lambda prompt: run_model(args.mkey, model, tokenizer, prompt, temp=args.temp)

    rng = random.Random(args.seed)
    pool = list(task.train)
    if getattr(task, "shuffle_training", True):
        rng.shuffle(pool)
    defaults = getattr(task, "episode_defaults", {})
    requested_total=defaults.get("tot_train_size",args.tot_train_size)
    total=len(pool) if requested_total is None or requested_total<=0 else min(requested_total,len(pool))
    task.task_settings.update(TrainingPoolSize=len(pool),ScheduledTrainingBudget=total,EvaluationPoolSize=len(task.eval))
    sizes = round_schedule(_schedule(total,defaults.get("start_size",args.start_size),args.scale_factor),getattr(args,"rounds",10))
    task.task_settings["RoundBudget"]=getattr(args,"rounds",10) or None
    task.task_settings["StandardSampleSchedule"]=sizes
    ce_limit = getattr(args, "ce_batch_size", 8)
    if ce_limit < 1:
        raise ValueError("ce_batch_size must be positive")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", benchmark_id) + getattr(task, "log_suffix", "")
    mode = "ce" if args.use_ce else "std"
    reg = "reg" if args.use_reg else "noreg"
    outpath = Path(args.outdir) / f"icl_{kind}" / f"model={args.mkey}" / mode / reg / f"benchmark={safe_id}.json"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    result = {"task_type": kind, "benchmark_id": benchmark_id, "mode": mode, "epochs": []}
    if getattr(task, "task_settings", None):
        result["TaskSettings"] = task.task_settings
    seen = []
    cursor = 0
    for epoch, target_size in enumerate(sizes):
        with track_token_usage() as epoch_usage:
            candidates = pool[cursor:target_size]
            cursor = target_size
            if args.use_ce and epoch == 0 and getattr(task,'icl_ce_seed_examples',False):
                cursor = min(defaults.get('ce_start_size',8),total)
                candidates = pool[:cursor]
            if args.use_ce and not (epoch == 0 and getattr(task, "icl_ce_seed_examples", False)):
                additions = []
                ce_logs = []
                for start in range(0, len(candidates), args.eval_batch_size):
                    if len(additions) >= ce_limit:
                        break
                    batch = candidates[start:start + args.eval_batch_size]
                    log = _query(task, seen, batch, response_fn, args.use_reg)
                    ce_logs.append(log)
                    if log["Prediction"] is not None:
                        additions.extend((x, y) for (x, y), prediction in zip(batch, log["Prediction"])
                                         if not _equal(kind, prediction, y))
                additions = additions[:ce_limit]
                seen.extend(additions)
            else:
                additions = candidates
                ce_logs = []
                seen.extend(candidates)

            correct = 0.0
            eval_logs = []
            for start in range(0, len(task.eval), args.eval_batch_size):
                batch = task.eval[start:start + args.eval_batch_size]
                retry_logs = [_query(task, seen, batch, response_fn, args.use_reg)
                              for _ in range(args.retries)]
                eval_logs.extend(retry_logs)
                valid = [log["Correct"] for log in retry_logs if log["Correct"] is not None]
                if valid:
                    correct += sum(valid) / len(valid)
            accuracy = correct / len(task.eval) if task.eval else None
            result["epochs"].append({"epoch": epoch, "NumTrainingSamples": len(seen),
                                     "AddedExamples": len(additions), "Accuracy": accuracy, **epoch_usage.log_fields(),
                                     "CounterexampleLogs": ce_logs, "EvalLogs": eval_logs})
            with outpath.open("w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
            print(f"Epoch {epoch}: accuracy={accuracy}, training samples={len(seen)}")
    return result


class BenchmarkEpisodeAdapter:
    """Formatting, feedback and teacher hooks; no epoch/retry/selection loop."""

    def __init__(self, task, config, data, call_model):
        self.task, self.config, self.data = task, config, data
        self.call_model = call_model
        self.verdicts = {}
        self.epoch = -1
        self.last_additions = []
        self.example_source = "scheduled"
        self.seen = []
        self.evaluations = []
        self._pending_evaluations = {}

    def _evaluate_hypothesis(self, candidate):
        details = {'test_examples': len(self.task.eval), 'evaluation_complete': False}
        accuracy, error = None, None
        try:
            self.task.progress('eval', len(self.task.eval))
            accuracy, details = self.task.evaluate_candidate(
                candidate, llm_call=self.call_model,
                batch_size=getattr(self.config, 'eval_batch_size', 8))
        except Exception as exc:
            error = str(exc)
            details.update(stop_reason='evaluation_error', error=error)
        entry = {'Prediction': candidate, 'scoreEvalSet': accuracy,
                 'EvaluationDetails': deepcopy(details)}
        if error:
            entry['ScoreError'] = error
        self.evaluations.append(entry)
        print(f"[benchmark eval] accuracy={accuracy}; "
              f"checked={details.get('examples_checked', 0)}/{len(self.task.eval)}", flush=True)
        return entry

    def evaluate_generated_hypotheses(self, prediction):
        """Evaluate every extracted hypothesis, including all members of a batch."""
        self._pending_evaluations = {}
        entries = []
        candidates = prediction if isinstance(prediction, list) else [prediction]
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            entry = self._evaluate_hypothesis(candidate)
            self._pending_evaluations.setdefault(candidate, []).append(entry)
            entries.append({'CandidateIndex': index, **entry})
        return entries

    def final_evaluation(self):
        """Use the last actual hypothesis, without maximizing or substituting oracle success."""
        if not self.evaluations:
            return {'final_hypothesis': None, 'final_accuracy': None,
                    'evaluated_hypotheses': 0, 'evaluation_status': 'no_hypothesis'}
        last = self.evaluations[-1]
        return {'final_hypothesis': last['Prediction'], 'final_accuracy': last['scoreEvalSet'],
                'evaluated_hypotheses': len(self.evaluations),
                'evaluation_status': 'complete' if last['EvaluationDetails'].get('evaluation_complete') else 'incomplete',
                'evaluation_details': deepcopy(last['EvaluationDetails'])}

    def reference(self):
        # The shared controller passes this token through to teacher hooks.
        return self.task.benchmark_id, None

    def format_pair(self, x, y):
        return self.task.format_pair(x, y)

    def reflection_prompt(self, previous_reasoning, previous_candidate, inputs, labels):
        if previous_candidate is None:
            return ""
        title = ("New counterexamples" if self.example_source == "counterexample"
                 else "Additional labeled examples")
        examples = "\n".join(self.format_pair(x, y) for x, y in zip(inputs, labels))
        return ("Previous reasoning:\n" + (previous_reasoning or "(none)")
                + "\nPrevious hypothesis: " + previous_candidate
                + f"\n{title}:\n" + examples
                + "\nRevise the hypothesis using these examples.\n")

    def candidate_prompt(self, candidate_count=10):
        return (f"\nGenerate exactly {candidate_count} diverse candidate solutions. "
                "Wrap each complete candidate in its own <ans> block. "
                "You may provide one shared <reasoning> block.\n")

    def generate_counterexamples(self, *, bs, regex_gt, regex_gen, clustered, generation_mode):
        self.epoch += 1
        self.example_source = "fallback"
        # Match the shared controller's fallback slice if an oracle raises.
        start = self.epoch * self.config.ce_start_size
        self.last_additions = list(zip(
            self.data['train_ex'][start:start+self.config.ce_start_size],
            self.data['train_labels'][start:start+self.config.ce_start_size]))
        if regex_gen is None:
            pairs = list(zip(self.data['train_ex'][:self.config.ce_start_size],
                             self.data['train_labels'][:self.config.ce_start_size]))
            self.example_source = "initial"
        else:
            verdict = self.verdicts.get(regex_gen)
            if verdict is None:
                verdict = self.task.verify(regex_gen, bs, llm_call=self.call_model)
            if verdict.error:
                raise RuntimeError(verdict.error)
            pairs = verdict.counterexamples
            self.example_source = "counterexample"
            if not pairs and verdict.equivalent is not True:
                pairs = self.task.supplemental_examples(self.seen, self.config.ce_start_size)
                self.example_source = "supplemental"
                if not pairs:
                    raise RuntimeError("Oracle inconclusive with no supplemental examples")
        self.last_additions = deepcopy(pairs)
        return [x for x, _ in pairs], [y for _, y in pairs]

    def judge_regex(self, *, msg, fst_gt, train_ex, train_labels, eval_ex, eval_labels):
        """Teacher protocol inherited from regex; the implementation uses task.verify."""
        result = dict(msg)
        self.seen = list(zip(train_ex, train_labels))
        result.update(Equivalent=None, scoreTrainSet=None, scoreEvalSet=None,
                      CandidateValid=False, OracleStatus="not_checked")
        candidate = result.get('Prediction')
        if isinstance(candidate, str) and candidate.strip():
            pending = self._pending_evaluations.get(candidate, [])
            evaluation = pending.pop(0) if pending else self._evaluate_hypothesis(candidate)
            result.update({key: deepcopy(value) for key, value in evaluation.items() if key != 'Prediction'})
        self.task.progress('validate')
        try:
            example = train_ex[0] if train_ex else self.task.train[0][0]
            self.task.validate_candidate(candidate, example)
        except Exception as exc:
            result['Error'] = result['ValidationError'] = str(exc)
            result['RepairExamples'] = []
            return result
        result['CandidateValid'] = True
        verdict = self.task.verify(candidate, self.config.ce_batch_size, llm_call=self.call_model)
        self.verdicts[candidate] = verdict
        result.update(verdict.log_fields())
        if self.task.skip_execution_after_oracle(verdict):
            result['RepairExamples'] = []
            result['TrainingDetails'] = {
                'training_complete': False,
                'stop_reason': 'oracle_resource_limit',
            }
            return result
        self.task.progress('train', len(self.seen))
        errors = self.task.training_errors(candidate, self.seen)
        if getattr(self.task, 'last_training_details', None) is not None:
            result['TrainingDetails'] = self.task.last_training_details
        result['RepairExamples'] = (errors or [])[:16]
        if errors is not None and self.seen:
            result['scoreTrainSet'] = 1.0 - len(errors) / len(self.seen)
        return result

    def retry_prompt(self, *, task, msg, train_ex, train_labels):
        valid = msg.get('CandidateValid', False)
        fit = msg.get('scoreTrainSet')
        # Non-executable instruction hypotheses have no training execution score;
        # their semantic failures are supplied by the oracle at the next epoch.
        score = 0.5 * valid + 0.5 * (fit if fit is not None else float(valid))
        if score >= 1.0:
            return None, score
        examples = '\n'.join(self.format_pair(x, y) for x, y in msg.get('RepairExamples', []))
        feedback = msg.get('ValidationError') or msg.get('Error') or 'Training examples remain inconsistent.'
        return ("\nRepair the previous attempt while preserving the parts that fit."
                "\nPrevious reasoning:\n" + (msg.get('Reasoning') or '(none)')
                + "\nPrevious attempt:\n" + (msg.get('Prediction') or '(none)')
                + "\nRepair feedback: " + feedback
                + "\nRepair examples:\n" + (examples or '(none)') + '\n'), score

    def epoch_record(self, epoch, result):
        """Keep the existing flat benchmark schema plus the shared detailed trace."""
        logs = result['Logs']
        selected = next((m for m in reversed(logs)
                         if m.get('Prediction') == result['CurrentGuess']
                         and (not m.get('IsCandidateRepairBatch') or m.get('IsCandidateRepair'))), {})
        record = {**selected, 'epoch': epoch,
                  'NumTrainingSamples': result['NumTrainingSamples'],
                  'CurrentGuess': result['CurrentGuess'],
                  'CurrentGuessReasoning': result['CurrentGuessReasoning'],
                  'Accuracy': selected.get('scoreEvalSet'), 'OracleAccuracy': result['Accuracy'], 'Logs': logs,
                  'InputTokens': result['InputTokens'], 'OutputTokens': result['OutputTokens'],
                  'TokenUsage': result['TokenUsage'],
                  'Counterexamples': deepcopy(self.last_additions) if self.config.use_ce else [],
                  'TrainingExampleSource': self.example_source if self.config.use_ce else 'scheduled',
                  'Attempts': [{'Response': m.get('Response'), 'Prediction': m.get('Prediction'),
                                'Reasoning': m.get('Reasoning'), 'TokenUsage': m.get('TokenUsage'),
                                'scoreEvalSet': m.get('scoreEvalSet'),
                                'Error': m.get('ValidationError')}
                               for m in logs if not m.get('IsCandidateRepair')]}
        if result['Accuracy'] == 1.0:
            record['StopReason'] = 'oracle_accepted'
        return record
