"""Shared task contract, episode bookkeeping, scoring and result serialization."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

DATA_ROOT = Path(__file__).resolve().parents[2] / 'datasets'


@dataclass(frozen=True)
class OracleResult:
    """Shared verdict contract; backend-specific evidence is opaque to runners."""
    equivalent: bool | None
    counterexamples: list
    details: dict | None = None
    response: str | None = None
    error: str | None = None

    def log_fields(self):
        status = ('error' if self.error else 'accepted' if self.equivalent is True
                  else 'rejected' if self.equivalent is False else 'inconclusive')
        fields = {'Equivalent': self.equivalent,
                  'OracleCounterexamples': deepcopy(self.counterexamples),
                  'OracleStatus': status}
        if self.details is not None:
            fields['OracleDetails'] = deepcopy(self.details)
        if self.response is not None:
            fields['OracleResponse'] = self.response
        if self.error is not None:
            fields['OracleError'] = fields['Error'] = self.error
        return fields


def _pairs(items):
    return [(item['input'], item['output']) for item in items]


def _read_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


class BenchmarkTask:
    """Backward-compatible factory and shared interface for task-owned adapters."""
    requires_llm_oracle = False
    oracle_guarantee = 'finite_domain_equivalence'
    evaluate_all = False
    stage_time_budget = None
    resource_timeout_inconclusive = False

    def __new__(cls, kind, *args, **kwargs):
        if cls is BenchmarkTask:
            from . import get_task_class
            return object.__new__(get_task_class(kind))
        return object.__new__(cls)

    def __init__(self, kind, benchmark_id, seed=43, eval_size=None, *,
                 crypto_setting='paper', crypto_ood_ratio=0., train_size=None):
        self.kind, self.benchmark_id = kind, benchmark_id
        self.seed = seed
        self.rng = random.Random(seed)
        self._load(benchmark_id, eval_size=eval_size, crypto_setting=crypto_setting,
                   crypto_ood_ratio=crypto_ood_ratio, train_size=train_size)
        self.task_settings['Difficulty'] = self.difficulty_annotation()
        self.annotate_difficulty()

    def _load(self, benchmark_id, **options):
        raise NotImplementedError

    def annotate_difficulty(self):
        """Task hook for configuration-dependent difficulty provenance."""

    def difficulty_annotation(self):
        from benchmarks.difficulty import annotation
        return annotation(self.kind, self.benchmark_id)

    def progress(self, stage, count=None):
        """Optional task-specific progress output used by the shared episode."""

    def configure_historical_verifier(self):
        """Optional compatibility setup for offline verification of old logs."""

    def skip_execution_after_oracle(self, verdict):
        """Whether the task's oracle verdict precludes further execution this round."""
        return False

    def extract_candidate(self, response, default_extractor, multiple=False):
        return default_extractor(response)

    def format_pair(self, x, y):
        return f'{json.dumps(x, ensure_ascii=False)} => {json.dumps(y, ensure_ascii=False)}'

    @staticmethod
    def equal_prediction(predicted, expected):
        """Direct-IO baseline comparison; rule execution uses exact outputs."""
        return isinstance(predicted, str) and predicted.strip() == expected.strip()

    @staticmethod
    def _validate_nonempty(candidate):
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError('Expected a nonempty candidate')

    def validate_candidate(self, candidate, example):
        self._validate_nonempty(candidate)
        self.predict(candidate, example)

    def training_errors(self, candidate, pairs):
        errors = []
        started = time.monotonic()
        self.last_training_details = None
        for index, (x, expected) in enumerate(pairs):
            if self.stage_time_budget is not None and time.monotonic() - started >= self.stage_time_budget:
                self.last_training_details = {'examples_checked': index, 'training_complete': False,
                                              'stop_reason': 'time_budget', 'time_budget_seconds': self.stage_time_budget}
                return None
            try:
                correct = self.predict(candidate, x) == expected
            except TimeoutError as exc:
                if self.resource_timeout_inconclusive:
                    self.last_training_details = {'examples_checked': index, 'training_complete': False,
                                                  'stop_reason': 'resource_limit', 'reason': str(exc)}
                    return None
                correct = False
            except Exception:
                correct = False
            if not correct:
                errors.append((deepcopy(x), deepcopy(expected)))
        return errors

    def initial_examples(self, limit):
        return deepcopy(self.train[:limit])

    def supplemental_examples(self, seen, limit):
        return deepcopy([pair for pair in self.train if pair not in seen][:limit])

    def verify(self, candidate, limit=8, llm_call=None):
        self.last_oracle_details = {'backend': self.oracle_name, 'guarantee': self.oracle_guarantee}
        self.last_oracle_response = None
        try:
            pairs, equivalent = self.counterexamples(candidate, limit, llm_call=llm_call)
            return OracleResult(False if pairs else equivalent, deepcopy(pairs),
                                deepcopy(self.last_oracle_details), self.last_oracle_response)
        except Exception as exc:
            return OracleResult(None, [], deepcopy(self.last_oracle_details), self.last_oracle_response, str(exc))

    def counterexamples(self, candidate, limit=8, llm_call=None):
        if limit < 0:
            raise ValueError('limit must be non-negative')
        if limit == 0:
            return [], None
        if candidate is None:
            return self.train[:limit], None
        return self._counterexamples(candidate, limit, llm_call)

    def _counterexamples(self, candidate, limit, llm_call=None):
        raise NotImplementedError

    def score(self, candidate, limit=32):
        self.last_evaluation_details = None
        examples = self.eval if self.evaluate_all else self.eval[:limit]
        if not examples:
            return None
        correct, checked = 0, 0
        started = time.monotonic()
        for x, y in examples:
            if self.stage_time_budget is not None and time.monotonic() - started >= self.stage_time_budget:
                self.last_evaluation_details = {'test_examples': len(examples), 'examples_checked': checked,
                                                'correct': correct, 'evaluation_complete': False,
                                                'stop_reason': 'time_budget', 'time_budget_seconds': self.stage_time_budget}
                print(f'[{self.kind.upper()} score] incomplete: {checked}/{len(examples)}; score=null', flush=True)
                return None
            try:
                correct += self.predict(candidate, x) == y
            except TimeoutError as exc:
                if self.resource_timeout_inconclusive:
                    self.last_evaluation_details = {'examples_checked': checked, 'evaluation_complete': False,
                                                    'stop_reason': 'resource_limit', 'reason': str(exc)}
                    return None
            except Exception:
                pass
            checked += 1
        self.last_evaluation_details = {'test_examples': len(examples), 'correct': correct,
                                        'sample_accuracy': correct / len(examples),
                                        'all_test_correct': correct == len(examples)}
        self.evaluation_details(correct, len(examples))
        return correct / len(examples)

    def evaluate_candidate(self, candidate, *, llm_call=None, batch_size=16):
        """Score one hypothesis on the complete loaded eval pool, separately from the oracle."""
        accuracy = self.score(candidate, limit=len(self.eval))
        details = dict(self.last_evaluation_details or {})
        details.setdefault('test_examples', len(self.eval))
        details.setdefault('examples_checked', len(self.eval) if accuracy is not None else 0)
        details.setdefault('evaluation_complete', accuracy is not None)
        details['metric'] = 'eval_accuracy'
        return accuracy, details

    def evaluation_details(self, correct, total):
        """Task hook for additional evaluation metrics."""
