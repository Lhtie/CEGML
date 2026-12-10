"""Offline checks for compositional GTs, tier boundaries and fixed eval datasets."""
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
import random
import unittest
from unittest.mock import patch

from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks import list_functions as lf


class ListFunctionsExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = lf.dataset()['settings']
        cls.synthetic = [row for row in cls.rows if row['level'] > 3]
        cls.originals = {}
        for row in lf.source_dataset():
            namespace = {};exec(row['function'], namespace)
            cls.originals[row['id']] = namespace[row['id']]

    def compose_independently(self, stages, x):
        result = deepcopy(x)
        for ident in stages:
            result = self.originals[ident](result)
        return result

    def test_inventory_preserves_original_thirty_and_extends_score_ranges(self):
        self.assertEqual(Counter(row['level'] for row in self.rows), dict.fromkeys(range(1, 6), 10))
        archived = json.loads((lf.DATA/'representative_30.json').read_text())
        for row,original in zip(self.rows[:30],archived['settings']):
            for key,value in original.items():
                self.assertEqual(row[key][:10] if key=='eval' else row[key],value)
        self.assertEqual(lf._build_original_representatives(), archived)
        self.assertEqual(lf.build_representatives(), lf.dataset())
        for row in self.synthetic:
            actual = lf.ast_features(row['function'])
            self.assertEqual(actual, row['ast_features'])
            low, high = lf.EXTENSION_SCORE_BANDS[row['level']]
            self.assertTrue(low <= actual['score'] <= high)
            self.assertEqual(len(row['composition']), row['level'] - 2)
            tree = ast.parse(row['function'])
            self.assertEqual([n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)], ['fn'])
        self.assertLess(max(r['ast_features']['score'] for r in self.rows[:30]),
                        min(r['ast_features']['score'] for r in self.synthetic if r['level'] == 4))
        self.assertLess(max(r['ast_features']['score'] for r in self.synthetic if r['level'] == 4),
                        min(r['ast_features']['score'] for r in self.synthetic if r['level'] == 5))

    def test_exported_train_and_eval_labels_match_original_rule_composition(self):
        manifest = json.loads((lf.GENERATED/'manifest.json').read_text())
        self.assertEqual(len(manifest['settings']), 20)
        for entry in manifest['settings']:
            with self.subTest(task=entry['id']):
                path = lf.GENERATED/entry['file']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry['sha256'])
                data = json.loads(path.read_text())
                task = BenchmarkTask('list_functions', entry['id'])
                self.assertEqual(len(data['train']), 384)
                self.assertEqual(len(data['eval']), 1000)
                self.assertEqual(task.train, [(p['input'], p['output']) for p in data['train']])
                self.assertEqual(task.eval, [(p['input'], p['output']) for p in data['eval']])
                train_keys = {tuple(x) for x, _ in task.train}
                eval_keys = {tuple(x) for x, _ in task.eval}
                self.assertEqual(len(train_keys), 384)
                self.assertEqual(len(eval_keys), 1000)
                self.assertFalse(train_keys & eval_keys)
                stages = data['composition']
                for index in range(len(stages)):
                    ablated = stages[:index] + stages[index+1:]
                    self.assertTrue(any(self.compose_independently(ablated, x) != y
                                        for x, y in task.eval), (entry['id'], index))
                for x, y in task.train + task.eval:
                    original = deepcopy(x)
                    expected = self.compose_independently(data['composition'], x)
                    self.assertEqual(y, expected)
                    self.assertEqual(task.reference_output(x), expected)
                    self.assertEqual(x, original)
                self.assertEqual(task.evaluate_candidate(data['function'])[0], 1.0)
                self.assertEqual(task.evaluate_candidate('def fn(x):\n    return [-1]')[0], 0.0)

    def test_new_tasks_are_distinct_and_each_stage_changes_the_rule(self):
        rng = random.Random(90210)
        inputs = [[rng.randrange(1000) for _ in range(rng.randrange(3, 11))] for _ in range(96)]
        inputs += [[0]*5, [1]*4, [7, 2, 7, 9, 0, 2], [99, 0, 99], list(range(10))]
        signatures = set()
        for row in self.synthetic:
            stages = row['composition']
            signature = tuple(tuple(self.compose_independently(stages, x)) for x in inputs)
            self.assertNotIn(signature, signatures, row['id'])
            signatures.add(signature)
            self.assertGreater(len(set(signature)), 20, row['id'])
            for index in range(len(stages)):
                ablated = stages[:index] + stages[index+1:]
                other = tuple(tuple(self.compose_independently(ablated, x)) for x in inputs)
                self.assertNotEqual(signature, other, (row['id'], index))
            # High-scoring syntax must not simply duplicate any single source rule.
            for ident, reference in self.originals.items():
                for x, expected in zip(inputs, signature):
                    try:
                        actual = reference(deepcopy(x))
                    except Exception:
                        break
                    if actual != list(expected):
                        break
                else:
                    self.fail(f'{row["id"]} duplicates source rule {ident} on all probes')

    def test_training_prefix_seed_and_fixed_eval(self):
        state = random.getstate()
        for row in self.synthetic:
            ident = row['id']
            a = lf.generate_dataset(ident, train_size=8)
            b = lf.generate_dataset(ident, train_size=32)
            c = lf.generate_dataset(ident, seed=44, train_size=32, eval_size=3)
            self.assertEqual(a['train'], b['train'][:8])
            self.assertNotEqual(b['train'], c['train'])
            self.assertEqual(a['eval'], b['eval'])
            self.assertEqual(a['eval'][:3], c['eval'])
            # Even a capped evaluation excludes the full fixed eval from training.
            self.assertFalse({tuple(p['input']) for p in c['train']} &
                             {tuple(p['input']) for p in a['eval']})
            task = BenchmarkTask('list_functions', ident, train_size=8)
            self.assertEqual(task.episode_defaults, {'start_size': 8, 'ce_start_size': 8})
            self.assertEqual(task.initial_examples(8), task.train)
            self.assertEqual(task.task_settings['Difficulty']['levels'], 5)
            self.assertEqual(task.task_settings['evaluation_source'], 'synthetic_10_plus_fixed_GT_generated_990')
        self.assertEqual(random.getstate(), state)

    def test_new_compositions_use_existing_concrete_ce_flow(self):
        # cvc5 is optional locally; exercise the real concrete search and replay,
        # substituting only the solver's selection of known disagreement indices.
        for row in self.synthetic:
            task = BenchmarkTask('list_functions', row['id'], train_size=8)
            with patch.object(lf, '_smt_choice', side_effect=lambda indices, count: indices[:count]):
                accepted = task.verify(task.reference_source, limit=8)
                self.assertIs(accepted.equivalent, True)
                wrong = 'def fn(x):\n    return [-1]'
                rejected = task.verify(wrong, limit=8)
            self.assertIs(rejected.equivalent, False)
            self.assertEqual(len(rejected.counterexamples), 8)
            self.assertEqual(rejected.details['symbolic_status'], 'unsupported')
            for x, y in rejected.counterexamples:
                self.assertNotIn(tuple(x), {tuple(v) for v, _ in task.eval})
                self.assertEqual(task.reference_output(x), y)
                self.assertNotEqual(task.predict(wrong, x), y)


if __name__ == '__main__':
    unittest.main()
