"""Full fixed eval pools, source retention, labels, split isolation and scoring."""
import ast
from collections import Counter
from copy import deepcopy
import json
import random
import string
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks import cryptography as crypto, list_functions as lf
from tasks.benchmarks.utils import BenchmarkEpisodeAdapter


class ExpandedEvalTests(unittest.TestCase):
    def test_all_hundred_tasks_preserve_ten_and_add_unique_gt_pairs(self):
        raw_crypto = {family:crypto._read_jsonl(crypto.DATA/'raw'/f'{family}.jsonl')
                      for family in crypto.FAMILIES}
        base_list = {r['id']:r for r in lf._build_original_representatives()['settings']}
        for kind,module in (('cryptography',crypto),('list_functions',lf)):
            rows = module.dataset()['settings']
            self.assertEqual(len(rows),50)
            self.assertEqual(Counter(row['level'] for row in rows),dict.fromkeys(range(1,6),10))
            for row in rows:
                with self.subTest(kind=kind,task=row['id']):
                    evaluation = row['eval']
                    self.assertEqual(len(evaluation),1000)
                    keys = [json.dumps(pair['input']) for pair in evaluation]
                    self.assertEqual(len(set(keys)),1000)
                    if kind=='cryptography':
                        original = raw_crypto[row['family']][int(row['id'].split(':')[1])]['test']
                        expected = lambda x: crypto.transform(x,row['family'],row['shift'])
                        self.assertEqual({len(pair['input']) for pair in evaluation},set(range(1,11)))
                        self.assertTrue(set(string.ascii_letters) <= {pair['input'] for pair in evaluation})
                    else:
                        original = (base_list[row['id']]['eval'] if row['level']<=3 else
                                    lf._synthetic_evaluation(tuple(row['composition']),row['function'],
                                      f'{lf.SEED}:list:synthetic_eval:{row["id"]}'))
                        expected = lf._reference(row['function'])[1]
                    self.assertEqual(evaluation[:10],original)
                    for pair in evaluation:
                        self.assertEqual(expected(deepcopy(pair['input'])),pair['output'])

    def test_every_task_excludes_full_eval_for_multiple_train_seeds_and_eval_caps(self):
        state = random.getstate()
        for kind,module in (('cryptography',crypto),('list_functions',lf)):
            for row in module.dataset()['settings']:
                with self.subTest(kind=kind,task=row['id']):
                    full = BenchmarkTask(kind,row['id'],seed=43)
                    self.assertEqual(len(full.train),384)
                    self.assertEqual(len(full.eval),1000)
                    self.assertEqual(full.episode_defaults,{'start_size':8,'ce_start_size':8})
                    self.assertEqual(full.initial_examples(8),full.generate_examples(8))
                    eval_keys = {json.dumps(x) for x,y in full.eval}
                    self.assertEqual(len({json.dumps(x) for x,y in full.train}),384)
                    self.assertFalse(eval_keys & {json.dumps(x) for x,y in full.train})
                    capped = BenchmarkTask(kind,row['id'],seed=44,train_size=32,eval_size=7)
                    self.assertEqual(capped.eval,full.eval[:7])
                    self.assertFalse(eval_keys & {json.dumps(x) for x,y in capped.train})
                    self.assertNotEqual(capped.train,full.train[:32])
                    self.assertEqual(capped.task_settings['n_test_available'],1000)
                    self.assertIn(module.EVAL_PROTOCOL,full.log_suffix)
                    if kind=='cryptography':
                        prefix_letters = {c.lower() for x,y in full.train[:8] for c in x}
                        all_letters = {c.lower() for x,y in full.train for c in x}
                        self.assertEqual(len(prefix_letters),row['covered_letters'])
                        self.assertEqual(prefix_letters,all_letters)
        self.assertEqual(random.getstate(),state)

    def test_score_evaluates_last_pair_and_last_hypothesis_uses_1000_pairs(self):
        for kind,ident in (('cryptography','atbash:0'),('list_functions','c102')):
            task = BenchmarkTask(kind,ident,train_size=8)
            last = json.dumps(task.eval[-1][0])
            lookup = {json.dumps(x):deepcopy(y) for x,y in task.eval}
            def predict(candidate,x):
                y = deepcopy(lookup[json.dumps(x)])
                if candidate=='wrong_last' and json.dumps(x)==last:
                    return y+'!' if kind=='cryptography' else y+[987654321]
                return y
            with patch.object(task,'predict',side_effect=predict):
                self.assertEqual(task.score('wrong_last'),.999)
                adapter = BenchmarkEpisodeAdapter(task,SimpleNamespace(),{},lambda _:None)
                adapter.evaluate_generated_hypotheses('correct')
                self.assertEqual(adapter.final_evaluation()['final_accuracy'],1)
                adapter.evaluate_generated_hypotheses('wrong_last')
                adapter.evaluate_generated_hypotheses(None)
                self.assertEqual(adapter.final_evaluation()['final_accuracy'],.999)
                self.assertEqual(adapter.final_evaluation()['final_hypothesis'],'wrong_last')

    def test_actual_python_and_legacy_execution_use_full_eval(self):
        legacy = BenchmarkTask('cryptography','atbash:0',train_size=8,crypto_setting='legacy')
        self.assertEqual(legacy.evaluate_candidate('{"cipher":"atbash"}')[0],1)
        self.assertLess(legacy.evaluate_candidate('{"cipher":"caesar","shift":1}')[0],1)
        task = BenchmarkTask('list_functions','c227',train_size=8)
        tree = ast.parse(task.reference_source);tree.body[0].name='fn'
        self.assertEqual(task.evaluate_candidate(ast.unparse(tree))[0],1)

    def test_crypto_exclusions_can_replace_a_blocked_coverage_prefix(self):
        seed='explicit_blocked_prefix'
        kwargs = dict(family='atbash',covered_letters=1,seed=seed)
        prefix = crypto.generate_training_io(8,**kwargs)
        blocked = [pair['input'] for pair in prefix]
        generated = crypto.generate_training_io(384,exclude=blocked,**kwargs)
        self.assertFalse(set(blocked) & {pair['input'] for pair in generated})
        self.assertEqual(len({c.lower() for pair in generated for c in pair['input']}),1)


if __name__=='__main__':
    unittest.main()
