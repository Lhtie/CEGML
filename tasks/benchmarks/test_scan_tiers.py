"""Ascending SCAN tiers, regenerated partial-rule splits and runner checks."""
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import inspect
from io import StringIO
import json
import random
from types import SimpleNamespace
import unittest

from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks import scan
from tasks.benchmarks.utils import BenchmarkEpisodeAdapter


REFERENCE = inspect.getsource(scan._translate) + '''
def transform(x):
    return ' '.join(_translate(x))
'''


class ScanAscendingTierTests(unittest.TestCase):
    def test_v1_inventory_has_ascending_rule_counts_and_nested_tasks(self):
        data = scan.dataset()
        self.assertEqual(len(set(scan.setting_ids())),50)
        self.assertEqual(data['protocol'],'scan_partial_rule_tasks_50_v1')
        self.assertEqual(data['training_protocol'],'scan_partial_rules_io_v1')
        self.assertEqual(data['split_protocol'],'scan_partial_rules_80_20_v1')
        self.assertEqual(Counter(row['level'] for row in data['settings']),dict.fromkeys(range(1,6),10))
        expected = ({4:10},{5:5,6:5},{7:10},{8:5,9:5},{10:10})
        for level,counts in enumerate(expected,1):
            self.assertEqual(Counter(row['rule_count'] for row in data['settings'] if row['level']==level),counts)
        for row in data['settings']:
            self.assertEqual(row['id'],f'rules_k{row["rule_count"]}_rep{row["replicate"]:02d}')
            config = scan.rule_configuration(row['level'],row['replicate'])
            for key,value in config.items():
                self.assertEqual(row[key],value,(row['id'],key))
        for replicate in range(1,11):
            configs = [scan.rule_configuration(level,replicate) for level in range(1,6)]
            for left,right in zip(configs,configs[1:]):
                self.assertLess(set(left['allowed_rules']),set(right['allowed_rules']))
        self.assertEqual(scan.build_representatives(),data)

    def test_all_grammar_labels_match_official_data(self):
        self.assertEqual(len(scan.grammar_commands()),20910)
        self.assertEqual(scan.generated_outputs(),dict(scan.source_examples()))

    def test_fifty_exported_datasets_have_disjoint_complete_partitions(self):
        manifest = json.loads((scan.GENERATED/'manifest.json').read_text())
        self.assertEqual(len(manifest['settings']),50)
        state = random.getstate()
        for entry in manifest['settings']:
            with self.subTest(task=entry['id']):
                path = scan.GENERATED/entry['file']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),entry['sha256'])
                data = json.loads(path.read_text())
                level,replicate = data['level'],data['replicate']
                mask = data['rule_configuration']['rule_mask']
                train = scan.generate_io(None,level=level,replicate=replicate)
                evaluation = scan.generate_io(None,level=level,replicate=replicate,split='eval')
                domain = {x for x,_,_ in scan.task_domain(mask)}
                trkeys,evkeys = ({row['input'] for row in pairs} for pairs in (train,evaluation))
                self.assertFalse(trkeys & evkeys)
                self.assertEqual(trkeys | evkeys,domain)
                self.assertEqual(len(trkeys),len(domain)*4//5)
                self.assertEqual(len(evkeys),len(domain)-len(trkeys))
                self.assertEqual(data['train'],train[:384])
                self.assertEqual(data['eval'],evaluation)
                self.assertEqual(len(data['train']),384)
                pools = scan._split_pools(mask,replicate)
                for name,pool in zip(('train','eval'),pools):
                    digest = hashlib.sha256(json.dumps([x for x,_,_ in pool]).encode()).hexdigest()
                    self.assertEqual(digest,data['partition_sha256'][name])
                for pairs in (data['train'],evaluation):
                    coverage = scan.coverage_details(row['input'] for row in pairs[:8])
                    self.assertEqual(set(coverage['observed_rules']),set(data['rule_configuration']['allowed_rules']))
                    self.assertEqual(set(coverage['observed_lexical_actions']),set(scan.LEXICAL_ACTIONS))
                    for row in pairs:
                        self.assertLessEqual(scan.composition_rules(row['input']),
                                             set(data['rule_configuration']['allowed_rules']))
                        self.assertEqual(row['output'],scan.generated_outputs()[row['input']])
        self.assertEqual(random.getstate(),state)

    def test_generation_prefix_seed_eval_cap_and_task_metadata(self):
        for row in scan.dataset()['settings']:
            task = BenchmarkTask('scan',row['id'])
            self.assertEqual(len(task.train),384)
            self.assertEqual(len(task.eval),row['eval_entries'])
            self.assertEqual(task.generate_examples(8),task.train[:8])
            self.assertEqual(task.task_settings['Difficulty']['level'],row['level'])
            self.assertEqual(task.task_settings['Difficulty']['features']['rule_count'],row['rule_count'])
            self.assertEqual(task.episode_defaults,{'start_size':8,'ce_start_size':8})
            self.assertIn(scan.TRAINING_PROTOCOL,task.log_suffix)
            other = BenchmarkTask('scan',row['id'],seed=44,train_size=32,eval_size=7)
            self.assertEqual(other.eval,task.eval[:7])
            self.assertNotEqual(other.train,task.train[:32])
            full_eval = {x for x,_ in task.eval}
            self.assertFalse(full_eval & {x for x,_ in other.train})
            with self.assertRaises(ValueError):
                task.generate_examples(row['unique_training_capacity']+1)

    def test_oracle_uses_partial_domain_and_last_actual_hypothesis_is_scored(self):
        task = BenchmarkTask('scan','rules_k4_rep01',train_size=8)
        outside = next(x for x in scan.grammar_commands()
                       if not scan.composition_rules(x)<=set(task.rule_configuration['allowed_rules']))
        partial = inspect.getsource(scan._translate) + f'''
def transform(x):
    if x == {outside!r}:
        return 'outside task'
    return ' '.join(_translate(x))
'''
        with redirect_stdout(StringIO()):
            accepted = task.verify(partial)
            self.assertIs(accepted.equivalent,True)
            self.assertEqual(accepted.details['domain_size'],len(task.all_examples))
            wrong = 'def transform(x):\n    return ""'
            rejected = task.verify(wrong,limit=8)
            self.assertIs(rejected.equivalent,False)
            self.assertEqual(len(rejected.counterexamples),8)
            for x,y in rejected.counterexamples:
                self.assertLessEqual(scan.composition_rules(x),set(task.rule_configuration['allowed_rules']))
                self.assertEqual(scan.reference_output(x),y)
            adapter = BenchmarkEpisodeAdapter(task,SimpleNamespace(),{},lambda _:None)
            adapter.evaluate_generated_hypotheses(REFERENCE)
            self.assertEqual(adapter.final_evaluation()['final_accuracy'],1)
            adapter.evaluate_generated_hypotheses(wrong)
            adapter.evaluate_generated_hypotheses(None)
            self.assertEqual(adapter.final_evaluation()['final_hypothesis'],wrong)
            self.assertEqual(adapter.final_evaluation()['final_accuracy'],0)


if __name__=='__main__':
    unittest.main()
