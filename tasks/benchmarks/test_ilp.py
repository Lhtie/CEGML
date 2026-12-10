"""Offline GT, generation, structural-tier and runner checks for all ILP tasks."""
import hashlib
import json
import random
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tasks.benchmarks import BenchmarkTask, OracleResult
from tasks.benchmarks import ilp
from tasks.benchmarks.utils import BenchmarkEpisodeAdapter


def serialized_background(context):
    return tuple((p,tuple(tuple(row) for row in rows))
                 for p,rows in sorted(context['background'].items()))


class ILPGenerationTests(unittest.TestCase):
    def test_structural_scores_and_all_nineteen_tiers(self):
        expected = {'has_father':1,'predecessor':1,'undirected_edge':2,
            'less_than':3,'connectedness':3,'member':3,'adj_to_red':4,'two_children':4,
            'son':4,'grandparent':4,'grandparent_nlm':4,'graph_coloring':4,'cyclic':4,
            'relatedness':4,'even_succ':5,'even_odd':5,'buzz':5,'length':5,'fizz':7}
        self.assertEqual(set(expected),set(ilp.NATIVE_SPECS))
        self.assertEqual(set(ilp.setting_ids()),set(expected)|set(ilp.SYNTHETIC_SPECS))
        self.assertEqual([len(tier) for tier in ilp.DIFFICULTY_TIERS],[6,8,5,10,10])
        for ident,score in expected.items():
            self.assertEqual(ilp.structural_difficulty(ident)['body_atoms'],score)

    def test_new_gt_algorithms_reproduce_all_archived_labels(self):
        for ident in ilp.NATIVE_SPECS:
            archive = json.loads((ilp.DATA/(ident+'.json')).read_text())
            for split in ('train','eval'):
                context = archive['scaleup'][split]
                truth = ilp.ground_truth(ident,context)
                for row in context['examples']:
                    args = tuple(map(int,row['input']['atom'][7:-1].split(',')))
                    self.assertEqual(row['output'],args in truth,(ident,split,args))

    def test_all_tasks_random_backgrounds_match_reference_execution(self):
        state = random.getstate()
        for seed in (43,44):
            for ident in ilp.SPECS:
                with self.subTest(task=ident,seed=seed):
                    context = ilp.generate_context(ident,12,seed=seed)
                    truth = ilp.ground_truth(ident,context)
                    self.assertGreater(len(truth),0)
                    self.assertLess(len(truth),12**ilp.SPECS[ident][1])
                    actual = ilp.infer(ilp.reference_program(ident),12,None,
                                       serialized_background(context),ilp.SPECS[ident][1])
                    expected = {args[0] for args in truth} if ilp.SPECS[ident][1] == 1 else truth
                    self.assertEqual(actual,expected)
        self.assertEqual(random.getstate(),state)

    def test_exported_full_size_datasets_match_gt_and_reference_execution(self):
        manifest = json.loads((ilp.GENERATED/'manifest.json').read_text())
        self.assertEqual(manifest['tiers'],{'L1':6,'L2':8,'L3':5,'L4':10,'L5':10})
        self.assertEqual(len(manifest['settings']),39)
        for row in manifest['settings']:
            ident = row['id']
            with self.subTest(task=ident):
                path = ilp.GENERATED/row['file']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row['sha256'])
                self.assertEqual(hashlib.sha256(ilp._source_path(ident).read_bytes()).hexdigest(),row['eval_source_sha256'])
                if ident in ilp.NATIVE_SPECS:
                    self.assertEqual(row['eval_source_sha256'],row['original_sha256'])
                data = json.loads(path.read_text())
                train,ev = data['train'],data['eval']
                original_eval = json.loads(ilp._source_path(ident).read_text())['scaleup']['eval']
                self.assertEqual(ev,original_eval)
                self.assertEqual(data['evaluation_source'],'synthetic_fixed_GT_eval'
                                 if ident in ilp.SYNTHETIC_SPECS else 'original_dataset_scaleup_eval')
                self.assertEqual(len(train['examples']),384)
                self.assertEqual(len(ev['examples']),512 if ilp.SPECS[ident][1] == 1 else 576)
                train_keys = {json.dumps(r['input'],sort_keys=True) for r in train['examples']}
                eval_keys = {json.dumps(r['input'],sort_keys=True) for r in ev['examples']}
                self.assertEqual(len(train_keys),384)
                self.assertEqual(len(eval_keys),len(ev['examples']))
                self.assertFalse(train_keys & eval_keys)
                self.assertEqual({r['output'] for r in train['examples'][:8]},{True,False})
                for ctx in (train,ev):
                    truth = ilp.ground_truth(ident,ctx)
                    actual = ilp.infer(ilp.reference_program(ident),ctx['num_constants'],None,
                                       serialized_background(ctx),ilp.SPECS[ident][1])
                    expected = {a[0] for a in truth} if ilp.SPECS[ident][1] == 1 else truth
                    self.assertEqual(actual,expected)

    def test_prefix_seed_independence_capacity_and_no_optional_generator_deps(self):
        with patch.object(ilp,'author_split',side_effect=AssertionError('runtime imported legacy generator')):
            a = ilp.generate_dataset('member',seed=43,train_size=8)
            b = ilp.generate_dataset('member',seed=43,train_size=384)
            c = ilp.generate_dataset('member',seed=44,train_size=40)
        self.assertEqual(a['train']['examples'],b['train']['examples'][:8])
        self.assertEqual(a['eval'],b['eval'])
        self.assertEqual(a['eval'],c['eval'])
        self.assertEqual(a['eval'],json.loads((ilp.DATA/'member.json').read_text())['scaleup']['eval'])
        self.assertNotEqual(a['train']['background'],c['train']['background'])
        ctx = b['train']
        self.assertEqual(len(ilp.generate_io('member',None,context=ctx)),400)
        self.assertEqual(ilp.generate_io('member',0,context=ctx),[])
        for count in (-1,True,2.5,401):
            with self.assertRaises(ValueError):
                ilp.generate_io('member',count,context=ctx)
        for options in ({'train_size':True},{'train_size':'8'},{'eval_size':True},{'train_size':401}):
            with self.assertRaises(ValueError):
                ilp.generate_dataset('member',**options)
        with self.assertRaises(ValueError):
            ilp.generate_context('member',7)


class ILPRunnerTests(unittest.TestCase):
    def test_task_defaults_generated_prefix_and_last_actual_hypothesis_eval(self):
        task = BenchmarkTask('ilp','connectedness',train_size=40)
        self.assertEqual(task.episode_defaults,{'start_size':8,'ce_start_size':8})
        self.assertTrue(task.icl_ce_seed_examples)
        self.assertEqual(task.train[:8],task.generate_examples(8))
        self.assertEqual(task.eval,task.generate_evaluation())
        self.assertEqual(len(task.ilp.oracle_train),400)
        self.assertEqual(len(task.ilp.oracle_eval),576)
        self.assertEqual(task.task_settings['Difficulty']['features']['body_atoms'],3)
        adapter = BenchmarkEpisodeAdapter(task,SimpleNamespace(),{},lambda _:None)
        adapter.evaluate_generated_hypotheses(ilp.reference_program('connectedness'))
        self.assertEqual(adapter.final_evaluation()['final_accuracy'],1)
        wrong = 'target(X,Y) :- true.'
        adapter.evaluate_generated_hypotheses(wrong)
        adapter.evaluate_generated_hypotheses(None)
        result = adapter.final_evaluation()
        self.assertEqual(result['final_hypothesis'],wrong)
        self.assertEqual(result['final_accuracy'],sum(y for x,y in task.eval)/len(task.eval))
        self.assertEqual(result['evaluated_hypotheses'],2)

    def test_log_reconstruction_uses_logged_seed_and_preserves_legacy_graphs(self):
        from benchmarks.backfill_oracles import _task
        original = BenchmarkTask('ilp','member',seed=44,train_size=8,eval_size=7)
        reconstructed = _task('ilp','member',987,ilp_settings=original.task_settings)
        self.assertEqual(original.ilp.backgrounds,reconstructed.ilp.backgrounds)
        self.assertEqual(original.train,reconstructed.train)
        self.assertEqual(original.eval,reconstructed.eval)
        legacy = _task('ilp','member',987)
        old = json.loads((ilp.DATA/'member.json').read_text())['scaleup']
        self.assertEqual(legacy.train,[(r['input'],r['output']) for r in old['train']['examples']])
        self.assertNotIn('training_protocol',legacy.task_settings)
        previous = ilp.ILPProblem('member',seed=44,train_size=8,eval_size=7,legacy_generated=True)
        old_generated = _task('ilp','member',987,ilp_settings=previous.settings)
        self.assertEqual(old_generated.ilp.backgrounds,previous.backgrounds)
        self.assertEqual(old_generated.eval,previous.eval)
        self.assertEqual(old_generated.task_settings['training_protocol'],ilp.LEGACY_GENERATION_PROTOCOL)

    def test_original_eval_order_background_and_oracle_survive_eval_cap(self):
        task = BenchmarkTask('ilp','member',seed=44,train_size=8,eval_size=7)
        original = json.loads((ilp.DATA/'member.json').read_text())['scaleup']['eval']
        pairs = [(r['input'],r['output']) for r in original['examples']]
        self.assertEqual(task.eval,pairs[:7])
        self.assertEqual(task.generate_evaluation(),pairs)
        self.assertEqual(task.ilp.oracle_eval,pairs)
        self.assertEqual(task.ilp.backgrounds[24],serialized_background(original))
        with patch.object(ilp,'generate_context',wraps=ilp.generate_context) as generate:
            ilp.generate_dataset('member',seed=44,train_size=8)
        self.assertEqual(generate.call_count,1)
        self.assertEqual(generate.call_args.args,('member',20))

    def test_backfill_uses_distinct_run_contexts_and_separates_its_cache(self):
        from benchmarks.backfill_oracles import main
        tasks = [BenchmarkTask('ilp','connectedness',seed=seed,train_size=8,eval_size=7)
                 for seed in (43,44)]
        seen = []
        def verify(task,candidate,limit=8,llm_call=None):
            seen.append(task.task_settings['context_sha256'])
            pair = next((x,y) for x,y in task.ilp.oracle_train if y is False)
            return OracleResult(False,[pair],{'context_sha256':task.task_settings['context_sha256']})
        with TemporaryDirectory() as out:
            path = Path(out)/'icl_gen_ilp/model=offline/std/reg/connectedness.json'
            path.parent.mkdir(parents=True)
            data = {'task_type':'ilp','benchmark_id':'connectedness',
                    'TaskSettings':tasks[-1].task_settings,
                    'RunTaskSettings':{f'run-{i}':t.task_settings for i,t in enumerate(tasks)},
                    'runs':[[{'Prediction':'target(X,Y) :- true.','epoch':0}] for _ in tasks]}
            path.write_text(json.dumps(data))
            with patch.object(ilp.ILPTask,'verify',verify),redirect_stdout(StringIO()):
                self.assertEqual(main(['--logdir',out,'--seed','987']),0)
            updated = json.loads(path.read_text())
            hashes = [run[0]['OracleDetails']['context_sha256'] for run in updated['runs']]
        expected = [t.task_settings['context_sha256'] for t in tasks]
        self.assertEqual(seen,expected)
        self.assertEqual(hashes,expected)
        self.assertNotEqual(*hashes)

    def test_oracle_checks_unsampled_atoms_and_replays_gt_counterexamples(self):
        # Exercise the real search boundary with a Boolean test double. This
        # checks query coverage/replay; it is not certification of the cvc5 backend.
        problem = ilp.ILPProblem('connectedness',train_size=8,eval_size=7)
        calls = []
        class Sat:
            def isSat(self): return True
            def isUnsat(self): return False
        class Value:
            def __init__(self,value): self.value=value
            def getBooleanValue(self): return self.value
        class Solver:
            def __init__(self,*args): pass
            def setLogic(self,*args): pass
            def setOption(self,*args): pass
            def assertFormula(self,*args): pass
            def mkBoolean(self,value): return value
            def mkTerm(self,kind,*args): return not args[0] if kind == 'not' else any(args)
            def checkSat(self): return Sat()
            def getValue(self,value): return Value(value)
        def ground(source,n,background,arity,budget,roots):
            calls.append((n,len(roots)))
            return {}
        with patch.object(ilp,'_load_cvc5'),patch.object(ilp,'cvc5',SimpleNamespace(Solver=Solver)), \
             patch.object(ilp,'K',SimpleNamespace(NOT='not',OR='or')), \
             patch.object(ilp,'ground',side_effect=ground),patch.object(ilp,'encode',return_value={}):
            witnesses,verdict,details = ilp.search('target(X,Y) :- false.',problem,limit=2)
        self.assertEqual(calls,[(20,400),(24,576)])
        self.assertFalse(verdict)
        self.assertEqual(len(witnesses),2)
        for x,y in witnesses:
            self.assertTrue(y)
            self.assertEqual(problem.reference_output(x),y)


if __name__ == '__main__':
    unittest.main()
