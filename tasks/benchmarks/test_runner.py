"""Run the actual benchmark entry point with deterministic offline model responses."""
from contextlib import redirect_stdout
import inspect
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import train_icl_gen
from scheduling import geometric_sizes
from tasks.benchmarks import BenchmarkTask,OracleResult
from tasks.benchmarks import cryptography,ilp,scan
from tasks.benchmarks.test_instruction_induction import math_judge,payload
from tasks.benchmarks.utils import run_icl


CASES = (('cryptography','caesar:0'),('list_functions','c102'),
         ('scan','rules_k4_rep01'),('ilp','connectedness'),('instruction_induction','sum'))


def args_for(kind,ident,out,ce=False):
    return SimpleNamespace(task_type=kind,benchmark_id=ident,seed=43,eval_size=17,
        tot_train_size=24,start_size=3,scale_factor=2.,rounds=3,ce_epochs=None,
        retries=1,rerun=1,use_ce=ce,use_reg=False,mkey='offline',outdir=out,
        eval_batch_size=8,ce_start_size=8,ce_batch_size=8,reasoning_mode='agentic_reflection',
        candidate_repair_count=3,ce_clustered=False,ce_generation_mode='dfs',temp=0.)


def hypotheses(kind,ident):
    if kind=='cryptography':
        row=cryptography.setting(ident)
        alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        out=cryptography.transform(alphabet,row['family'],row['shift'])
        return f'def fn(x):\n    return x.translate(str.maketrans({alphabet!r},{out!r}))','def fn(x):\n    return ""'
    if kind=='list_functions':return 'def fn(x):\n    return x','def fn(x):\n    return []'
    if kind=='scan':return inspect.getsource(scan._translate)+'\ndef transform(x):\n    return " ".join(_translate(x))','def transform(x):\n    return ""'
    if kind=='ilp':return ilp.reference_program(ident),'target(X,Y) :- false.'
    return 'Add the two integers.','Return the second integer.'


class ActualBenchmarkRunnerTests(unittest.TestCase):
    def test_real_entrypoint_modules_and_help_do_not_require_regex_or_model_imports(self):
        root=Path(__file__).resolve().parents[2]
        code="import sys,train_icl_gen,train_icl; assert not any(n in sys.modules for n in ('torch','pynini','pyformlang','modeling.llm'))"
        subprocess.run([sys.executable,'-c',code],cwd=root,check=True,capture_output=True)
        for name in ('train_icl.py','train_icl_gen.py'):
            result=subprocess.run([sys.executable,name,'--help'],cwd=root,check=True,capture_output=True,text=True)
            self.assertIn('--benchmark_id',result.stdout)

    def test_rounding_cannot_stall_and_invalid_growth_is_rejected(self):
        self.assertEqual(geometric_sizes(12,3,2),[3,6,12])
        self.assertEqual(geometric_sizes(8,3,1.1),[3,4,5,6,7,8])
        for factor in (0,1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):geometric_sizes(12,3,factor)
        with self.assertRaises(ValueError):geometric_sizes(12,0,2)

    def test_actual_std_ce_runner_scores_every_hyp_and_uses_last_nonempty_result(self):
        for kind,ident in CASES:
            for ce in (False,True):
                with self.subTest(kind=kind,ce=ce),TemporaryDirectory() as out:
                    args=args_for(kind,ident,out,ce)
                    constructed=[]
                    def factory(*a,**kw):
                        task=BenchmarkTask(*a,**kw)
                        task.verify=lambda candidate,limit=8,llm_call=None:OracleResult(None,[],{'status':'offline_uncertain'})
                        constructed.append(task)
                        return task
                    correct,wrong=hypotheses(kind,ident)
                    responses=iter([f'<ans>{correct}</ans>',f'<ans>{wrong}</ans>','No hypothesis'])
                    judge_batches=[]
                    def response(prompt):
                        if prompt.startswith('You are the IO-pair acceptance judge'):
                            judge_batches.append(len(payload(prompt)['io_pairs']))
                            return math_judge(prompt)
                        return next(responses)
                    with patch.object(train_icl_gen,'BenchmarkTask',side_effect=factory),redirect_stdout(StringIO()):
                        result=train_icl_gen.run_benchmark(args,response_fn=response)
                    task=constructed[0]
                    expected=(sum(y==x.split()[1] for x,y in task.eval)/17 if kind=='instruction_induction'
                              else sum(not y for x,y in task.eval)/17 if kind=='ilp' else 0.)
                    final=result['summary']['run-0']
                    self.assertEqual(final['final_hypothesis'],wrong)
                    self.assertEqual(final['final_accuracy'],expected)
                    self.assertEqual(final['evaluated_hypotheses'],2)
                    epochs=result['runs'][0]
                    self.assertEqual([e['scoreEvalSet'] for e in epochs],[1.,expected,None])
                    self.assertEqual(epochs[-1]['FinalAccuracy'],expected)
                    self.assertEqual(epochs[0]['NumTrainingSamples'],8 if ce or kind!='instruction_induction' else 3)
                    if ce:
                        ordered=list(task.train)
                        if getattr(task,'shuffle_training',True):random.Random(43).shuffle(ordered)
                        self.assertEqual(epochs[0]['Counterexamples'],ordered[:8])
                        self.assertTrue(all(len(e['Counterexamples'])<=8 for e in epochs))
                    if kind=='instruction_induction':self.assertEqual(judge_batches,[8,8,1]*2)
                    saved=json.loads(next(Path(out).rglob('*.json')).read_text())
                    self.assertEqual(saved['summary']['run-0']['final_accuracy'],expected)

    def test_actual_direct_io_ce_always_starts_with_eight_seeded_examples(self):
        for kind,ident in CASES:
            with self.subTest(kind=kind),TemporaryDirectory() as out:
                args=args_for(kind,ident,out,True);args.rounds=1
                task=BenchmarkTask(kind,ident,seed=43,train_size=24,eval_size=17)
                truth={json.dumps(x,sort_keys=True):y for x,y in task.eval}
                def respond(prompt):
                    queries=prompt.split('Inputs (one JSON value per line):\n')[-1].splitlines()
                    return '<ans>'+json.dumps([truth[json.dumps(json.loads(x),sort_keys=True)] for x in queries])+'</ans>'
                with redirect_stdout(StringIO()):result=run_icl(args,response_fn=respond)
                self.assertEqual(result['epochs'][0]['NumTrainingSamples'],8)
                self.assertEqual(result['epochs'][0]['Accuracy'],1.)


if __name__=='__main__':unittest.main()
