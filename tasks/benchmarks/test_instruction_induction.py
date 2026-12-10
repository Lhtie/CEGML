"""Offline checks for per-hypothesis, batched IO-acceptance judging."""
from contextlib import redirect_stderr
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modeling.usage import ModelResponse, token_usage, track_token_usage
from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks import instruction_induction as instruction
from tasks.benchmarks.utils import BenchmarkEpisodeAdapter


def payload(prompt):
    return json.loads(prompt.split('Judge this JSON payload:\n')[-1])


def math_judge(prompt):
    data = payload(prompt)
    judgments = []
    for pair in data['io_pairs']:
        a,b = map(int,pair['input'].split())
        if data['instruction'] == 'Add the two integers.':
            accepts = pair['output'] == str(a+b)
        elif data['instruction'] == 'Return the second integer.':
            accepts = pair['output'] == str(b)
        elif data['instruction'] == 'Return any integer.':
            accepts = pair['output'].isdigit()
        else:
            accepts = False
        judgments.append({'id':pair['id'],'accepts':accepts,'reason':'offline arithmetic check'})
    return json.dumps({'judgments':judgments})


class InstructionEvaluationTests(unittest.TestCase):
    def test_complete_original_eval_inventory(self):
        special = {'cause_and_effect':25,'common_concept':16,'informal_to_formal':15}
        total = 0
        ids = instruction.setting_ids()
        self.assertEqual(len(ids),24)
        for ident in ids:
            task = BenchmarkTask('instruction_induction',ident)
            self.assertEqual(len(task.eval),special.get(ident,100))
            self.assertEqual(task.task_settings['evaluation_policy'],instruction.EVAL_POLICY)
            total += len(task.eval)
        self.assertEqual(total,2156)

    def test_full_eval_default_eight_and_heldout_outputs_passed_to_judge(self):
        task = BenchmarkTask('instruction_induction','sum')
        prompts = []
        def judge(prompt):
            prompts.append(prompt)
            return math_judge(prompt)
        with patch.object(instruction,'reference',side_effect=AssertionError('Eval accessed oracle GT')):
            accuracy,details = task.evaluate_candidate('Add the two integers.',llm_call=judge)
        self.assertEqual(accuracy,1)
        self.assertTrue(details['evaluation_complete'])
        self.assertEqual(details['examples_checked'],100)
        self.assertEqual([len(payload(p)['io_pairs']) for p in prompts],[8]*12+[4])
        pairs = [p for prompt in prompts for p in payload(prompt)['io_pairs']]
        self.assertEqual([(p['input'],p['output']) for p in pairs],task.eval)
        self.assertEqual([p['id'] for p in pairs],list(range(100)))
        for prompt in prompts:
            self.assertEqual(set(payload(prompt)),{'instruction','io_pairs','output_equivalence'})
            self.assertNotIn('human_groundtruth_annotations',prompt)
            self.assertNotIn('induction_reference_examples',prompt)
        self.assertFalse(details['instruction_equivalence_measured'])

    def test_custom_batch_size_and_capped_dataset(self):
        task = BenchmarkTask('instruction_induction','sum',eval_size=17)
        calls = []
        def judge(prompt):
            calls.append(payload(prompt))
            return math_judge(prompt)
        expected = sum(y == x.split()[1] for x,y in task.eval)/17
        accuracy,details = task.evaluate_candidate('Return the second integer.',llm_call=judge,batch_size=3)
        self.assertEqual(accuracy,expected)
        self.assertEqual([len(p['io_pairs']) for p in calls],[3,3,3,3,3,2])
        self.assertEqual(details['batch_size'],3)
        self.assertEqual(task.evaluate_candidate('Return any integer.',llm_call=judge)[0],1)

    def test_parser_wrappers_reordered_ids_and_strict_schema(self):
        data = {'judgments':[{'id':9,'accepts':False},{'id':8,'accepts':True}]}
        text = json.dumps(data)
        for wrapped in (text,'```json\n'+text+'\n```','<ans>'+text+'</ans>',
                        'analysis text assistantfinal'+text):
            result = instruction.parse_evaluation_judgments(wrapped,[8,9])
            self.assertEqual([r['id'] for r in result],[8,9])
        invalid = [None,'','[true,false]',text+' trailing text',
            json.dumps({'judgments':[{'id':8,'accepts':True}]}),
            json.dumps({'judgments':[{'id':8,'accepts':True},{'id':8,'accepts':False}]}),
            json.dumps({'judgments':[{'id':8,'accepts':1},{'id':9,'accepts':False}]}),
            json.dumps({'judgments':[{'id':True,'accepts':True},{'id':9,'accepts':False}]}),
            json.dumps({'judgments':[{'id':8,'accepts':True},{'id':10,'accepts':False}]}),
            instruction.EVAL_ICL]
        for response in invalid:
            with self.subTest(response=str(response)[:80]),self.assertRaises(ValueError):
                instruction.parse_evaluation_judgments(response,[8,9])

    def test_uncertain_invalid_or_failed_judges_never_invent_accuracy(self):
        task = BenchmarkTask('instruction_induction','sum',eval_size=8)
        def uncertain(prompt):
            return json.dumps({'judgments':[{'id':p['id'],'accepts':None if i==0 else True}
                                            for i,p in enumerate(payload(prompt)['io_pairs'])]})
        accuracy,details = task.evaluate_candidate('Ambiguous instruction.',llm_call=uncertain)
        self.assertIsNone(accuracy)
        self.assertFalse(details['evaluation_complete'])
        self.assertEqual(details['uncertain'],1)
        self.assertEqual(details['examples_scored'],7)
        accuracy,details = task.evaluate_candidate('Bad output.',llm_call=lambda _:None)
        self.assertIsNone(accuracy)
        self.assertEqual(details['stop_reason'],'invalid_judge_response')
        def failure(prompt): raise RuntimeError('offline provider failure')
        accuracy,details = task.evaluate_candidate('Failed call.',llm_call=failure)
        self.assertIsNone(accuracy)
        self.assertEqual(details['stop_reason'],'judge_error')
        for size in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                task.evaluate_candidate('Add the two integers.',llm_call=math_judge,batch_size=size)

    def test_each_batch_token_usage_is_recorded_once(self):
        task = BenchmarkTask('instruction_induction','sum',eval_size=17)
        def judge(prompt):
            return ModelResponse(math_judge(prompt),token_usage(10,5,source='offline'))
        with track_token_usage() as usage:
            accuracy,details = task.evaluate_candidate('Add the two integers.',llm_call=judge)
        self.assertEqual(accuracy,1)
        self.assertEqual(usage.log_fields()['TokenUsage']['ModelCalls'],3)
        self.assertEqual(usage.log_fields()['InputTokens'],30)
        self.assertEqual(usage.log_fields()['OutputTokens'],15)
        self.assertEqual(len(details['judge_logs']),3)

    def test_every_batch_hypothesis_scored_and_last_actual_hypothesis_selected(self):
        task = BenchmarkTask('instruction_induction','sum',eval_size=17)
        adapter = BenchmarkEpisodeAdapter(task,SimpleNamespace(),{},math_judge)
        results = adapter.evaluate_generated_hypotheses(['Add the two integers.','Return the second integer.'])
        self.assertEqual(len(results),2)
        self.assertEqual(results[0]['scoreEvalSet'],1)
        expected = sum(y == x.split()[1] for x,y in task.eval)/17
        self.assertEqual(adapter.final_evaluation()['final_accuracy'],expected)
        adapter.evaluate_generated_hypotheses(None)
        self.assertEqual(adapter.final_evaluation()['final_hypothesis'],'Return the second integer.')
        self.assertEqual(adapter.final_evaluation()['evaluated_hypotheses'],2)
        adapter.call_model = lambda _:None
        adapter.evaluate_generated_hypotheses('New unscored instruction.')
        self.assertIsNone(adapter.final_evaluation()['final_accuracy'])

    def test_metric_conventions_and_synthetic_calibration(self):
        self.assertEqual(instruction.evaluation_equivalence('taxonomy_animal')['mode'],'unordered_item_set')
        self.assertEqual(instruction.evaluation_equivalence('orthography_starts_with')['mode'],'unordered_item_set')
        self.assertEqual(instruction.evaluation_equivalence('sum')['mode'],'semantic_validity_under_instruction')
        self.assertIn('independent of benchmark dataset IO',instruction.EVAL_ICL)
        self.assertIn('instruction need not allow ONLY',instruction.EVAL_BASE)

    def test_real_cli_default_and_override_without_model_imports(self):
        import train_icl_gen
        with patch.object(train_icl_gen,'run_benchmark',side_effect=lambda args:args):
            self.assertEqual(train_icl_gen.main(['--task_type','instruction_induction']).eval_batch_size,8)
            self.assertEqual(train_icl_gen.main(['--task_type','instruction_induction','--eval_batch_size','3']).eval_batch_size,3)
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                train_icl_gen.main(['--task_type','instruction_induction','--eval_batch_size','0'])


if __name__ == '__main__':
    unittest.main()
