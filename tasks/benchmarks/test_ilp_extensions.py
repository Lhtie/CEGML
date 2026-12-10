"""Synthetic ILP tiers: independent GT, grounding, held-out eval and replay."""
from collections import Counter
import random
from types import SimpleNamespace
import unittest

from tasks.benchmarks import BenchmarkTask
from tasks.benchmarks import ilp
from tasks.benchmarks.test_ilp import serialized_background
from tasks.benchmarks.utils import BenchmarkEpisodeAdapter


class ILPExtensionTests(unittest.TestCase):
    def test_twenty_tasks_scores_domains_and_no_unused_rules(self):
        self.assertEqual(len(ilp.SYNTHETIC_SPECS),20)
        self.assertEqual(Counter(s['level'] for s in ilp.SYNTHETIC_SPECS.values()),{4:10,5:10})
        for level in (4,5):
            self.assertEqual({s['domain'] for s in ilp.SYNTHETIC_SPECS.values() if s['level']==level},
                             {'numeric','graph','family','list'})
        for ident,spec in ilp.SYNTHETIC_SPECS.items():
            score = ilp.structural_difficulty(ident)
            self.assertEqual(score['level'],spec['level'])
            self.assertTrue((8 <= score['body_atoms'] <= 10) if spec['level']==4
                            else (11 <= score['body_atoms'] <= 13))
            rules = ilp.parse_program(ilp.reference_program(ident),target_arity=ilp.SPECS[ident][1])
            definitions = {head for (head,_),_ in rules}
            needed = {'target'}
            for _ in rules:
                needed.update(pred for (head,_),body in rules if head in needed
                              for pred,_ in body if pred in definitions)
            self.assertEqual(needed,definitions,ident)
            if spec['domain'] in {'graph','family'}:
                pairs = list(zip(spec['relations'],spec['relations'][1:]))
                self.assertEqual(len(set(pairs)),len(pairs))

    def test_numeric_addition_chains_cannot_be_shortened(self):
        def possible(target,chain,remaining):
            if chain[-1]==target:
                return True
            if not remaining or chain[-1]*2**remaining < target:
                return False
            sums = sorted({a+b for a in chain for b in chain if chain[-1]<a+b<=target})
            return any(possible(target,chain+(value,),remaining-1) for value in sums)
        for stride,chain in ilp.ADDITION_CHAINS.items():
            reached = {1}
            for left,right in chain:
                self.assertIn(left,reached);self.assertIn(right,reached)
                reached.add(left+right)
            self.assertIn(stride,reached)
            self.assertFalse(possible(stride,(1,),len(chain)-1),stride)

    def test_fixed_eval_seeds_train_prefix_and_logged_context_reconstruction(self):
        from benchmarks.backfill_oracles import _task
        state = random.getstate()
        for ident in ilp.SYNTHETIC_SPECS:
            a = ilp.generate_dataset(ident,seed=43,train_size=8)
            b = ilp.generate_dataset(ident,seed=43,train_size=40)
            c = ilp.generate_dataset(ident,seed=44,train_size=40,eval_size=7)
            self.assertEqual(a['train']['examples'],b['train']['examples'][:8])
            self.assertEqual(a['train']['background'],b['train']['background'])
            self.assertEqual(a['eval'],b['eval'])
            self.assertEqual(a['eval']['background'],c['eval']['background'])
            self.assertEqual(a['eval']['examples'][:7],c['eval']['examples'])
            self.assertNotEqual(b['train']['examples'],c['train']['examples'])
            task = BenchmarkTask('ilp',ident,seed=44,train_size=8,eval_size=7)
            reconstructed = _task('ilp',ident,999,ilp_settings=task.task_settings)
            self.assertEqual(task.ilp.backgrounds,reconstructed.ilp.backgrounds)
            self.assertEqual(task.train,reconstructed.train)
            self.assertEqual(task.eval,reconstructed.eval)
            self.assertEqual(task.task_settings['training_protocol'],ilp.SYNTHETIC_GENERATION_PROTOCOL)
            self.assertEqual(task.episode_defaults,{'start_size':8,'ce_start_size':8})
            self.assertEqual(len(task.generate_evaluation()),512 if task.ilp.arity==1 else 576)
            self.assertEqual(len(task.ilp.oracle_train),384 if task.ilp.arity==1 else 400)
            self.assertIn(ilp.SYNTHETIC_GENERATION_PROTOCOL,task.log_suffix)
            with self.assertRaises(ValueError):
                task.configure_logged_contexts({})
        self.assertEqual(random.getstate(),state)

    def test_complete_ground_support_models_equal_independent_gt(self):
        # Exercise the actual SMT grounder on all default train/eval atoms. Solve
        # its positive supports independently; no optional cvc5 or fake verdict.
        for ident in ilp.SYNTHETIC_SPECS:
            dataset = ilp.generate_dataset(ident)
            arity = ilp.SPECS[ident][1]
            for split in ('train','eval'):
                context = dataset[split]
                roots = [('target',args) for args in ilp.product(range(context['num_constants']),repeat=arity)]
                supports = ilp.ground(ilp.reference_program(ident),context['num_constants'],
                                     serialized_background(context),arity,ilp.Budget(),roots)
                known = set()
                while True:
                    fresh = {head for head,alternatives in supports.items()
                             if head not in known and any(all(dep in known for dep in deps) for deps in alternatives)}
                    if not fresh:
                        break
                    known.update(fresh)
                actual = {args for pred,args in known if pred=='target'}
                self.assertEqual(actual,ilp.ground_truth(ident,context),(ident,split))

    def test_last_hypothesis_eval_and_unary_binary_query_schemas(self):
        for ident in ('synthetic_l4_multiples5','synthetic_l5_list_value_rgb'):
            task = BenchmarkTask('ilp',ident,train_size=8)
            adapter = BenchmarkEpisodeAdapter(task,SimpleNamespace(),{},lambda _:None)
            adapter.evaluate_generated_hypotheses(ilp.reference_program(ident))
            self.assertEqual(adapter.final_evaluation()['final_accuracy'],1)
            wrong = 'target(X) :- false.' if task.ilp.arity==1 else 'target(X,Y) :- false.'
            adapter.evaluate_generated_hypotheses(wrong)
            adapter.evaluate_generated_hypotheses(None)
            final = adapter.final_evaluation()
            self.assertEqual(final['final_hypothesis'],wrong)
            self.assertEqual(final['final_accuracy'],sum(not y for x,y in task.eval)/len(task.eval))
            self.assertEqual(final['evaluated_hypotheses'],2)
            for x,y in task.train+task.eval:
                self.assertIs(type(y),bool)
                self.assertEqual(set(x),{'num_constants','atom'})


if __name__ == '__main__':
    unittest.main()
