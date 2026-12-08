"""CPU contract tests for selection; extract functions to avoid GPU-only imports.

The production measurement boundary is mocked; these do not certify GPU numerics.
Run: python -m unittest discover -s tests -p test_post_search_rerank.py
"""
import ast
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from time import time
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'select_joint', '_rerank_joint', 'check_rerank_args', '_prepare_metric_evaluator', 'run_final', '_has_data'}
TREE = ast.parse((ROOT / 'post_search.py').read_text())
CODE = compile(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef)
                               and n.name in NAMES], type_ignores=[]),
               str(ROOT / 'post_search.py'), 'exec')


class RerankTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.args = NS(second_expr=str(Path(self.tmp.name) / 'iter_2.stats'),
                       second_include_candidates=False, comp_obj=['memory'],
                       comp_obj_min=[10], comp_obj_max=[20], n_token=16384,
                       residual_length=128, attn_sink=8, n=1,
                       bench_calib_dir='', rerank_metric='', rerank_topk=3,
                       metric_tasks=['metric_a'], w_method=['hqq'], save=self.tmp.name)
        self.ctx = NS(config={}, group_size={}, accelerator=NS(is_main_process=True))
        self.values = {0: 5., 1: 1., 2: 3., 3: 0.}
        self.sampled = []
        self.evaluator = NS()
        def sample(arch):
            self.sampled.append(arch['id'])
            self.evaluator.current = arch['id']
            self.evaluator.model = object()
            return self.evaluator.model
        self.evaluator.sample = sample
        self.task = ('metric_b', 'group_b', 'data_b', {'metric': 'loss'})
        self.prepare = Mock(return_value=(self.evaluator, [self.task], [], {'group_b': {}}))
        self.ns = dict(np=np, json=json, os=__import__('os'), time=time,
                       get_net_info=lambda a, *x, **kw: {'memory': a['memory']},
                       apply_group=Mock(), run_task=lambda *a: self.values[self.evaluator.current],
                       arch_sha8=lambda a: str(a['id']), spec_sha8=lambda k: 'spec',
                       clean_up=Mock(), resolve_tasks=lambda names: [self.task])
        exec(CODE, self.ns)
        self.real_prepare = self.ns['_prepare_metric_evaluator']
        self.ns['_prepare_metric_evaluator'] = self.prepare
        self.write([(0, .1, 12), (1, .2, 15), (2, .3, 18), (3, .4, 25)])

    def write(self, entries, **extra):
        self.archive = [[{'id': i, 'memory': mem}, loss] for i, loss, mem in entries]
        Path(self.args.second_expr).write_text(json.dumps(dict(archive=self.archive, **extra)))

    def select(self):
        return self.ns['select_joint'](self.args, self.ctx)

    def test_default_uses_archive_without_gpu(self):
        ps, _, pf, mode = self.select()
        self.assertEqual(ps[0]['id'], 0)
        self.assertEqual(pf[0, 0], .1)
        self.prepare.assert_not_called()
        self.assertIn('measured-best', mode)

    def test_measures_only_in_budget_topk_and_changes_winner(self):
        self.args.rerank_metric = 'metric_b'
        ps, _, pf, mode = self.select()
        self.assertEqual(self.sampled, [0, 1, 2])
        self.assertEqual(ps[0]['id'], 1)
        self.assertEqual(pf[0, 0], 1.)
        report = json.loads((Path(self.tmp.name) / 'rerank.json').read_text())
        self.assertEqual(report['selected_archive_indices'], [1])
        self.assertEqual(report['measured'], 3)
        self.assertGreaterEqual(report['seconds_per_arch'], 0.)
        self.assertEqual(report['spec'], 'spec')
        self.assertIn('measured-rerank', mode)

    def test_shortlist_deduplicates_and_preserves_ties(self):
        self.write([(0, .1, 12), (0, .1, 12), (1, .2, 15), (2, .3, 18)])
        self.args.rerank_metric = 'metric_b'
        self.values[0] = self.values[1] = 1.
        ps, _, _, _ = self.select()
        self.assertEqual(self.sampled, [0, 1, 2])
        self.assertEqual(ps[0]['id'], 0)

    def test_failed_measurements_do_not_win(self):
        self.args.rerank_metric = 'metric_b'
        self.values[1] = float('nan')
        ps, _, _, _ = self.select()
        self.assertEqual(ps[0]['id'], 2)
        self.values = {i: float('inf') for i in self.values}
        with self.assertRaisesRegex(SystemExit, 'too few finite'):
            self.select()
        report = json.loads((Path(self.tmp.name) / 'rerank.json').read_text())
        self.assertTrue(all(r['value'] is None for r in report['candidates']))

    def test_no_finite_archive_loss_fails_before_gpu(self):
        self.write([(0, float('nan'), 12)])
        with self.assertRaisesRegex(SystemExit, 'no finite archive loss'):
            self.select()
        self.prepare.assert_not_called()

    def test_predicted_archive_provenance(self):
        self.write([(0, .1, 12), (1, .2, 15)], front_eval='predict')
        self.assertIn('predicted-best', self.select()[3])
        self.args.rerank_metric = 'metric_b'
        self.select()
        report = json.loads((Path(self.tmp.name) / 'rerank.json').read_text())
        self.assertEqual(report['archive_loss_kind'], 'predicted')

    def test_top_n_and_small_box(self):
        self.args.rerank_metric = 'metric_b'
        self.args.n = 2
        self.args.rerank_topk = 5
        ps, indices, pf, _ = self.select()
        self.assertEqual([a['id'] for a in ps], [1, 2])
        self.assertEqual(indices, [0, 1])
        np.testing.assert_equal(pf[:, 0], [1., 3.])
        self.args.n = 4
        with self.assertRaisesRegex(SystemExit, 'too few finite'):
            self.select()

    def test_invalid_combinations(self):
        self.args.rerank_metric = 'metric_b'
        validate = self.ns['check_rerank_args']
        validate(self.args)
        for field, invalid in [('second_expr', ''), ('bench_calib_dir', 'pool'),
                               ('rerank_topk', 0), ('metric_tasks', [])]:
            old = getattr(self.args, field)
            setattr(self.args, field, invalid)
            with self.subTest(field=field), self.assertRaises(SystemExit):
                validate(self.args)
            setattr(self.args, field, old)
        self.task[3]['metric'] = 'ppl'
        with self.assertRaisesRegex(SystemExit, 'standard named loss'):
            validate(self.args)

    def test_prepared_evaluator_is_reused(self):
        self.ctx._metric_evaluation = self.prepare.return_value
        self.assertIs(self.real_prepare(self.args, self.ctx), self.ctx._metric_evaluation)

    def test_teacher_setup_unions_metrics_and_runs_once(self):
        function = next(n for n in TREE.body if isinstance(n, ast.FunctionDef)
                        and n.name == '_prepare_metric_evaluator')
        fields = {n.attr for n in ast.walk(function) if isinstance(n, ast.Attribute)
                  and isinstance(n.value, ast.Name) and n.value.id == 'args'}
        a = NS(**{f: None for f in fields})
        a.model_path, a.model_name = '/models', 'model'
        a.w_method, a.metric_tasks = ['hqq'], ['metric_a']
        a.rerank_metric, a.dense_logits_device = 'metric_b', 'cpu'
        self.ctx.dtype, self.ctx.device_map = 'bfloat16', {}
        task_a = ('metric_a', 'group_a', 'data_a', {'metric': 'loss'})
        resolver = Mock(return_value=[task_a, self.task])
        precompute = Mock(return_value={'group_a': {'train_loaders': {}}, 'group_b': {}})
        constructor = Mock(return_value=self.evaluator)
        self.ns.update(resolve_tasks=resolver,
                       groups_for=lambda *a, **kw: [('group_a', {}), ('group_b', {})],
                       precompute_groups=precompute, LlamaEvaluator=constructor,
                       metric_protocol=lambda *a: (32, True, 128, 'last'))
        first = self.real_prepare(a, self.ctx)
        self.assertIs(first, self.real_prepare(a, self.ctx))
        resolver.assert_called_once_with(['metric_a', 'metric_b'])
        precompute.assert_called_once()
        constructor.assert_called_once()
        self.assertEqual(precompute.call_args.kwargs['store_device'], 'cpu')
        self.assertEqual(first[1], [task_a, self.task])

    def test_final_benchmarks_only_the_reranked_winner(self):
        self.args.rerank_metric = 'metric_b'
        self.args.metric_tasks = ['metric_b']
        self.args.model_path = '/models'
        self.args.model_name = 'model'
        self.args.results_csv_file = ''
        self.ctx.accelerator.print = lambda *a: None
        self.ns.update(hashlib=hashlib, protocol_dict=lambda a: {},
                       tqdm=lambda x: x, run_benchmarks=Mock())
        self.prepare.return_value = (self.evaluator, [self.task],
                                     [('group_b', {'seqlen': 8192, 'n_sample': 8,
                                                   'last_tokens': 128})],
                                     {'group_b': {}})
        ps, indices, pf, _ = self.select()
        self.ns['run_final'](self.args, self.ctx, ps, indices, pf, K=0)
        benchmark = self.ns['run_benchmarks']
        benchmark.assert_called_once()
        self.assertEqual(benchmark.call_args.kwargs['arch']['id'], 1)
        self.assertEqual(benchmark.call_args.kwargs['n_archs'], 1)

    def test_awq_models_released_between_candidates(self):
        self.args.w_method = ['awq']
        self.args.rerank_metric = 'metric_b'
        self.select()
        self.assertEqual(self.ns['clean_up'].call_count, 3)
        self.assertFalse(hasattr(self.evaluator, 'model'))


if __name__ == '__main__':
    unittest.main()
