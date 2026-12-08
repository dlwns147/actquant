import os
import json
import torch
import argparse
import numpy as np
from evaluator import LlamaEvaluator
from tqdm import tqdm
from time import time
from copy import deepcopy
import csv

from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.indicators.hv import Hypervolume
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.binx import BinomialCrossover
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.core.population import Population
from pymoo.core.evaluator import Evaluator

from search_space.llama import LlamaSearchSpace
from predictor.factory import get_predictor
from utils.func import get_net_info, init_accelerator, set_seed, get_correlation, process_dtype
from utils.metric_specs import protocol_dict
from utils.stats_io import write_round
from utils.ga import MySampling, BinaryCrossover, MyMutation, IntPolynomialMutation, MyTwoPointCrossover, MyUniformCrossover, IntegerFromFloatMutation, IntMutation
from lm_eval.tasks import TaskManager, get_task_dict

import warnings
warnings.simplefilter("ignore")

class Search:
    def __init__(self, config, accelerator, device_map, kwargs):
        self.args = deepcopy(kwargs)
        self.config = config
        self.device_map = device_map
        self.accelerator = accelerator            # for accelerator.print (main-process-only output)

        from utils.stage import staged   # 11-11: write on /local-data; the wrapper moves it to /home1 every 10 min and at the end
        self.save_path = staged(kwargs.pop('save', 'save'))  # path to save results
        self.result_file = kwargs.pop('result_file', 'results.txt')  # path to save results
        self.resume = kwargs.pop('resume', None)  # resume search from a checkpoint
        self.iterations = kwargs.pop('iterations', 30)  # number of iterations to run search
        self.n_doe = kwargs.pop('n_doe', 100)  # number of architectures to train before fit surrogate model
        self.n_iter = kwargs.pop('n_iter', 8)  # number of architectures to train in each iteration
        self.anchor_levels = kwargs.pop('anchor_levels', 0)  # DOE anchor grid thinning (0 = full cartesian product)
        self.predictor = kwargs.pop('predictor', 'rbf')  # which surrogate model to fit
        self.dataset = kwargs.pop('dataset', 'wikitext2')  # which dataset to run search on
        self.loss_func = kwargs.pop('loss_func', 'jsd')

        self.method = {'w': kwargs.pop('w_method', ['fp16']), 'kv': kwargs.pop('kv_method', 'kivi')}
        self.dtype = process_dtype(kwargs.pop('dtype', 'auto'))
        self.quant_model_paths = kwargs.pop('quant_model_paths', [])
        self.awq_table = kwargs.pop('awq_table', None)   # --w_method awq_table (findings 69-71)
        self.doc_ids = kwargs.pop('doc_ids', None) or None   # chosen documents (finding 74(d))
        self.route_fisher = kwargs.pop('route_fisher', '') or None   # 2026-11-09: Fisher-weighted routing divergence as the value
        self.route_content = kwargs.pop('route_content', False)       # 2026-11-09: + the content part of each head's read (metric B)
        self.route_copysel = kwargs.pop('route_copysel', '') or ''    # 2026-11-11: copy selectivity R as the value (metric R)

        model_path = kwargs.pop('model_path', 'meta-llama')
        model_name = kwargs.pop('model_name', 'Llama-2-7b-hf')
        model_id=f'{model_path}/{model_name}'
        self.metric = kwargs.pop('metric', 'loss')
        self.limit = kwargs.pop('limit', 20)
        self.lm_eval_batch_size = kwargs.pop('lm_eval_batch_size', 1)
        self.num_fewshot = kwargs.pop('num_fewshot', None)
        outlier_path = kwargs.pop('outlier_path' , '')
        base_outlier_bits = sorted(kwargs.pop('base_outlier_bits', []))
        n_outlier = kwargs.pop('n_outlier' , 0)
        # QEFT searchable per-layer outlier-column counts (multiples of 32). When
        # set (non-[0]), the W axis becomes (bits, n_outlier) tuples in the search
        # space and QEFT keeps that many FP16 columns per layer (looked up from the
        # multi-rank outlier dict produced by extract_outidx.py).
        self.n_qeft_column = kwargs.pop('n_qeft_column', [0])
        
        assert (outlier_path and base_outlier_bits and n_outlier > 0) or (not outlier_path and not base_outlier_bits and n_outlier == 0), "must use outlier_path, outlier_bits and n_outlier together when using outlier channel"
        
        outlier_bits = {l: [] for l in config['linear']}
        if outlier_path and base_outlier_bits and n_outlier > 0:
            for linear in config['linear']:
                for base_bits in base_outlier_bits:
                    _, in_dim = config['linear_shape'][linear]
                    avg_linear_bits = ((in_dim - n_outlier) * base_bits + n_outlier * 16) / (in_dim)
                    outlier_bits[linear].append(avg_linear_bits)

        w_bits = kwargs.pop('w_bits', [])
        assert len(w_bits) == len(self.quant_model_paths)
        k_bits = kwargs.pop('k_bits', [])
        v_bits = kwargs.pop('v_bits', [])
        bits = {'w': w_bits, 'k': k_bits, 'v': v_bits}
        self.bits = bits

        w_group_size = kwargs.pop('w_group_size', 128)
        k_group_size = kwargs.pop('k_group_size', [[128]])
        v_group_size = kwargs.pop('v_group_size', [[128]])
        self.group_size = {'w': w_group_size, 'k': k_group_size, 'v': v_group_size}

        # Pruning dim options: 0 = no pruning, head_dim//2 = prune 50%
        # K and V grids are configured independently.
        self.k_pruning_dim = kwargs.pop('k_pruning_dim', None)
        self.v_pruning_dim = kwargs.pop('v_pruning_dim', None)

        self.residual_length = kwargs.pop('residual_length', 128)
        self.attn_sink = kwargs.pop('attn_sink', 0)
        self.verbosity = kwargs.pop('verbosity', 'FATAL')
        self.task_manager = TaskManager(self.verbosity) if self.metric not in ['ppl', 'loss'] else None
        self.task_dict = get_task_dict([self.metric], self.task_manager) if self.metric not in ['ppl', 'loss'] else None
        
        self.comp_obj = kwargs.pop('comp_obj', ['wbits', 'kvbits'])  # second objective to optimize simultaneously
        self.comp_obj_min = kwargs.pop('comp_obj_min', [min(w_bits), min(k_bits)])
        self.comp_obj_max = kwargs.pop('comp_obj_max', [max(w_bits), max(k_bits)])        
        assert len(self.comp_obj) == len(self.comp_obj_min) and len(self.comp_obj_min) == len(self.comp_obj_max)
                
        self.n_token = kwargs.pop('n_token', 0)
        if 'memory' in self.comp_obj:
            assert self.n_token > 0, "n_token should be bigger than 0 when using memory objective."
            
        self.stride = kwargs.pop('stride', 0)
        self.prefill_prompt = kwargs.pop('prefill_prompt', False)
        self.last_tokens = kwargs.pop('last_tokens', None)
        # prefill/answer SPLIT point, independent of last_tokens (the SCORING
        # window). None = inherit last_tokens -> historical behaviour.
        self.score = kwargs.pop('score', 'last')
        self.use_key_token = kwargs.pop('use_key_token', False)
        self.trunc_len = kwargs.pop('trunc_len', 512)
        self.sliding_window = kwargs.pop('sliding_window', 128)
        self.alpha = kwargs.pop('alpha', 2)
        self.beta = kwargs.pop('beta', -2)
        self.key_token_path = kwargs.pop('key_token_path', '')

        self.sensitivity_result_path = kwargs.pop('sensitivity_result_path', '')
        total_module = dict()
        total_sensitivity = dict()

        pass_module = {'w': [], 'k': [], 'v': []}        
        
        if self.sensitivity_result_path:
            for target in pass_module.keys():
                with open(os.path.join(self.sensitivity_result_path, f'{target}.csv'), 'r') as f:
                    module_list, sensitivity = list(csv.reader(f))
                    sensitivity = list(map(float, sensitivity))
                    total_module[target] = list(map(int, module_list)) if target in ['k', 'v'] else module_list
                    total_sensitivity[target] = sensitivity
            total_sensitivity_list = np.nan_to_num(np.concatenate(list(total_sensitivity.values())), nan=float('inf'))
            upper_bound = np.median(total_sensitivity_list) * kwargs.pop('sensitivity_threshold', 2)
            self.accelerator.print(f'upper_bound: {upper_bound}')
            pass_idx_list = np.where(total_sensitivity_list > upper_bound)[0].tolist()

            start = 0
            for target in pass_module.keys():
                end = start + len(total_module[target])
                for idx in pass_idx_list:
                    if start <= idx and idx < end:
                        pass_module[target].append(total_module[target][idx - start])
                start = end

        # 2026-10-04: module-group stage 1 -- freeze a whole group of linears (e.g. all MLP linears) at max bits so the
        # search spends its whole budget on the other group (attention-W / MLP-W fronts, combined in stage 2)
        for prefix in kwargs.pop('pass_linear_prefix', []) or []:
            for blk in range(self.config['n_block']):
                for linear in self.config['linear']:
                    name = f'{blk}.{linear}'
                    if linear.startswith(prefix) and name not in pass_module['w']:
                        pass_module['w'].append(name)

        self.pass_module = pass_module
        self.args['pass_module'] = pass_module
        self.accelerator.print(f'pass_module: {pass_module}')

        # 2026-10-21 --background (user: "set fp16 on the other targets when we search on a target (attn searched / mlp fp16 /
        # kv fp16)"): 'fp16' scores every config with the modules this search does NOT optimise in full precision -- the frozen
        # linears of a group search (pass_linear_prefix) and all weights of a KV search at 16 bits (the AWQ table keeps >= 16-bit
        # linears in FP16), and NO KV quantisation in a weight search (evaluator kv method 'fp16': no KIVI cache). The stored archs
        # and their complexity are unchanged (frozen modules at their max option); only the measured loss differs. 'max'
        # (default) = before: the other targets at their max option (4 bits). Motivation: from a 4-bit background a module's
        # 4 -> 3-bit step is at the noise floor (<= 0 in 32-59% of modules), from FP16 it is 10-25x larger (finding 290).
        self.background = kwargs.pop('background', 'max')
        emethod = dict(self.method)
        if self.background == 'fp16' and len(bits['k']) == 1 and len(bits['v']) == 1 and len(self.k_pruning_dim or [0]) <= 1 \
                and len(self.v_pruning_dim or [0]) <= 1:
            emethod['kv'] = ['fp16']                 # (AWQ-table sample() builds a KIVI cache for any kivi method, whatever the bits)
        self.accelerator.print(f'background: {self.background} (evaluator method {emethod})')
        # 2026-11-07 --eval_qdir: the same measurement farmed to a worker pool (utils/awq_pool; here 1 local worker, other nodes join with
        # `awq_table.sh helper <qdir>`), so one stage-1 search can run on several GPUs of any node. Whole configs per worker, as in stage 2.
        self.pool = None
        eval_qdir = kwargs.pop('eval_qdir', '')
        if eval_qdir:
            from utils.awq_pool import AWQEvalPool
            assert accelerator.num_processes == 1 and self.metric == 'loss', '--eval_qdir: one process, loss metric'
            A_ = self.args
            cfg = dict(seed=A_['seed'], config=A_['config'], model_name=A_['model_name'], model_path=A_['model_path'], method=emethod,
                       quant_model_paths=self.quant_model_paths, seqlen=A_['seqlen'], min_seqlen=A_['min_seqlen'], n_sample=A_['n_sample'],
                       dataset=self.dataset, dtype=A_['dtype'], bits=bits, group_size=self.group_size, residual_length=self.residual_length,
                       attn_sink=self.attn_sink, k_quant_scheme=A_['k_quant_scheme'], v_quant_scheme=A_['v_quant_scheme'], loss_func=self.loss_func,
                       last_tokens=self.last_tokens, stride=self.stride, prefill_prompt=self.prefill_prompt, score=self.score, awq_table=self.awq_table,
                       doc_ids=self.doc_ids, keep_last_prefill=A_.get('_keep_last_prefill', False), worker_log_dir=os.path.join(self.save_path, 'awq_logs'), route_fisher=self.route_fisher, route_content=self.route_content, route_copysel=self.route_copysel)
            self.pool = AWQEvalPool(['0'], cfg, recycle_after=64, log=accelerator.print, max_bundle=2, qdir=eval_qdir)
        self.evaluator = None if self.pool else LlamaEvaluator(
            self.config,
            accelerator=accelerator,
            model_id=model_id,
            method=emethod,
            quant_model_paths=self.quant_model_paths,
            outlier=torch.load(outlier_path) if outlier_path else None,
            seqlen=kwargs.pop('seqlen', 2048),
            min_seqlen=kwargs.pop('min_seqlen', 0),
            n_sample=kwargs.pop('n_sample', 128),
            datasets=[self.dataset],
            data_batch_size=kwargs.pop('data_batch_size', 1),
            loss_func=self.loss_func,
            device_map=device_map,
            dtype=self.dtype,
            bits=bits,
            group_size=self.group_size,
            residual_length=self.residual_length,
            attn_sink=self.attn_sink,
            quant_kv_output=kwargs.pop('quant_kv_output', True),
            k_quant_scheme=kwargs.pop('k_quant_scheme', 'channel'),
            v_quant_scheme=kwargs.pop('v_quant_scheme', 'token'),
            n_token=self.n_token,
            limit=self.limit,
            lm_eval_batch_size=self.lm_eval_batch_size,
            num_fewshot=self.num_fewshot,
            task_manager=self.task_manager,
            task_dict=self.task_dict,
            verbosity=self.verbosity,
            last_tokens=self.last_tokens,
            score=self.score,
            use_key_token=self.use_key_token,
            trunc_len=self.trunc_len,
            sliding_window=self.sliding_window,
            alpha=self.alpha,
            beta=self.beta,
            key_token_path=self.key_token_path,
            awq_table=self.awq_table,
            doc_ids=self.doc_ids,
            route_fisher=self.route_fisher,
            route_content=self.route_content,
            route_copysel=self.route_copysel,
        )
        self.search_space = LlamaSearchSpace(
            bits=self.bits,
            group_size=self.group_size,
            pass_module=self.pass_module,
            comp_obj=self.comp_obj,
            comp_obj_min=self.comp_obj_min,
            comp_obj_max=self.comp_obj_max,
            config=self.config,
            n_token=self.n_token,
            outlier_bits=outlier_bits,
            only_outlier_bits=kwargs.pop('only_outlier_bits', False),
            k_pruning_dim=self.k_pruning_dim,
            v_pruning_dim=self.v_pruning_dim,
            n_qeft_column=self.n_qeft_column,
            qeft_outlier_bits=base_outlier_bits if base_outlier_bits else None,
            group_levels=kwargs.pop('doe_group_levels', False),
        )
        self.ga_pop_size = kwargs.pop('ga_pop_size', 40)
        self.ga_n_gen = kwargs.pop('ga_n_gen', 20)
        self.subset_pop_size = kwargs.pop('subset_pop_size', 100)
        self.anchor_endpoints = kwargs.pop('anchor_endpoints', False)
        self.debug = kwargs.pop('debug', False)
        self.ga_algorithm = kwargs.pop('ga_algorithm', 'nsga2')
        self.max_value = kwargs.pop('max_value', 50)
        if self.route_fisher and self.route_copysel:   # 2026-11-11: R is a weighted flip share / log-odds drop, not a JSD: no cap in its units
            self.max_value = float('inf'); print('[route] copy selectivity R: max_value cap off', flush=True)
        elif self.route_fisher:   # 2026-11-09: the cap is in JSD units (each head's routing JSD <= ln 2); S = sum_h F_h Ah_h, so the same cap is max_value * sum F
            self.max_value *= float(np.sum(json.load(open(self.route_fisher))['F']))
            print(f'[route] max_value scaled to S units: {self.max_value:.4g}', flush=True)
        self.mut_prob = kwargs.pop('mut_prob', 0.1)
        self.crossover_prob = kwargs.pop('crossover_prob', 0.9)
        self.save_iter = kwargs.pop('save_iter', 1)
        # coverage reservation (single comp_obj): a Pareto front on a FLAT objective keeps only the
        # lowest-comp member of the flat range (a higher-comp arch with no lower loss is dominated),
        # so the candidates never go there -- the stage-1 truncation of findings 83-92. Reserve
        # cov_frac of every round for the cov_bins comp bins with the fewest archive members, each
        # filled by a comp-CONSTRAINED surrogate search (best predicted arch inside the bin).
        self.cov_frac = kwargs.pop('cov_frac', 0.0)
        self.cov_bins = kwargs.pop('cov_bins', 10)
        self.niche_noise = kwargs.pop('niche_noise', '')
        accelerator.wait_for_everyone()
        
    def search(self, accelerator):
        total_start = time()
        start_it = 1
        
        if self.resume:
            archive, start_it = self._resume_from_dir()

        else:
            archive = []

            # Design Of Experiment
            if accelerator.is_main_process:
                if self.iterations < 1:
                    arch_doe = self.search_space.sample(
                        n_samples=self.n_doe,
                        pool=[x[0] for x in archive])
                else:
                    arch_doe = self.search_space.initialize(self.n_doe, pool=[x[0] for x in archive], anchor_levels=self.anchor_levels)
            else:
                arch_doe = list()
            arch_doe = accelerator.gather_for_metrics(arch_doe, use_gather_object=True)
            accelerator.wait_for_everyone()

            # parallel evaluation of arch_doe
            metric, complexity = self._evaluate(archs=arch_doe, accelerator=accelerator)

            if accelerator.is_main_process:
                # store evaluated / trained architectures
                for a, m, c in zip(arch_doe, metric, complexity):
                    archive.append([a, m, *c])

        if accelerator.is_main_process:
            # reference point (nadir point) for calculating hypervolume
            ref_pt = np.array([np.max([x[i] for x in archive]) for i in range(1, len(self.comp_obj) + 2)])
            accelerator.print(f'data preparation time : {time() - total_start:.2f}s')
        accelerator.wait_for_everyone()

        # main loop of the search
        for it in range(start_it, self.iterations + 1):
            if accelerator.is_main_process:
                accelerator.print(self.args)
                iter_start = time()

                # construct accuracy predictor surrogate model from archive.
                # device defaults to GPU-when-visible (predictor/factory._resolve_device: 'auto'→
                # cuda): RBF's ridge-stabilised _robust_solve makes the cuSOLVER LU solve reliable
                # on the ill-conditioned saddle. Pass an explicit 'cpu' device to force CPU.
                predictor_start = time()
                metric_predictor, a_metric_pred = self._fit_predictor(archive)
                predictor_time = time() - predictor_start

                # search for the next set of candidates for high-fidelity evaluation (lower level)
                next_start = time()
                candidates, c_metric_pred = self._next(archive, metric_predictor, self.n_iter)
                next_time = time() - next_start
            else:
                candidates = list()
            accelerator.wait_for_everyone()
            candidates = accelerator.gather_for_metrics(candidates, use_gather_object=True)

            # high-fidelity evaluation (lower level)
            c_metric, complexity = self._evaluate(archs=candidates, accelerator=accelerator)

            if accelerator.is_main_process:
                # check for accuracy predictor's performance
                rmse, rho, tau = get_correlation(
                    np.vstack((a_metric_pred, c_metric_pred)), np.array([x[1] for x in archive] + c_metric))

                # add to archive
                for a, m, c in zip(candidates, c_metric, complexity):
                    archive.append([a, m, *c])

                # calculate hypervolume
                hv = self._calc_hv(
                    ref_pt, np.column_stack([[x[i] for x in archive] for i in range(1, len(self.comp_obj) + 2)]))

                iter_time = time() - iter_start
                coverage = self._front_coverage(archive)
                # print iteration-wise statistics
                accelerator.print(f"Iter {it}: hv = {hv:.2f}, iter time : {(time() - iter_start):.2f}s, predictor_time : {predictor_time:.2f}, next_time : {next_time:.2f}")
                accelerator.print(f"fitting {self.predictor}: RMSE = {rmse:.4f}, Spearman's Rho = {rho:.4f}, Kendall's Tau = {tau:.4f}")
                for obj, c in coverage.items():
                    accelerator.print(f"  {obj} front-coverage : {c['coverage']*100:.1f}%  "
                                      f"front=[{c['front_min']:.3f}, {c['front_max']:.3f}] / "
                                      f"full=[{c['full_min']:.3f}, {c['full_max']:.3f}]")
                accelerator.print(f'iteration time : {iter_time:.2f}s')

                # dump the statistics (also always on the FINAL iter, else a run
                # whose last iteration isn't a save_iter multiple silently loses
                # its newest archive — mirrors baseline_search/second_search)
                if it % self.save_iter == 0 or it == self.iterations:
                    os.makedirs(self.save_path, exist_ok=True)
                    if True:   # one archive file per search: utils/stats_io.write_round keeps the newest round + iter_history.json (11-11)
                        write_round(self.save_path, it, {'archive': archive, 'candidates': archive[-self.n_iter:], 'hv': hv,
                                'surrogate': {
                                    'model': self.predictor, 'name': metric_predictor.name,
                                    'winner': metric_predictor.winner if self.predictor == 'as' else metric_predictor.name,
                                    'rmse': rmse, 'rho': rho, 'tau': tau, 'total_time': iter_time}, 'coverage': coverage,
                                'protocol': protocol_dict(self.args), 'background': self.background, 'iteration' : it})
                    if self.debug:
                        import matplotlib.pyplot as plt
                        n_obj = len(self.comp_obj)
                        comp_np = np.array(complexity).reshape(-1, n_obj)   # (0, n_obj) on an empty round
                        fig, axes = plt.subplots(nrows=1, ncols=n_obj, figsize=(5 * n_obj, 5))
                        if not isinstance(axes, np.ndarray):
                            axes = [axes]
                        arch_F = np.column_stack([[x[k] for x in archive] for k in range(1, n_obj + 2)])
                        nd_idx = NonDominatedSorting().do(arch_F, only_non_dominated_front=True)
                        for i in range(n_obj):
                            obj = self.comp_obj[i]
                            comp = np.array([x[i+2] for x in archive])  # comp obj
                            perf = np.array([x[1] for x in archive])  # performance
                            axes[i].scatter(comp, perf, s=5, facecolors='none', edgecolors='b', label='archive')
                            # 1st Pareto front as a connected line (shows saturation vs full range)
                            fc, fp = comp[nd_idx], perf[nd_idx]
                            order = np.argsort(fc)
                            axes[i].plot(fc[order], fp[order], '-', color='k', lw=1.5,
                                         marker='o', ms=3, label='pareto front')
                            comp_c = comp_np[:, i]
                            axes[i].scatter(comp_c, np.array(c_metric), s=10, color='r', label='candidates evaluated')
                            axes[i].scatter(comp_c, c_metric_pred[:, 0], s=10, facecolors='none', edgecolors='g', label='candidates predicted')
                            # fix x-axis to the achievable full range so every iter is comparable
                            fmin, fmax = coverage[obj]['full_min'], coverage[obj]['full_max']
                            pad = 0.02 * (fmax - fmin)
                            axes[i].set_xlim(fmin - pad, fmax + pad)
                            axes[i].axvline(fmin, color='0.6', ls='--', lw=1)
                            axes[i].axvline(fmax, color='0.6', ls='--', lw=1)
                            axes[i].legend(loc="upper right")
                            axes[i].set_xlabel(f'f{i+2} ({obj})')
                            axes[i].set_title(f"{obj}: front-coverage {coverage[obj]['coverage']*100:.1f}% "
                                              f"of [{fmin:.2f}, {fmax:.2f}]")
                            axes[i].grid(c='0.8')
                        axes[0].set_ylabel('f1')
                        fig.tight_layout() 
                        plt.savefig(os.path.join(self.save_path, 'iter_{}.png'.format(it)))
            accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            total_time_elapsed = time() - total_start
            accelerator.print(f'total time elapsed : {total_time_elapsed:.2f}s')

            sentences = []
            for k, v in self.args.items():
                sentences.append(f"{k}: {v}\n")
            sentences.append(f'Total time: {total_time_elapsed:.2f}s')

            # save_path is otherwise created only inside the `it % save_iter == 0`
            # branch, so a run that never hits it (iterations < save_iter, or the
            # DOE-only iterations<1 mode) used to die HERE with FileNotFoundError
            # after all the compute. baseline_search/second_search already guard
            # their final write the same way.
            os.makedirs(self.save_path, exist_ok=True)
            with open(os.path.join(self.save_path, self.result_file), 'w') as f:
                for sentence in sentences:
                    f.write(sentence)

            accelerator.print(self.args)
        return

    def _resume_from_dir(self):
        """ resume search from a previous iteration """

        with open(self.resume, 'r') as f:
            resume_file = json.load(f)
            archive = resume_file['archive'] + resume_file['candidates']
            it = resume_file['iteration']

        return archive, it + 1

    def _bg_arch(self, arch):
        # --background fp16: the arch actually measured (see __init__); the searched modules are untouched
        if self.background != 'fp16':
            return arch
        a = deepcopy(arch); w = a['q']['w']
        if len(self.bits['w']) == 1:                 # KV search: every weight linear in FP16
            for lin in w: w[lin] = [16] * len(w[lin])
        for name in self.pass_module['w']:           # group search: the frozen group in FP16
            blk, lin = name.split('.', 1); w[lin][int(blk)] = 16
        return a

    def _evaluate(self, archs, accelerator):
        metric_list, complexity_list = [], []
        if self.pool is not None:
            torch.cuda.empty_cache()                      # 11-07: the surrogate's cache on this GPU starved the local worker (4.3 + 19 GB on 24 GB)
            ys = self.pool.map([self._bg_arch(arch) for arch in archs])
            for arch, y in zip(archs, ys):
                if y is None or not np.isfinite(y):       # the pool has retried on other workers; as an in-process failure, stop (--resume continues)
                    raise RuntimeError(f'[awq_pool] a config failed after retries, {sum(v is None for v in ys)} of {len(ys)} in this batch')
                metric_list.append(min(self.max_value, y))
                complexity = get_net_info(arch, self.config, self.group_size, n_token=self.n_token, attn_sink=self.attn_sink)
                complexity_list.append([complexity[obj] for obj in self.comp_obj])
            return metric_list, complexity_list
        for arch in tqdm(archs, desc='Eval Arch', disable=not accelerator.is_main_process):
            ea = self._bg_arch(arch)
            metric, complexity = self.evaluator.eval(accelerator=accelerator, arch=ea, metric=self.metric, loss_func=self.loss_func, stride=self.stride, prefill_prompt=self.prefill_prompt, score=self.score)
            if ea is not arch:                          # complexity of the searched arch, not of the measured one
                complexity = get_net_info(arch, self.config, self.group_size, n_token=self.n_token, attn_sink=self.attn_sink)
            metric_list.append(min(self.max_value, np.nan_to_num(list(metric.values())[0], nan=self.max_value)))
            complexity_list.append([complexity[obj] for obj in self.comp_obj])

        return metric_list, complexity_list

    def _encode_archive(self, archive, fn, attr):
        """ss encode with an append-only cache: the archive only GROWS in search() (the loop
        appends, never reorders), so encode ONLY the freshly-added tail each iter instead of
        re-encoding all N. Encoding is ~3ms/arch pure-python and was run over the FULL archive
        every iter in BOTH _fit_predictor and _next — the dominant per-iter cost at large N.
        `fn` is the ss encoder (encode / encode_predictor); `attr` names the per-encoder cache
        slot (the two encoders give DIFFERENT encodings → separate caches). Rebuilds fully on the
        first call / resume / (defensive) shrink; output is byte-identical to the plain re-encode."""
        cache = getattr(self, attr, None)
        n = len(archive)
        if cache is None or cache.shape[0] == 0 or cache.shape[0] > n:   # cold / resume / shrink
            enc = np.array([fn(x[0]) for x in archive])
        elif cache.shape[0] < n:                                         # append only the new tail
            new = np.array([fn(archive[i][0]) for i in range(cache.shape[0], n)])
            enc = np.vstack([cache, new])
        else:                                                            # archive unchanged
            enc = cache
        setattr(self, attr, enc)
        return enc

    def _fit_predictor(self, archive, device='auto'):
        inputs = self._encode_archive(archive, self.search_space.encode_predictor, '_enc_pred_cache')
        targets = np.array([x[1] for x in archive])

        kwargs = {}
        # 2026-11-01: also a target-transformed rbf (logy_rbf: fit ln J -- multiplicative JSD noise, log J ~ linear in bits; PROJECT.md (79)/(80))
        if self.predictor.split('_')[-1] == 'rbf':
            n_block = self.config['n_block']
            n_linear = self.config['n_linear']
            lb = np.zeros((n_linear + 4, n_block))  # +4 for k, v, k_prune, v_prune
            ub = np.ones((n_linear + 4, n_block))

            for linear_idx, linear in enumerate(self.config['linear']):
                ub[linear_idx] = len(getattr(self.search_space, f"{linear.split('.')[-1]}_option")) - 1
            ub[n_linear]     = len(self.search_space.k_option) - 1
            ub[n_linear + 1] = len(self.search_space.v_option) - 1
            ub[n_linear + 2] = len(self.search_space.k_pruning_dim_option) - 1
            ub[n_linear + 3] = len(self.search_space.v_pruning_dim_option) - 1

            lb = np.delete(lb.flatten(), self.search_space.pass_idx_list, axis=-1)
            ub = np.delete(ub.flatten(), self.search_space.pass_idx_list, axis=-1)

            kwargs = {'lb': lb, 'ub': ub}

        metric_predictor = get_predictor(self.predictor, inputs, targets, device=device, **kwargs)
        if np.ndim(metric_predictor.predict(inputs[:1])) == 1:   # target-transformed bases predict 1-D; callers index [:, 0]
            _predict = metric_predictor.predict
            metric_predictor.predict = lambda X: _predict(X).reshape(-1, 1)

        return metric_predictor, metric_predictor.predict(inputs)
    
    def _next(self, archive, predictor, K):
        """ searching for next K candidate for high-fidelity evaluation (lower level) """
        if self.niche_noise:
            return self._next_niche(archive, predictor, K)

        # get non-dominated architectures from archive
        F = np.column_stack([[x[i] for x in archive] for i in range(1, len(self.comp_obj) + 2)])
        front = NonDominatedSorting().do(F, only_non_dominated_front=True)
        # non-dominated arch bit-strings
        nd_X = self._encode_archive(archive, self.search_space.encode, '_enc_cache')[front]

        # Budget-feasible comp_obj endpoint (boundary-corner) archs to always keep
        # both edges represented. Seeded into the NSGA2 sampling here, re-merged
        # into the result pool below, and anchored in subset selection -- each with
        # an existence check so an already-present edge is never duplicated.
        endpoint_archs = self._get_endpoint_archs() if self.anchor_endpoints else []
        if endpoint_archs:
            n_before = len(nd_X)
            nd_X = self._inject_endpoint_rows(nd_X, endpoint_archs)
            self.accelerator.print(f'anchor_endpoints: {len(endpoint_archs)} endpoint archs, '
                  f'seeded {len(nd_X) - n_before} new into NSGA2 sampling')

        # initiate a multi-objective solver to optimize the problem
        method = NSGA2(pop_size=self.ga_pop_size, sampling=nd_X,
            crossover=BinomialCrossover(prob=self.crossover_prob, n_offsprings=1),
            mutation=IntMutation(prob=self.mut_prob),
            eliminate_duplicates=True)

        # initialize the candidate finding optimization problem
        problem = AuxiliarySingleLevelProblemThink(self.search_space, predictor, self.config, self.comp_obj, self.comp_obj_max, self.comp_obj_min, self.group_size, self.n_token, self.attn_sink)

        # kick-off the search
        # 2026-11-01: ga_n_gen 0 = pymoo's default multi-objective termination (front movement < ftol over a 50-generation window,
        # so >= 51 generations, cap 1000 / 100k evals) instead of a fixed 20; PROJECT.md (82). history is not read -> kept only on the fixed path
        res = minimize(problem, method, termination=('n_gen', self.ga_n_gen) if self.ga_n_gen > 0 else None,
                       save_history=self.ga_n_gen > 0, verbose=True)

        # re-inject any endpoint arch NSGA2 dropped so both edges survive into the
        # candidate pool (no-op for endpoints already in the population).
        res_pop = res.pop
        if endpoint_archs:
            n_before = len(res_pop)
            res_pop = self._merge_endpoint_pop(res_pop, endpoint_archs, problem)
            self.accelerator.print(f'anchor_endpoints: re-merged {len(res_pop) - n_before} '
                  f'dropped endpoint archs into candidate pool')

        # check for duplicates
        not_duplicate = np.logical_not(
            [x in [x[0] for x in archive] for x in [self.search_space.decode(x) for x in res_pop.get("X")]])
        self.accelerator.print(f'not_duplicate : {sum(not_duplicate)}')

        pop = res_pop[not_duplicate]
        n_cov = int(round(self.cov_frac * K)) if (self.cov_frac > 0 and len(self.comp_obj) == 1) else 0
        cov_X = self._coverage_candidates(archive, predictor, n_cov) if n_cov else []
        K = K - len(cov_X)
        if sum(not_duplicate) >= K:
            # Anchor the subset-spacing score to the achievable comp_obj endpoints
            # so edge (esp. right-end) candidates are kept rather than pruned away
            # when they don't improve spacing over the archive range.
            endpoints = self._subset_endpoints() if self.anchor_endpoints else None
            indices = self._subset_selection(pop, F[front, 1:], K, self.subset_pop_size, endpoints)
            pop = pop[indices]

        # 2026-09-24: every NSGA2 offspring can already be in the archive (seen on the AWQ-table
        # KV axis at iter ~90: not_duplicate 0 -> np.delete on an empty array crashed the run).
        # Return an empty round instead; the loop evaluates nothing and moves on.
        if len(pop) == 0:
            return [], np.zeros((0, 1))

        X = pop.get("X")
        if len(cov_X):
            X = np.vstack([X, np.asarray(cov_X)]) if len(X) else np.asarray(cov_X)
        candidates = []
        for x in X:
            candidates.append(self.search_space.decode(x))

        # decode integer bit-string to config and also return predicted top1_err
        return candidates, predictor.predict(self.search_space.decode_encode_predictor(X))

    def _next_niche(self, archive, predictor, K):
        """--niche_noise "a b" (2026-11-04, PROJECT.md section 6): multimodal search inside the measured noise band. The plain _next
        converges each cost level onto one lineage (Llama stage-1 band members 5-13 slots apart), while the benchmark separates
        configs the objective cannot (in-box RULER signal sd 1.2-2.0 among configs within the objective's resolution). Novelty-based
        multiobjectivization (Mouret 2011): NSGA2 on (predicted J, cost, -novelty), novelty = Hamming distance (search-space slots)
        to the nearest other measured band member (so isolated band members, other lineages, survive as parents), constrained to the predicted band ln J - ln F(c) <= 1.96 sd_D(c), F = the measured
        front at cost <= c, sd_D(c) = exp(a + b c) = this protocol's paired per-document noise (jsd_band.py noise_set form). K picks
        by greedy hypervolume contribution in the normalised 3-D objective space, novelty updated after every pick (a picked
        config counts as a member). Single comp_obj; no other constant."""
        assert len(self.comp_obj) == 1, '--niche_noise needs one comp_obj'
        a0, b0 = map(float, self.niche_noise.replace(',', ' ').split())
        X = self._encode_archive(archive, self.search_space.encode, '_enc_cache')
        j = np.array([x[1] for x in archive]); c = np.array([x[2] for x in archive])
        # the noise form is fitted on the searched GROUP's own bits for a weight-group search (jsd_band.py: attn_wbits / mlp_wbits);
        # with the other group frozen that is an exact affine map of the stored wbits -> fit it on a few members, check, apply
        frozen = {n.split('.', 1)[1].split('.')[0] for n in self.search_space.pass_module['w']}
        gkey = {'mlp': 'attn_wbits', 'self_attn': 'mlp_wbits'}.get(next(iter(frozen)), '') if self.comp_obj[0] == 'wbits' and len(frozen) == 1 else ''
        if gkey:
            sub = np.linspace(0, len(archive) - 1, min(len(archive), 64)).astype(int)
            cg = np.array([get_net_info(archive[i][0], self.config, self.group_size, n_token=self.n_token, attn_sink=self.attn_sink)[gkey] for i in sub])
            k1, k0 = np.polyfit(c[sub], cg, 1); assert np.abs(k0 + k1 * c[sub] - cg).max() < 1e-6, 'group cost is not affine in the stored cost'
        else:
            k1, k0 = 1.0, 0.0
        o = np.argsort(c, kind='stable'); cs, fr = c[o], np.minimum.accumulate(j[o])
        front = lambda q: fr[np.clip(np.searchsorted(cs, q, 'right') - 1, 0, len(cs) - 1)]
        sd_d = lambda q: np.exp(a0 + b0 * (k0 + k1 * np.asarray(q, dtype=float)))       # q = stored cost; the form takes the group's bits
        band = np.log(j) - np.log(front(c)) <= 1.96 * sd_d(c)
        B = X[band]
        problem = NicheProblem(B, front, sd_d, self.search_space, predictor, self.config, self.comp_obj, self.comp_obj_max, self.comp_obj_min,
                               self.group_size, self.n_token, self.attn_sink)
        method = NSGA2(pop_size=self.ga_pop_size, sampling=B,
            crossover=BinomialCrossover(prob=self.crossover_prob, n_offsprings=1),
            mutation=IntMutation(prob=self.mut_prob),
            eliminate_duplicates=True)
        res = minimize(problem, method, termination=('n_gen', self.ga_n_gen) if self.ga_n_gen > 0 else None, verbose=False)
        Xp, Fp, Gp = res.pop.get('X'), res.pop.get('F'), res.pop.get('G')
        seen, keep = {tuple(x) for x in X.tolist()}, []
        for i in range(len(Xp)):
            t = tuple(Xp[i].tolist())
            if np.all(Gp[i] <= 0) and t not in seen:
                seen.add(t); keep.append(i)
        self.accelerator.print(f'[niche] band {int(band.sum())} / {len(archive)} measured; {len(keep)} feasible new candidates')
        if not keep:
            return [], np.zeros((0, 1))
        Xc, Fc = Xp[keep], Fp[keep].copy()
        lo, hi = Fc.min(0), Fc.max(0)
        sel, rest = [], list(range(len(Xc)))
        for _ in range(min(K, len(Xc))):
            Z = (Fc - lo) / np.where(hi > lo, hi - lo, 1.0)
            hv = Hypervolume(ref_point=np.full(Z.shape[1], 1.1))
            base = hv.do(Z[sel]) if sel else 0.0
            gain = np.array([hv.do(Z[sel + [i]]) - base for i in rest])
            p = rest[int(np.lexsort((Fc[rest, 0], -gain))[0])]
            sel.append(p); rest.remove(p)
            Fc[:, 2] = -np.minimum(-Fc[:, 2], (Xc != Xc[p]).sum(1))      # the pick is now a member: novelty relative to it
        X = Xc[sel]
        return [self.search_space.decode(x) for x in X], predictor.predict(self.search_space.decode_encode_predictor(X))

    def _coverage_candidates(self, archive, predictor, n):
        """n candidates, one per least-sampled comp bin, each the best-PREDICTED arch found by a
        short NSGA2 constrained to that bin (seeded with the archive members nearest to it)."""
        c = np.array([x[2] for x in archive])
        edges = np.linspace(c.min(), c.max(), self.cov_bins + 1)
        cnt = np.histogram(c, bins=edges)[0]
        seen = {tuple(x) for x in self._encode_archive(archive, self.search_space.encode, '_enc_cache').tolist()}
        enc = self._encode_archive(archive, self.search_space.encode, '_enc_cache')
        out = []
        for b in np.argsort(cnt, kind='stable')[:n]:
            lo, hi = edges[b], edges[b + 1]
            near = np.argsort(np.abs(c - 0.5 * (lo + hi)))[:max(20, self.ga_pop_size // 4)]
            prob = AuxiliarySingleLevelProblemThink(self.search_space, predictor, self.config, self.comp_obj, [hi], [lo],
                                                    self.group_size, self.n_token, self.attn_sink)
            meth = NSGA2(pop_size=max(40, self.ga_pop_size // 4), sampling=enc[near],
                         crossover=BinomialCrossover(prob=self.crossover_prob, n_offsprings=1),
                         mutation=IntMutation(prob=self.mut_prob), eliminate_duplicates=True)
            r = minimize(prob, meth, termination=('n_gen', 10), verbose=False)
            P = r.pop; Fv = P.get('F'); Gv = P.get('G')
            ok = np.all(Gv <= 0, axis=1) if Gv is not None else np.ones(len(P), bool)
            for i in np.argsort(Fv[:, 0]):
                x = P[i].get('X')
                if ok[i] and tuple(x.tolist()) not in seen:
                    out.append(x); seen.add(tuple(x.tolist())); break
        self.accelerator.print(f'[coverage] {len(out)}/{n} candidates for the least-sampled comp bins '
                               f'(counts {cnt.tolist()})')
        return out

    def _subset_endpoints(self):
        """Both edges per comp_obj as a (2, n_comp_obj) array [lo_row, hi_row].

        The achievable full range (`_objective_full_range`, the same uniform
        boundary corners the front-coverage diagnostic uses) clamped to the
        search budget [comp_obj_min, comp_obj_max] so the anchors are always
        attainable by a candidate. Passed to `_subset_selection` to force both
        edges to be represented when scoring Pareto-front spacing."""
        full = self._objective_full_range()
        lo, hi = [], []
        for j, obj in enumerate(self.comp_obj):
            fmin, fmax = full[obj]
            lo.append(max(fmin, self.comp_obj_min[j]))
            hi.append(min(fmax, self.comp_obj_max[j]))
        return np.array([lo, hi], dtype=float)

    def _subset_selection(self, pop, nd_F, K, pop_size, endpoints=None):
        problem = SubsetProblem(pop.get("F")[:, 1:], nd_F, K, len(self.comp_obj), endpoints=endpoints)
        algorithm = GA(
            pop_size=pop_size, sampling=MySampling(), crossover=BinaryCrossover(),
            mutation=MyMutation(), eliminate_duplicates=True)

        res = minimize(
            problem, algorithm, ('n_gen', 60), verbose=False)

        return res.X

    @staticmethod
    def _calc_hv(ref_pt, F, normalized=True):
        # calculate hypervolume on the non-dominated set of F
        front = NonDominatedSorting().do(F, only_non_dominated_front=True)
        nd_F = F[front, :]
        ref_point = 1.01 * ref_pt
        hv = Hypervolume(ref_point=ref_point).do(nd_F)
        if normalized:
            hv = hv / np.prod(ref_point)
        return hv

    def _objective_full_range(self):
        """Achievable [min, max] per comp_obj, computed from the uniform
        boundary corners (same enumeration as search_space.initialize()).
        Used to fix the plot x-axis and to report Pareto-front coverage over
        the full range rather than the auto-scaled archive range."""
        if getattr(self, '_obj_range', None) is not None:
            return self._obj_range
        ss = self.search_space
        first_linear = self.config['linear'][0].split('.')[-1]
        w_opts = getattr(ss, f'{first_linear}_option')
        vals = {obj: [] for obj in self.comp_obj}
        corner_archs, corner_infos = [], []
        for w_o in w_opts:
            for k_o in ss.k_option:
                for v_o in ss.v_option:
                    for kp in ss.k_pruning_dim_option:
                        for vp in ss.v_pruning_dim_option:
                            arch = ss.sample(
                                w=ss.boundary_w_per_linear(w_o),
                                k=[k_o], v=[v_o], k_dim=[kp], v_dim=[vp])[0]
                            info = get_net_info(arch, self.config, self.group_size, n_token=self.n_token, attn_sink=self.attn_sink)
                            corner_archs.append(arch)
                            corner_infos.append(info)
                            for obj in self.comp_obj:
                                vals[obj].append(info[obj])
        self._obj_range = {obj: (float(min(v)), float(max(v))) for obj, v in vals.items()}
        # archs sitting at each comp_obj's min/max corner (all are budget-feasible:
        # search_space.sample() only returns archs inside [comp_obj_min, comp_obj_max]).
        self._endpoint_arch_cache = self._collect_endpoint_archs(corner_archs, corner_infos)
        return self._obj_range

    def _collect_endpoint_archs(self, archs, infos):
        """Unique archs achieving each comp_obj's min and max over the (feasible)
        boundary corners -- the 'both edges' anchors to inject into the search."""
        out, seen = [], set()
        for obj in self.comp_obj:
            col = [info[obj] for info in infos]
            for idx in (int(np.argmin(col)), int(np.argmax(col))):
                key = tuple(self.search_space.encode(archs[idx]).tolist())
                if key not in seen:
                    seen.add(key)
                    out.append(archs[idx])
        return out

    def _get_endpoint_archs(self):
        """Endpoint (boundary-corner) archs, computed lazily alongside the cached
        objective full range."""
        self._objective_full_range()
        return getattr(self, '_endpoint_arch_cache', [])

    def _inject_endpoint_rows(self, X, archs):
        """Append the encodings of `archs` to the NSGA2 sampling matrix `X`,
        skipping any whose encoding is already present (existence check)."""
        rows = [np.asarray(r) for r in X]
        seen = {tuple(r.tolist()) for r in rows}
        for arch in archs:
            code = np.asarray(self.search_space.encode(arch))
            key = tuple(code.tolist())
            if key not in seen:
                seen.add(key)
                rows.append(code)
        return np.array(rows)

    def _merge_endpoint_pop(self, pop, archs, problem):
        """Evaluate the endpoint archs missing from `pop` through `problem` (so
        they carry predicted metric / comp_obj / constraints) and merge them in.
        Endpoints already in the population are skipped (existence check)."""
        existing = {tuple(np.asarray(x).tolist()) for x in pop.get("X")}
        new_rows = []
        for arch in archs:
            code = np.asarray(self.search_space.encode(arch))
            key = tuple(code.tolist())
            if key not in existing:
                existing.add(key)
                new_rows.append(code)
        if not new_rows:
            return pop
        new_pop = Population.new(X=np.array(new_rows))
        Evaluator().eval(problem, new_pop)
        return Population.merge(pop, new_pop)

    def _front_coverage(self, archive):
        """Per-comp_obj fraction of the achievable objective range spanned by
        the non-dominated (1st Pareto) front of the current archive."""
        F = np.column_stack([[x[i] for x in archive] for i in range(1, len(self.comp_obj) + 2)])
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        full = self._objective_full_range()
        cov = {}
        for j, obj in enumerate(self.comp_obj):
            fmin, fmax = full[obj]
            col = F[nd, 1 + j]
            span = (col.max() - col.min())
            denom = (fmax - fmin)
            cov[obj] = {
                'front_min': float(col.min()), 'front_max': float(col.max()),
                'full_min': fmin, 'full_max': fmax,
                'coverage': float(span / denom) if denom > 0 else 1.0}
        return cov


class AuxiliarySingleLevelProblemThink(Problem):
    """ The optimization problem for finding the next N candidate architectures with pruning ratio """

    def __init__(self, search_space, predictor, config, comp_obj, comp_obj_max, comp_obj_min, group_size, n_token, attn_sink=0):
        n_block, n_linear = search_space.n_block, search_space.n_linear
        n_comp_obj = len(search_space.comp_obj)
        super().__init__(n_var=n_block * (n_linear + 4), n_obj=n_comp_obj + 1, n_constr=2 * n_comp_obj, type_var=int)  # +4 for k, v, k_prune, v_prune

        self.ss = search_space
        self.predictor = predictor
        self.comp_obj = comp_obj
        self.comp_obj_max = comp_obj_max
        self.comp_obj_min = comp_obj_min
        self.config = config
        self.group_size = group_size
        self.n_token = n_token
        self.attn_sink = attn_sink
        self.xl = np.zeros((n_linear + 4, n_block))
        self.xu = np.ones((n_linear + 4, n_block))

        for linear_idx, linear in enumerate(config['linear']):
            self.xu[linear_idx] = len(getattr(search_space, f"{linear.split('.')[-1]}_option")) - 1
        self.xu[n_linear]     = len(search_space.k_option) - 1
        self.xu[n_linear + 1] = len(search_space.v_option) - 1
        self.xu[n_linear + 2] = len(search_space.k_pruning_dim_option) - 1
        self.xu[n_linear + 3] = len(search_space.v_pruning_dim_option) - 1

        for pass_w_linear in search_space.pass_module['w']:
            blk, linear = pass_w_linear.split('.', 1)
            linear_idx = config['linear'].index(linear)
            self.xl[linear_idx, int(blk)] = len(getattr(search_space, f"{linear.split('.')[-1]}_option")) - 1
        for pass_k_layer in search_space.pass_module['k']:
            self.xl[n_linear, pass_k_layer] = len(search_space.k_option) - 1
        for pass_v_layer in search_space.pass_module['v']:
            self.xl[n_linear + 1, pass_v_layer] = len(search_space.v_option) - 1
        # k_prune / v_prune have no pass_module

        self.xl = self.xl.flatten()
        self.xu = self.xu.flatten()

    def _evaluate(self, x, out, *args, **kwargs):
        f = np.full((x.shape[0], self.n_obj), np.nan)
        g = np.full((x.shape[0], self.n_constr), np.nan)

        metrics = self.predictor.predict(self.ss.decode_encode_predictor(x))[:, 0]

        for i, (_x, metric) in enumerate(zip(x, metrics)):
            arch = self.ss.decode(_x)
            info = get_net_info(arch, self.config, self.group_size, n_token=self.n_token, attn_sink=self.attn_sink)
            f[i, 0] = metric
            for j in range(len(self.comp_obj)):
                f[i, 1 + j] = info[self.comp_obj[j]]
                if self.comp_obj_min[j] != 0:
                    g[i, 2 * j] = 1 - info[self.comp_obj[j]] / self.comp_obj_min[j]
                else:
                    g[i, 2 * j] = 0.0
                if self.comp_obj_max[j] != 0:
                    g[i, 2 * j + 1] = info[self.comp_obj[j]] / self.comp_obj_max[j] - 1
                else:
                    g[i, 2 * j + 1] = 0.0

        out["F"] = f
        out["G"] = g

class NicheProblem(AuxiliarySingleLevelProblemThink):
    """--niche_noise: objectives (predicted J, cost, -novelty) + the predicted-band constraint (see Search._next_niche)"""
    def __init__(self, band_X, front, sd_d, *args, **kwargs):
        super().__init__(*args, **kwargs)
        xl, xu = self.xl, self.xu
        Problem.__init__(self, n_var=self.n_var, n_obj=self.n_obj + 1, n_ieq_constr=self.n_ieq_constr + 1, xl=xl, xu=xu, vtype=int)
        self.band_X, self.front, self.sd_d = band_X, front, sd_d

    def _evaluate(self, x, out, *args, **kwargs):
        sub = {}
        super()._evaluate(x, sub, *args, **kwargs)
        F0, G0 = sub['F'][:, :self.n_obj - 1], sub['G'][:, :self.n_ieq_constr - 1]   # the parent fills its own columns (sized by the new counts)
        j, c = F0[:, 0], F0[:, 1]
        def _nn(xb):                                   # distance to the nearest OTHER band member (a member's own isolation; standard novelty)
            d = (xb[:, None, :] != self.band_X[None]).sum(2); d[d == 0] = d.max() + 1; return d.min(1)
        nov = np.concatenate([_nn(x[s:s + 64]) for s in range(0, len(x), 64)]).astype(float)
        out['F'] = np.column_stack([F0, -nov])
        out['G'] = np.column_stack([G0, np.log(np.maximum(j, 1e-12)) - np.log(self.front(c)) - 1.96 * self.sd_d(c)])


class SubsetProblem(Problem):
    """ select a subset to diversify the pareto front """
    def __init__(self, candidates, archive, K, n_obj, endpoints=None):
        super().__init__(n_var=len(candidates), n_obj=1,
                         n_constr=1, xl=0, xu=1, type_var=bool)
        self.archive = archive
        self.candidates = candidates
        self.n_max = K
        # (2, n_obj) array [lo_row, hi_row] of comp_obj endpoints to always
        # represent when scoring spacing, or None to keep the legacy behaviour.
        self.endpoints = endpoints

    def _evaluate(self, x, out, *args, **kwargs):
        f = np.full((x.shape[0], 1), np.nan)
        g = np.full((x.shape[0], 1), np.nan)

        for i, _x in enumerate(x):
            base = np.concatenate((self.archive, self.candidates[_x]), axis=0)
            if self.endpoints is None:
                tmp = np.sort(base, axis=0)
                f[i, 0] = np.std(np.diff(tmp, axis=0))
            else:
                # Sort/diff per comp_obj column (== the legacy axis=0 pooling),
                # conditionally injecting each edge so the spacing score always
                # spans the full achievable range. Two cases per edge:
                #   - already present  -> skip (a duplicate adds a 0 gap that
                #                          would inflate std and fight the anchor)
                #   - not present      -> inject it as a virtual point so a large
                #                          gap up to the edge penalises subsets
                #                          that leave that edge unrepresented.
                diffs = []
                for j in range(base.shape[1]):
                    col = base[:, j]
                    lo, hi = self.endpoints[0, j], self.endpoints[1, j]
                    if hi > lo:
                        tol = 1e-6 * (hi - lo)
                        extra = []
                        if not np.any(np.abs(col - lo) <= tol):
                            extra.append(lo)
                        if not np.any(np.abs(col - hi) <= tol):
                            extra.append(hi)
                        if extra:
                            col = np.concatenate((col, np.asarray(extra, dtype=col.dtype)))
                    diffs.append(np.diff(np.sort(col)))
                f[i, 0] = np.std(np.concatenate(diffs))
            g[i, 0] = (self.n_max - np.sum(_x)) ** 2

        out["F"] = f
        out["G"] = g

from model.kv_rotation import add_args as _kvrot_args, setup_from_args as _kvrot_setup


def main(args):
    set_seed(args.seed)
    _kvrot_setup(args)

    with open(args.config, 'r') as f:
        config = json.load(f)[args.model_name]
    accelerator, device_map = init_accelerator(args.gpu_id, config)
    accelerator.print(args)
    engine = Search(config=config, accelerator=accelerator, device_map=device_map, kwargs=vars(args))
    engine.search(accelerator)
    if engine.pool is not None:
        engine.pool.close()
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=str, default='save',
                        help='location of dir to save')
    parser.add_argument('--resume', type=str, default=None,
                        help='resume search from a checkpoint')
    parser.add_argument('--iterations', type=int, default=50,
                        help='number of search iterations')
    parser.add_argument('--n_doe', type=int, default=100,
                        help='initial sample size for DOE')
    parser.add_argument('--n_iter', type=int, default=8,
                        help='number of architectures to high-fidelity eval (low level) in each iteration')
    parser.add_argument('--anchor_levels', type=int, default=0,
                        help='thin each axis of the DOE anchor grid (w x k x v x kdim x vdim) to this many '
                             'evenly spaced options (3 = min/mid/max) before the cartesian product; '
                             '0 = full grid (legacy). Use when the full product exceeds n_doe '
                             '(e.g. eff_kvbits 9x9x5x5=2025).')
    parser.add_argument('--predictor', type=str, default='rbf',
                        help='which accuracy predictor model to fit (rbf/gp/cart/mlp/as)')
    parser.add_argument('--gpu_id', type=str, default='0',
                        help='id of available gpus')
    parser.add_argument('--model_path', type=str, default='',
                        help='file path to supernet weights')
    parser.add_argument('--model_name', type=str, default='',
                        help='file path to supernet weights')
    parser.add_argument('--dtype', type=str, default='auto',
                        choices=['float16', 'float', 'fp16',
                                 'bfloat16', 'bfloat', 'bf16', 'auto'],
                        help='activation / dense-logits compute dtype '
                             '(HQQ side honours the dtype baked into the '
                             'quant_model_paths config.json).')
    parser.add_argument('--quant_model_paths', type=str, nargs='+', default=[],
                        help='')
    
    parser.add_argument('--w_method', type=str, nargs='+', default=[], choices=['fp16', 'awq', 'gptq', 'qeft', 'hqq', 'awq_table'],
                        help='')
    parser.add_argument('--doc_ids', type=int, nargs='*', default=[],
                        help='keep only these of the n_sample calibration documents (finding 74(d))')
    parser.add_argument('--route_fisher', type=str, default='',
                        help='head-gate Fisher json (tests/far_read.py fisher): the loss value becomes the Fisher-weighted attention-routing divergence (utils/route_metric.py, PROJECT.md 11-09 06:19)')
    parser.add_argument('--route_copysel', type=str, default='', choices=['', 'flip', 'lodrop'],
                        help='with --route_fisher: the value becomes copy selectivity R (metric R, utils/route_metric.py; PROJECT.md 11-11 15:4x)')
    parser.add_argument('--route_content', action='store_true',
                        help='with --route_fisher: add the content part of each head read, routing held at FP16 (metric B, utils/route_metric.py)')
    parser.add_argument('--awq_table', type=str, default=None,
                        help='table dir for --w_method awq_table (quant/awq_table.py): score with the '
                             'DEPLOYED AWQ weights at HQQ cost (findings 69-71)')
    parser.add_argument('--kv_method', type=str, nargs='+', default=['kivi'], choices=['fp16', 'hqq', 'kivi', 'think'],
                        help='')
    
    parser.add_argument('--w_bits', type=int, nargs='+', default=[], 
                        help='')
    parser.add_argument('--k_bits', type=int, nargs='+', default=[2, 4], 
                        help='')
    parser.add_argument('--v_bits', type=int, nargs='+', default=[2, 4], 
                        help='')

    parser.add_argument('--w_group_size', type=int, default=128,
                        help='')
    parser.add_argument('--k_group_size', type=int, nargs='+', action='append', default=[],
                        help='')
    parser.add_argument('--v_group_size', type=int, nargs='+', action='append', default=[],
                        help='')
    
    parser.add_argument('--residual_length', type=int, default=128,
                        help='')

    parser.add_argument('--attn_sink', type=int, default=0,
                        help='Attention-sink: keep the first S tokens of the KV cache in FP '
                             '(KVSink/KIVI-K2V2*, excluded from quant groups). 0=off. Recommend 8. '
                             'NOTE: packed cache rounds S up to a residual_length multiple; '
                             'FakeCache rounds K up to k_group_size (V is exact).')

    parser.add_argument('--quant_kv_output', action='store_true', help='')
    parser.add_argument('--k_quant_scheme', type=str, choices=['channel', 'token'], 
                        help='')
    parser.add_argument('--v_quant_scheme', type=str, choices=['channel', 'token'], 
                        help='')
    
    parser.add_argument('--comp_obj', type=str, nargs='+', default=['wbits', 'kvbits'], choices=['wbits', 'kvbits', 'kbits', 'vbits', 'memory', 'kvdim', 'kdim', 'vdim', 'eff_kvbits', 'eff_kbits', 'eff_vbits'],
                        help='complexity objectives to optimize simultaneously')
    parser.add_argument('--comp_obj_min', type=float, nargs='+', default=[2, 2], 
                        help='')
    parser.add_argument('--comp_obj_max', type=float, nargs='+', default=[4, 4], 
                        help='')
    
    parser.add_argument('--k_pruning_dim', type=int, nargs='+', default=None,
                        help='K pruning dim options (integer # of head_dim channels to prune), '
                             'e.g. --k_pruning_dim 0 13 26 38 51 64 for head_dim=128. '
                             'Default: derived from head_dim in config.')
    parser.add_argument('--v_pruning_dim', type=int, nargs='+', default=None,
                        help='V pruning dim options (integer # of head_dim channels to prune), '
                             'e.g. --v_pruning_dim 0 13 26 38 51 64 for head_dim=128. '
                             'Default: derived from head_dim in config.')
    
    parser.add_argument('--dataset', type=str, default='wikitext2',
                        help='dataset name')
    parser.add_argument('--seed', type=int, default=0,
                        help='seed for selecting calibration set, etc.')
    parser.add_argument('--n_sample', type=int, default=128,
                        help='sample number of the calibration set')
    parser.add_argument('--seqlen', type=int, default=2048,
                        help='sequential length of the calibaration (train) set')
    parser.add_argument('--min_seqlen', type=int, default=0,
                        help='minimum sequential length of the calibaration gsm8k set')
    parser.add_argument('--metric', type=str, default='ppl',
                        help='which metric predictor model to fit (ppl/loss/gsm8k)')
    parser.add_argument('--data_batch_size', type=int, default=1,
                        help='sequential length of the calibaration (train) set')
    parser.add_argument('--limit', type=int, default=None,
                        help='')
    parser.add_argument('--lm_eval_batch_size', type=int, default=None,
                        help='batch size for measuring lm_eval tasks.')
    parser.add_argument('--num_fewshot', type=int, default=None,
                        help='# fewshot sample for measuring lm_eval tasks.')
    parser.add_argument('--verbosity', type=str, default='INFO',
                        help='verbosity for measuring lm_eval tasks.')
    
    parser.add_argument('--config', type=str, default='config/llama.json',
                        help='config file to read the model meta data')
    parser.add_argument('--ga_pop_size', type=int, default=40,
                        help='population size of the NSGA stage')
    parser.add_argument('--doe_group_levels', action='store_true',
                        help='DOE: one complexity level per knob group (k / v / kdim / vdim) of a comp_obj instead of one shared offset (PROJECT.md (83))')
    parser.add_argument('--ga_n_gen', type=int, default=20,
                        help='generations of the NSGA stage on the surrogate; 0 = pymoo default termination (converged)')
    parser.add_argument('--subset_pop_size', type=int, default=100,
                        help='population size of the subset selection stage')
    parser.add_argument('--anchor_endpoints', action='store_true',
                        help='Keep both achievable comp_obj edges represented during candidate '
                             'search (full range clamped to comp_obj_min/max), so the right-end '
                             'region is explored instead of pruned. Injects the budget-feasible '
                             'boundary-corner archs into the NSGA2 sampling, re-merges any NSGA2 '
                             'drops into the candidate pool, and anchors the subset-selection '
                             'spacing score to both edges. Every stage existence-checks first, so '
                             'an already-present endpoint is never duplicated.')
    parser.add_argument('--debug', action='store_true', help='visualization of each iteration results')
    parser.add_argument('--result_file', type=str, default='results.txt',
                        help='')
    parser.add_argument('--ga_algorithm', type=str, default='nsga2',
                        help='')

    parser.add_argument('--max_value', type=float, default=50,
                        help='')
    parser.add_argument('--crossover_prob', type=float, default=0.9,
                        help='')
    parser.add_argument('--mut_prob', type=float, default=0.1,
                        help='')
    parser.add_argument('--loss_func', type=str, default='cross_entropy',
                        help='')
    parser.add_argument('--base_outlier_bits', type=int, nargs='+', default=[], 
                        help='')
    parser.add_argument('--outlier_path', type=str, default='',
                        help='')
    parser.add_argument('--n_outlier', type=int, default=0,
                        help='')
    parser.add_argument('--n_qeft_column', type=int, nargs='+', default=[0],
                        help='QEFT searchable per-layer FP16 outlier-column counts '
                             '(multiples of 32, e.g. 0 32 64 96 128). Each must be a '
                             'rank present in the extract_outidx_multi outlier dict.')
    parser.add_argument('--only_outlier_bits', action='store_true', help='')
    parser.add_argument('--sensitivity_result_path', type=str, default='',
                        help='')
    parser.add_argument('--background', type=str, default='max', choices=['max', 'fp16'],
                        help='modules this search does not optimise: at their max option (max, default) or in full precision '
                             '(fp16: frozen linears / all weights of a KV search at 16 bits, no KV quantisation in a weight search)')
    parser.add_argument('--pass_linear_prefix', type=str, nargs='*', default=[],
                        help='freeze every weight linear whose name starts with one of these prefixes at its max option '
                             '(e.g. "mlp" -> search only the attention linears, "self_attn" -> only the MLP linears); '
                             'module-group stage 1 (2026-10-04)')
    parser.add_argument('--cov_frac', type=float, default=0.0,
                        help='fraction of each round reserved for the least-sampled comp bins (single comp_obj); 0 = off')
    parser.add_argument('--cov_bins', type=int, default=10)
    parser.add_argument('--niche_noise', type=str, default='',
                        help='"a b": multimodal search inside the measured noise band sd_D(c) = exp(a + b c) of this protocol '
                             '(novelty as an extra NSGA2 objective, band as a constraint; single comp_obj); empty = off (2026-11-04)')
    parser.add_argument('--save_iter', type=int, default=1, 
                        help='')
    parser.add_argument('--sensitivity_threshold', type=int, default=2,
                        help='')
    
    parser.add_argument('--n_token', type=int, default=0, 
                        help='target sequence length for memory calculation')

    
    parser.add_argument('--stride', type=int, default=0,
                        help='chunk size for stride-aware eval with use_cache=True (0 = single forward pass)')
    parser.add_argument('--score', choices=('last', 'full'), default='last',
                        help="what enters the loss: 'last' = only the --last_tokens window (default); 'full' = every position, with the prefill/answer split still at --last_tokens. Use 'full' with --use_key_token: key tokens are sparse and an AND with a small window often scores nothing.")
    parser.add_argument('--last_tokens', type=int, default=None,
                        help='The answer window: the prefill/answer split point, and '
                             '(with --score last) the positions the loss is computed on.')
    parser.add_argument('--prefill_prompt', action='store_true',
                        help='If set (with --last_tokens > 0), prefill the prompt in one forward '
                             'and stride only the answer span (matches real-decode KV state).')
    parser.add_argument('--use_key_token', action='store_true', help='Only use key tokens for loss calculation (Long PPL/JSD)')
    parser.add_argument('--trunc_len', type=int, default=512, 
                        help='truncation length for long PPL/JSD calculation')
    parser.add_argument('--sliding_window', type=int, default=128, 
                        help='sliding_window length for long PPL/JSD calculation')
    parser.add_argument('--alpha', type=int, default=2, 
                        help='Long-short distance (LSD) threshold for long PPL/JSD calculation')
    parser.add_argument('--beta', type=int, default=-2, 
                        help='Long context likelihood (LCL) threshold for long PPL/JSD calculation')
    parser.add_argument('--key_token_path', type=str, default='',
                        help='')
    
    parser.add_argument('--packing', action='store_true', help='Only use key tokens for loss calculation (Long PPL/JSD)')
    
    parser.add_argument('--keep_last_prefill', action='store_true',
                        help='prefill keeps only its last logit (utils.eval.KEEP_LAST_PREFILL, 2026-10-30): the same scored '
                             'positions; the 8K stage-1 protocol then fits a 24 GB GPU')
    parser.add_argument('--eval_qdir', type=str, default='', help='file-queue dir of the worker pool (2026-11-07); helpers on other nodes: awq_table.sh helper <qdir>')
    _kvrot_args(parser)
    cfgs = parser.parse_args()
    if cfgs.keep_last_prefill:
        import utils.eval as _ue
        _ue.KEEP_LAST_PREFILL = True
    cfgs._keep_last_prefill = cfgs.keep_last_prefill
    del cfgs.keep_last_prefill
    main(cfgs)
