"""ADDITIVE-DP STAGE 1 -- a coverage-guaranteed per-axis search (2026-09-27; stage-1 flat /
coverage problem, findings 83-92, 99).

The NSGA-II stage 1 truncates wherever its objective saturates: the search stops sampling a comp
range once its predicted front goes flat there, so the archive holds few (and unordered) configs
at high bits, and no band / eps can recover what was never measured (99). But each axis is
near-additive over modules (ridge on per-module options: held-out R2 0.997-1.000, within-bin rank
rho 0.95-0.98, 98). So stage 1 can be a fit -> solve -> measure loop instead of a GA:
  0. DOE: n_doe configs with the per-module quality level spread uniformly over [0, 1] (so comp is
     spread over the whole range) + the uniform-level corners;
  1. fit the additive ridge on log loss, projected MONOTONE (a better option never predicts more
     loss than one it dominates) -- saturation can then only make the curve flat, never make it
     stop or invert;
  2. exact DP (multiple-choice knapsack on the axis' own comp cost) -> the predicted-optimal
     allocation at EVERY comp level of the full range;
  3. measure n_per_round curve points evenly spaced in comp (unmeasured ones), refit, repeat.
Coverage is guaranteed by construction (step 3 spaces the measurements over the full range), and
the cost is n_doe + rounds x n_per_round instead of ~5-10k NSGA evaluations.
Output: <out>/iter_<R>.stats, archive rows [arch, loss, comp] -- a drop-in stage-1 archive.

    python tests/dp_stage1.py --axis w|kv --template <any stats with a full arch> --protocol_stats <stats> \
        --out <dir> [--n_doe 300 --rounds 3 --n_per_round 100]
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.dbs_search import Axis, KV_OPTS, dp, load  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--axis', choices=['w', 'kv', 'w_attn', 'w_mlp'], required=True,
                   help='w_attn / w_mlp (2026-10-04, findings 187-191): a module-GROUP axis -- only the attention (or MLP)\n'
                        'linears are searched, the other group stays at 4 bits, so stage 2 can choose the attention-vs-MLP\n'
                        'split explicitly (the proxy misprices it)')
    p.add_argument('--template', required=True, help='stats file whose first arch gives the structure')
    p.add_argument('--protocol_stats', required=True, help='stats file whose protocol to measure with')
    p.add_argument('--loss_func', default='smargin')
    p.add_argument('--n_doe', type=int, default=300); p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--n_per_round', type=int, default=100); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True); p.add_argument('--awq_table', required=True)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--dry', action='store_true')
    p.add_argument('--other_fp16', action='store_true',
                   help='measure with the OTHER axis in FP16 instead of 4-bit (does the 4-bit floor hide gains?)')
    a = p.parse_args()
    from utils.func import get_net_info
    rng = np.random.default_rng(a.seed)
    config = json.load(open(a.config))[a.model_name]
    gs = {'w': 128, 'k': 128, 'v': 128}
    proto = dict(json.load(open(a.protocol_stats))['protocol']); proto['loss_func'] = a.loss_func
    ref = copy.deepcopy(load(a.template)[1][0][0])
    lin = list(ref['q']['w'].keys()); nl = len(ref['q']['w'][lin[0]]); L = len(ref['q']['k'])
    for k in lin: ref['q']['w'][k] = [4] * nl
    for t in ('k', 'v'): ref['q'][t] = [[4, 128] for _ in range(L)]; ref['p'][t] = [0] * L
    if a.axis in ('w', 'w_attn', 'w_mlp'):
        grp = [k for k in lin if a.axis == 'w' or k.startswith('self_attn' if a.axis == 'w_attn' else 'mlp')]
        mods, opts = [(k, l) for k in grp for l in range(nl)], [2, 3, 4]
        get = lambda ar, m: ar['q']['w'][m[0]][m[1]]
        def put(ar, m, o): ar['q']['w'][m[0]][m[1]] = o
        comp_key, worse = 'wbits', {0: [], 1: [0], 2: [0, 1]}
        qual = np.array([0.0, 0.5, 1.0])
    else:
        mods, opts = [(t, l) for t in ('k', 'v') for l in range(L)], KV_OPTS
        get = lambda ar, m: (ar['q'][m[0]][m[1]][0], ar['q'][m[0]][m[1]][1], ar['p'][m[0]][m[1]])
        def put(ar, m, o): ar['q'][m[0]][m[1]] = [o[0], o[1]]; ar['p'][m[0]][m[1]] = o[2]
        comp_key = 'eff_kvbits'
        dom = lambda o, q: (o != q and opts[o][0] >= opts[q][0] and opts[o][1] <= opts[q][1] and opts[o][2] <= opts[q][2])
        worse = {o: [q for q in range(len(opts)) if dom(o, q)] for o in range(len(opts))}
        qual = None
    comp = lambda ar: get_net_info(ar, config, gs)[comp_key]
    # exact per-module comp costs (comp is additive per module: size-weighted mean bits)
    c0 = comp(ref); cost = np.zeros((len(mods), len(opts)))
    for mi, m in enumerate(mods):
        for oi, o in enumerate(opts):
            ar = copy.deepcopy(ref); put(ar, m, o); cost[mi, oi] = comp(ar) - c0
    order = np.argsort(cost.mean(0))                          # options from cheapest to richest

    def sample_doe(n):
        out = []
        for lv in np.linspace(0, 1, 5):                        # uniform-level corners
            ar = copy.deepcopy(ref)
            for mi, m in enumerate(mods): put(ar, m, opts[order[int(round(lv * (len(opts) - 1)))]])
            out.append(ar)
        while len(out) < n:
            t = rng.uniform(0, 1); ar = copy.deepcopy(ref)
            for mi, m in enumerate(mods):
                k = int(np.clip(rng.binomial(len(opts) - 1, t), 0, len(opts) - 1)); put(ar, m, opts[order[k]])
            out.append(ar)
        return out

    ax = Axis(mods, opts, get)
    meas = {}
    ev = acc = None
    if not a.dry:
        from accelerate import Accelerator
        from evaluator import LlamaEvaluator
        from model.kv_rotation import enable_kv_rotation, self_test
        from utils.func import process_dtype
        self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
        kv = a.axis == 'kv'
        ev = LlamaEvaluator(
            config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
            method={'w': ['fp16'] if (kv and a.other_fp16) else ['awq_table'],
                    'kv': (['kivi', 'think'] if kv else (['fp16'] if a.other_fp16 else ['kivi']))},
            seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=proto['n_sample'],
            datasets=[proto['dataset']], dtype=process_dtype('bfloat16'),
            bits={'w': [4] if kv else [2, 3, 4], 'k': [2, 3, 4] if kv else [4], 'v': [2, 3, 4] if kv else [4]},
            group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]] if kv else [[128]],
                        'v': [[32, 64, 128], [32, 64, 128], [128]] if kv else [[128]]},
            residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
            k_quant_scheme='channel', v_quant_scheme='token', loss_func=a.loss_func,
            last_tokens=proto['last_tokens'], awq_table=a.awq_table)

    def measure(archs):
        for ar in archs:
            key = json.dumps(ar, sort_keys=True)
            if key in meas: continue
            if a.dry:
                meas[key] = (ar, float(np.exp(-comp(ar))))   # stand-in loss for the dry run
                continue
            m, _ = ev.eval(acc, ar, 'loss', loss_func=a.loss_func, stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            meas[key] = (ar, float(list(m.values())[0]))

    def dump(r):
        rows = [[ar, y, comp(ar)] for ar, y in meas.values()]
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(archive=rows, candidates=[], protocol=proto, iteration=r, dp_stage1=vars(a)),
                  open(os.path.join(a.out, f'iter_{r}.stats'), 'w'))
        cs = np.array([x[2] for x in rows]); ys = np.array([x[1] for x in rows])
        bins = np.linspace(cs.min(), cs.max(), 9)
        print(f'[dp1] iter {r}: {len(rows)} measured, comp {cs.min():.2f}-{cs.max():.2f}; best per bin: '
              + ' '.join('%.2f:%.3f' % (b, ys[(cs >= b) & (cs < b2)].min()) for b, b2 in zip(bins[:-1], bins[1:])
                         if ((cs >= b) & (cs < b2)).any()), flush=True)

    t0 = time.time(); measure(sample_doe(a.n_doe)); dump(0)
    print(f'[dp1] DOE {len(meas)} in {time.time() - t0:.0f}s', flush=True)
    res = (cost.max(1) - cost.min(1)).sum() / 2000        # ~2000 DP levels over the axis range
    for r in range(1, a.rounds + 1):
        ar_list = [x[0] for x in meas.values()]; y = np.array([x[1] for x in meas.values()])
        ax.fit(ar_list, y); ax.monotone(worse)
        pr = np.array([ax.pred(x) for x in ar_list])
        print(f'[dp1] round {r}: fit on {len(y)}, train rho {np.corrcoef(np.log(pr), np.log(y))[0, 1]:.3f}', flush=True)
        curve = dp(ax.coef, cost, res, -1e18, 0.0)
        cc = np.array([c0 + x[0] for x in curve])
        targets = np.linspace(cc.min(), cc.max(), a.n_per_round)
        pick, seen = [], set()
        for tg in targets:
            for i in np.argsort(np.abs(cc - tg)):
                ar = copy.deepcopy(ref)
                for mi, m in enumerate(mods): put(ar, m, opts[curve[i][2][mi]])
                key = json.dumps(ar, sort_keys=True)
                if key not in meas and key not in seen:
                    seen.add(key); pick.append(ar); break
        t0 = time.time(); measure(pick); dump(r)
        print(f'[dp1] round {r}: measured {len(pick)} DP-curve configs ({cc.min():.2f}-{cc.max():.2f}) in {time.time() - t0:.0f}s', flush=True)
    open(os.path.join(a.out, 'results.txt'), 'w').write(f'dp stage 1 ({a.axis}): {len(meas)} measured\nTotal time: done\n')


if __name__ == '__main__':
    main()
