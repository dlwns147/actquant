"""V2 CONSTRAINED W_q / W_k SWAP -- GPU side of PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (36) (rule fixed 10-31 before any
value; plan from cpu_jobs/actquant_twin/placement_twin.py MODE=v2prep, RULER pools from MODE=v2mk).
Why: the V2 GUARD TEST of item (31) decided GUARD WORKS (the 4K stage-2 objective flags 8 / 9 twins with a significant seed-1 RULER
loss and 1 / 6 of the 64K twins seed 1 keeps), so the 4K loss prices a layer's short-context sensitivity s_l and the FP16 retrieval
mass R_l can decide the placement along the directions the 4K loss is indifferent to.
Method (same for every model): per final x0, greedy pairwise swaps of the (q_proj, k_proj) bit pairs of layers 2 .. n-2. A swap of
layers i, j has retrieval gain g = (R_i - R_j) * (key_j - key_i), key = (q + k, k) compared lexicographically (the twin's sort key),
so keeping every positive swap ends at the twin. Each round tries the current config's untried swaps in decreasing g; the first one
whose config is NOT flagged against x0 is kept (flagged iff the 2.5th percentile of D = 100 ln(mean obj / mean obj(x0)) over 2000
paired bootstrap draws of the 16 regret documents, seed 0, is > 0: the guard of item (31)). The search ends when no swap of the current
config passes or after n_inv evaluations (x0's number of inverted layer pairs); a flagged move (layers i, j with states s_i, s_j) is
not retried on a later config, since the constraint is cumulative against x0. A swap keeps every memory term (equal layer shapes).
    python tests/swap_v2.py --plan <plan.json> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
    (sbatch/actquant/awq_table.sh script mode)"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = lambda x: json.dumps(x, sort_keys=True)
QN, KN = 'self_attn.q_proj', 'self_attn.k_proj'


def flagged(p, q):
    r = np.random.default_rng(0); n = len(p); bs = []
    for _ in range(2000):
        i = r.integers(n, size=n); bs.append(100 * np.log(p[i].mean() / q[i].mean()))
    return bool(np.percentile(bs, 2.5) > 0), float(100 * np.log(p.mean() / q.mean()))


def main(a):
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']; R = np.array(plan['R']); lay = plan['layers']
    out = os.path.join(os.path.dirname(a.plan), f'result_shard{a.shard}.jsonl')
    done = {json.loads(l)['x0'] for l in open(out)} if os.path.exists(out) else set()
    F = [e for e in sorted(plan['finals'], key=lambda e: -e['n_inv'])[a.shard::a.n_shard] if key(e['arch']) not in done]
    print(f'[swap_v2] {len(F)} finals to search (shard {a.shard}/{a.n_shard})', flush=True)
    if not F:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])

    def obj(x):
        _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = np.array(_ue.PER_SEQ); _ue.PER_SEQ = None; return v

    for e in F:
        x0 = e['arch']; q0 = obj(x0); c, steps, n_eval = search(x0, q0, obj, R, lay, e['n_inv'])
        fl, D = flagged(obj(c), q0) if steps else (False, 0.0)
        row = dict(x0=key(x0), at=e['at'], v2=c, n_swap=sum(not t['flag'] for t in steps), n_eval=n_eval, n_inv=e['n_inv'], D=D,
                   obj0=float(q0.mean()), steps=steps)
        open(out, 'a').write(json.dumps(row) + '\n')
        print(f"[swap_v2] {e['at']}: {row['n_swap']} swaps kept / {n_eval} evals (n_inv {e['n_inv']}), final D {D:+.2f}%", flush=True)


def search(x0, q0, obj, R, lay, n_inv):
    c = copy.deepcopy(x0); tried, rej, steps, n_eval = set(), set(), [], 0
    while n_eval < n_inv:
        w = c['q']['w']; s = {l: (w[QN][l] + w[KN][l], w[KN][l]) for l in lay}
        C = sorted(((R[i] - R[j]) * (s[j][0] - s[i][0]), (R[i] - R[j]) * (s[j][1] - s[i][1]), i, j)
                   for i in lay for j in lay if R[i] > R[j] and s[i] < s[j])[::-1]
        kept = False
        for g, gk, i, j in C:
            y = copy.deepcopy(c); wy = y['q']['w']
            wy[QN][i], wy[KN][i], wy[QN][j], wy[KN][j] = w[QN][j], w[KN][j], w[QN][i], w[KN][i]
            if key(y) in tried or (i, j, s[i], s[j]) in rej: continue
            tried.add(key(y)); n_eval += 1; fl, D = flagged(obj(y), q0)
            steps.append(dict(i=i, j=j, g=float(g), gk=float(gk), D=D, flag=fl))
            if not fl:
                c = y; kept = True; break
            rej.add((i, j, s[i], s[j]))                 # a flagged move is not retried on a later config (D only accumulates)
            if n_eval >= n_inv: break
        if not kept: break
    return c, steps, n_eval

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shard', type=int, default=1)
    p.add_argument('--awq_table', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--model_name', required=True)
    p.add_argument('--config', required=True)
    main(p.parse_args())
