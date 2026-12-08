"""INDIFFERENCE-SET CANDIDATE -- GPU side of PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (40) (rule fixed 10-31 before any
value; plan / pools from cpu_jobs/actquant_twin/indiff_arm.py MODE=plan / mk).
Why: item (38) decided INDIFFERENT -- MCKP-FP16's config is inside the stage-2 4K objective's document noise of our final at 11 of
the 12 budgets where it beats our final on RULER, so a choice inside that noise set can reach it; the candidate is the member of the
set that maximises the length-priced axis (item (40): weight bits, from the cache-averaging argument of item (38)).
Method (same for every model, length and budget): plan entry = the final x0 and the selection box's members whose axis value exceeds
x0's, in decreasing axis order (ties: lower stored J). Walk the order; the first member NOT flagged against x0 is the candidate
(flagged iff the 2.5th percentile of D = 100 ln(mean obj / mean obj(x0)) over 2000 paired bootstrap draws of the 16 regret documents,
seed 0, is > 0: the guard of item (31)); no member passes -> no candidate. Objective = the guard's (regret-16 gov, st128 / pp512),
one GPU type (A5000, as the guard).
    python tests/axis_first.py --plan <plan.json> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
    (sbatch/actquant/awq_table.sh script mode)"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = lambda x: json.dumps(x, sort_keys=True)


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
    plan = json.load(open(a.plan)); P = plan['protocol']
    out = os.path.join(os.path.dirname(a.plan), f'result_shard{a.shard}.jsonl')
    done = {(r['L'], r['budget']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    E = [e for e in plan['entries'][a.shard::a.n_shard] if (e['L'], e['budget']) not in done]
    print(f'[axis_first] {len(E)} budgets to search (shard {a.shard}/{a.n_shard})', flush=True)
    if not E:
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
    cache = {}

    def obj(x):
        k = key(x)
        if k not in cache:
            _ue.PER_SEQ = []
            ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
            cache[k] = np.array(_ue.PER_SEQ); _ue.PER_SEQ = None
        return cache[k]

    for e in E:
        q0 = obj(e['final']); cand, steps = None, []
        for y in e['order']:
            fl, D = flagged(obj(y), q0); steps.append(dict(D=D, flag=fl))
            if not fl:
                cand = y; break
        row = dict(L=e['L'], budget=e['budget'], final=key(e['final']), cand=cand, n_eval=len(steps), n_order=len(e['order']),
                   D=steps[-1]['D'] if cand is not None else None, steps=steps, obj0=float(q0.mean()), per_doc0=q0.tolist(),
                   per_doc=obj(cand).tolist() if cand is not None else None)
        open(out, 'a').write(json.dumps(row) + '\n')
        print(f"[axis_first] {e['L']} {e['budget']}: {'candidate after %d evals, D %+.2f%%' % (len(steps), row['D']) if cand is not None else 'no unflagged member (%d evals)' % len(steps)}", flush=True)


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
