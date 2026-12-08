"""LENGTH-EMULATED 4K OBJECTIVE, V PATH -- GPU side of PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (42) (rule fixed 10-31 before
any value; plan / judge cpu_jobs/actquant_twin/emul_obj.py).
The stage-2 objective (smargin, regret-16 gov documents, st128 / pp512, the protocol in plan.json) measured per document, plain
(job L = 0) and with every V-cache quantization residual of layer l scaled by g_l(L): v' = v + g_l (Q(v) - v). Implemented as a wrapper
of model.KIVICache.fake_quant for the V scheme ('token'; K uses 'channel'), with the current layer set by KIVIFakeCache.update /
lazy_update; installed after the K / V rotation patch, so it scales the rotated residual in the original space. ThinK masks are applied
by the cache before and after the call, so pruned channels stay zero (pruning is not scaled). No repo file is modified.
Self-check at start: g = 1 must reproduce the plain per-document values exactly (fp32 residual), g = 0 must change them (wrapper
active; 14:33 fix: the first version computed the residual in bf16, which moved V by <= 1 ulp and changed the objective by up to
0.13 per document, so the check failed -- that 1-ulp probe is now reported as the objective's numerical sensitivity).
    python tests/emul_obj.py --plan <plan.json> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
    (sbatch/actquant/awq_table.sh script mode)"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = lambda x: json.dumps(x, sort_keys=True)
STATE = dict(layer=None, g=None)


def install():
    import model.KIVICache as KC
    orig = KC.fake_quant

    def fq(inp, *args, **kwargs):
        q = orig(inp, *args, **kwargs)
        along = args[2] if len(args) > 2 else kwargs.get('along', 'channel')
        if along == 'channel' and STATE.get('gk') is not None:     # item (50): the K path (K uses the 'channel' scheme)
            gk = STATE['gk'][STATE['layer']]
            return q if gk == 1.0 else (inp.float() + (q.float() - inp.float()) * gk).to(q.dtype)
        if STATE['g'] is None or along != 'token': return q
        g = STATE['g'][STATE['layer']]
        if STATE.get('ulp'): return inp + (q - inp)                 # probe: the same V up to bf16 rounding (<= 1 ulp)
        if g == 1.0: return q
        return (inp.float() + (q.float() - inp.float()) * g).to(q.dtype)   # fp32: g = 1 would give q exactly
    KC.fake_quant = fq
    for name, pos in (('update', 2), ('lazy_update', 0)):        # update(key, value, layer_idx, ...), lazy_update(layer_idx)
        f = getattr(KC.KIVIFakeCache, name)

        def w(self, *a, _f=f, _p=pos, **k):
            STATE['layer'] = a[_p] if len(a) > _p else k['layer_idx']
            return _f(self, *a, **k)
        setattr(KC.KIVIFakeCache, name, w)


def main(a):
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    out = os.path.join(os.path.dirname(a.plan), f'result_shard{a.shard}.jsonl')
    done = {(r['L'], r['cfg']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [(j['L'], j['g'], c) for j in plan['jobs'] for c in j['configs']]
    todo = [t for t in todo[a.shard::a.n_shard] if (t[0], t[2]) not in done]
    print(f'[emul_obj] {len(todo)} evaluations (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv'); install()
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])

    def obj(x, g):
        STATE['g'] = g; _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = np.array(_ue.PER_SEQ); _ue.PER_SEQ = None; STATE['g'] = None; return v

    x0 = json.loads(todo[0][2]); nl = len(x0['q']['v'])
    p0, p1, pz = obj(x0, None), obj(x0, [1.0] * nl), obj(x0, [0.0] * nl)
    STATE['ulp'] = True; pu = obj(x0, [1.0] * nl); STATE['ulp'] = False
    print(f'[emul_obj] self-check: plain {p0.mean():.6f} | g=1 {p1.mean():.6f} (max |diff| {np.abs(p0 - p1).max():.2e}) | g=0 {pz.mean():.6f}'
          f' | 1-ulp V {pu.mean():.6f} (D {100 * np.log(pu.mean() / p0.mean()):+.2f} %, max |doc diff| {np.abs(pu - p0).max():.3f})', flush=True)
    assert np.abs(p0 - p1).max() < 1e-6, 'g = 1 does not reproduce the plain objective'
    assert np.abs(pz - p0).max() > 0, 'g = 0 leaves the objective unchanged: the wrapper is not active'
    for L, g, c in todo:
        v = obj(json.loads(c), g)
        open(out, 'a').write(json.dumps(dict(L=L, cfg=c, per_doc=v.tolist())) + '\n')
    print('[emul_obj] done', flush=True)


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
