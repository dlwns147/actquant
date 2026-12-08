"""GUARD CALIBRATION UNDER NUMERICAL JITTER -- GPU side of PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (47) (rule fixed 10-31
before any value; judge cpu_jobs/actquant_twin/jitter_cal.py).
Why: item (44) found that a <= 1-ulp bf16 perturbation of the V cache moves the 4K objective by D -1.2 ... +2.4 %, the size of the
guard's flag threshold. If the guard (2.5th percentile of the 16-document paired bootstrap of D > 0) flags such null pairs more often
than its nominal 2.5 %, every noise-set decision built on it (items (31), (36), (38), (40)) treats numerical sensitivity as signal.
Measurement: for every config of a cand.stats (the item (38) sets: MCKP-FP16 picks and our finals, 30 budgets x 2 models), the
stage-2 objective per document twice: plain, and with the V-cache output replaced by inp + (Q(inp) - inp) in bf16 (the same values up
to <= 1 ulp; tests/emul_obj.py's wrapper in 'ulp' mode). Both rows are written; the judge forms the null pairs.
    python tests/jitter_cal.py --stats <cand.stats> --out <dir> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
    (sbatch/actquant/awq_table.sh script mode)"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
key = lambda x: json.dumps(x, sort_keys=True)


def main(a):
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    import emul_obj as E
    S = json.load(open(a.stats)); P = S['protocol']; U = list(dict.fromkeys(key(e[0]) for e in S['archive']))
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, f'jitter_shard{a.shard}.jsonl')
    done = {r['u'] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [u for u in range(len(U))[a.shard::a.n_shard] if u not in done]
    print(f'[jitter_cal] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv'); E.install()
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'],
        dense_logits_device='cpu')            # 16:28: Llama OOM'd on A5000 after 7 configs; teacher logits on the CPU as rescore --dense_cpu

    def obj(x, ulp):
        E.STATE['g'] = [1.0] * len(x['q']['v']) if ulp else None; E.STATE['ulp'] = ulp; _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = np.array(_ue.PER_SEQ); _ue.PER_SEQ = None; E.STATE['g'] = None; E.STATE['ulp'] = False; return v

    for u in todo:
        x = json.loads(U[u]); p, q = obj(x, False), obj(x, True)
        open(out, 'a').write(json.dumps(dict(u=u, plain=p.tolist(), ulp=q.tolist())) + '\n')
        print(f'[jitter_cal] u {u}: D {100 * np.log(q.mean() / p.mean()):+.2f} %', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('stats', 'out', 'awq_table', 'model_path', 'model_name', 'config'): p.add_argument(f'--{k}', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shard', type=int, default=1)
    main(p.parse_args())
