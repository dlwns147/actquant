"""HOW MUCH OF THE 4K OBJECTIVE IS THE KV CACHE? -- GPU side of PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (50) (rule fixed
10-31 before any value; judge cpu_jobs/actquant_twin/kshare.py).
Why: item (46) decided the V-path length emulation FAILS because the V-cache quantization error is only 1-3 % of the stage-2 4K
objective; its registered consequence names the K path / weight side. Before building a K-path emulation, measure whether the
objective sees the K cache at all. For every config of a cand.stats (the item (38) sets: MCKP-FP16 picks and our finals, 30 budgets x
2 models), the objective per document four times: plain; K-cache quantization residual removed (Q(k) -> k for the quantized tokens,
ThinK channels still pruned); V-cache residual removed; both removed (tests/emul_obj.py's wrapper: 'channel' scheme = K, 'token' = V).
    python tests/kshare.py --stats <cand.stats> --out <dir> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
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
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, f'kshare_shard{a.shard}.jsonl')
    done = {r['u'] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [u for u in range(len(U))[a.shard::a.n_shard] if u not in done]
    print(f'[kshare] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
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
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'], dense_logits_device='cpu')

    def obj(x, k0, v0):
        n = len(x['q']['v']); E.STATE['gk'] = [0.0] * n if k0 else None; E.STATE['g'] = [0.0] * n if v0 else None; _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = np.array(_ue.PER_SEQ); _ue.PER_SEQ = None; E.STATE['gk'] = None; E.STATE['g'] = None; return v

    for u in todo:
        x = json.loads(U[u]); r = dict(u=u, plain=obj(x, False, False).tolist(), k0=obj(x, True, False).tolist(),
                                        v0=obj(x, False, True).tolist(), kv0=obj(x, True, True).tolist())
        open(out, 'a').write(json.dumps(r) + '\n')
        f = lambda k: 100 * np.log(np.mean(r[k]) / np.mean(r['plain']))
        print(f"[kshare] u {u}: K removed {f('k0'):+.2f} % | V removed {f('v0'):+.2f} % | both {f('kv0'):+.2f} %", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('stats', 'out', 'awq_table', 'model_path', 'model_name', 'config'): p.add_argument(f'--{k}', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shard', type=int, default=1)
    main(p.parse_args())
