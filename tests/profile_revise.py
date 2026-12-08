"""PER-LAYER PROFILE REVISION ON THE STAGE-2 OBJECTIVE (PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (60)).
Why: item (59) -- at equal memory the stage-2 objective prefers MCKP's per-layer attention profile to the best stage-1 member of
the same cost at 9 / 17 matched Llama cells (+13 cells where stage 1 has no member at that cost), and the stage-1 objective (FP16
background) ranks the same pair the OTHER way (+16 to +27 %): stage 1 fixes each part's per-layer profile under a background the
deployed config does not have, and stage 2 only combines part totals, so it can never revise a profile. This is the block-
coordinate step that revises it, on the stage-2 objective itself, with every memory term held exactly.
Search (one per config, same for every model / length / budget): (1 + lambda) evolution with EvoPress-style level-switch mutation
(arXiv 2410.14649) -- an offspring applies 1 or 2 switches, each = one weight linear type (q / k / v / o / gate / up / down), one
layer up one level and another layer down one level (2 / 3 / 4 bits) -> same numel, so weight memory and every KV term are
unchanged; parent = the incumbent, replaced by the best offspring of a generation when its objective (mean over the stage-2
documents) is lower. Global settings: lambda 16, 12 generations (193 evaluations per config).
    python tests/profile_revise.py --plan <plan.json> --shard s --n_shard n --out <dir> [--doc_ids ... --n_sample 128]
plan.json: {"protocol": {...}, "entries": [{"id": ..., "arch": {...}}, ...]}; writes <out>/revise_shard<s>.jsonl, one row per
entry: incumbent trajectory, the revised arch and its per-document objective next to the start's."""
import argparse, json, os, sys, copy, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIN = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def mutate(x, rg, n_sw, lo=2, hi=4):
    y = copy.deepcopy(x)
    for _ in range(n_sw):
        for _try in range(100):
            lin = LIN[rg.integers(len(LIN))]; b = y['q']['w'][lin]
            up = [i for i, v in enumerate(b) if v < hi]; dn = [i for i, v in enumerate(b) if v > lo]
            if not up or not dn: continue
            i, j = up[rg.integers(len(up))], dn[rg.integers(len(dn))]
            if i == j: continue
            b[i] += 1; b[j] -= 1; break
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True); p.add_argument('--out', required=True)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--n_shard', type=int, default=1)
    p.add_argument('--lam', type=int, default=16); p.add_argument('--gens', type=int, default=12)
    p.add_argument('--doc_ids', type=int, nargs='*', default=[]); p.add_argument('--n_sample', type=int, default=0)
    p.add_argument('--awq_table', default=None); p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct'); p.add_argument('--config', default='config/llama.json')
    p.add_argument('--rope_yarn', type=float, default=0.0)
    a = p.parse_args()
    P = json.load(open(a.plan)); proto = P['protocol']; E = P['entries'][a.shard::a.n_shard]
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, f'revise_shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(path)} if os.path.exists(path) else set()
    E = [e for e in E if e['id'] not in done]
    print(f'[revise] {len(E)} configs (shard {a.shard}/{a.n_shard}), lambda {a.lam}, generations {a.gens}', flush=True)
    if not E: return
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    self_test(); enable_kv_rotation(parts='kv')
    if a.rope_yarn:
        import utils.func as _uf
        _uf.ROPE_YARN = float(a.rope_yarn)
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator()
    ev = LlamaEvaluator(                                  # = tests/rescore_archive.py --axis joint (the guard's evaluator)
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'],
        n_sample=a.n_sample or proto['n_sample'], datasets=[proto['dataset']], dtype=process_dtype('bfloat16'),
        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=proto['loss_func'], last_tokens=proto['last_tokens'], awq_table=a.awq_table, doc_ids=a.doc_ids or None,
        dense_logits_device='cpu')

    def J(x):
        _ue.PER_SEQ = []
        m, _ = ev.eval(acc, x, 'loss', loss_func=proto['loss_func'], stride=proto['stride'], prefill_prompt=proto['prefill_prompt'],
                       score=proto.get('score', 'last'))
        d = list(_ue.PER_SEQ); _ue.PER_SEQ = None
        return float(list(m.values())[0]), d

    with open(path, 'a') as f:
        for e in E:
            rg = np.random.default_rng(zlib.crc32(str(e['id']).encode()))   # stable across processes (hash() is salted)
            x0 = e['arch']; j0, d0 = J(x0); best, jb, db = x0, j0, d0; traj = [j0]; n_eval = 1
            for g in range(a.gens):
                kids = [mutate(best, rg, 1 + int(rg.integers(2))) for _ in range(a.lam)]
                res = [J(k) for k in kids]; n_eval += len(kids)
                i = int(np.argmin([r[0] for r in res]))
                if res[i][0] < jb: best, jb, db = kids[i], res[i][0], res[i][1]
                traj.append(jb)
                print(f'[revise] {e["id"]} gen {g + 1}/{a.gens}: incumbent {jb:.4f} (start {j0:.4f}, {100 * np.log(jb / j0):+.2f} %)', flush=True)
            f.write(json.dumps(dict(id=e['id'], start=j0, start_per_doc=d0, revised=jb, revised_per_doc=db, traj=traj, n_eval=n_eval,
                                    changed=json.dumps(best, sort_keys=True) != json.dumps(x0, sort_keys=True), arch=best)) + '\n'); f.flush()


if __name__ == '__main__':
    main()
