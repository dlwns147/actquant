"""PAIR SEARCH -- a stage 2 that searches the JOINT CONFIGS OF THE STAGE-1 RESULTS (user, 2026-09-27).

Why (finding 96): the per-layer stage-2 search loses to a plain anchor grid on its own objective,
because it mostly explores recombinations of blocks from the truncated stage-1 fronts. The grid
wins by pairing WHOLE stage-1 configs, including high-KV ones. This searches that pair space
properly instead of sampling a fixed 17 x 13 lattice of it:

  universe   every (W_i, KV_j) with W_i from the W-axis stage-1 archive and KV_j from the KV-axis
             archive (whole configs; both re-scored on smargin). Llama ~4k x 2k = 8M pairs.
  memory     exact and additive: mem(i, j) = weight_mem(W_i) + cache_mem(KV_j) (disjoint parts of
             utils.func.compute_memory), so the deployment budget is known for every pair.
  surrogate  log L(i, j) ~ ridge over (log L_W(i), log L_KV(j), their product, wbits, eff_kv,
             their squares) -- the stage-1 losses are measured features of every pair; fitted on
             the measured pairs (seed = the measured anchor grid) and refitted every round.
  rounds     per budget, the top-K predicted pairs in the budget window [0.98 B, 1.005 B] that are
             not yet measured (distinct W and KV configs), measured on smargin; 4 rounds.
  output     <out>/iter_<R>.stats = seed + every measured pair: post_search --second_expr picks the
             measured best per budget, exactly like the other arms.
It is budget-targeted (the deployment selection is by memory, not by a (wbits, eff_kv) front) and
its archive contains the grid, so on the proxy it can only match or beat it.

    python tests/pair_search.py --w_stats W.stats --kv_stats KV.stats --seed_stats grid.stats \
        --budgets <bytes...> --out <dir> [--rounds 4 --k 5]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(p):
    s = json.load(open(p)); seen, U = set(), []
    for e in s['archive'] + s.get('candidates', []):
        k = json.dumps(e[0], sort_keys=True)
        if k not in seen: seen.add(k); U.append(e)
    return s, U


def joint(w, kv):
    return {'q': {'w': w['q']['w'], 'k': kv['q']['k'], 'v': kv['q']['v']}, 'p': kv['p']}


def feats(lw, lk, cw, ck):
    a, b = np.log(lw), np.log(lk)
    return np.stack([np.ones_like(a), a, b, a * b, a * a, b * b, cw, ck, cw * ck, cw * cw, ck * ck], -1)


def fit(X, y, lam=1e-3):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X[:, 1:] - mu) / sd]
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn[:, 1:] - mu) / sd] @ w


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--w_stats', required=True); p.add_argument('--kv_stats', required=True)
    p.add_argument('--seed_stats', default='')
    p.add_argument('--budgets', type=float, nargs='+', required=True)
    p.add_argument('--window', type=float, nargs=2, default=[0.98, 1.005])
    p.add_argument('--rounds', type=int, default=4); p.add_argument('--k', type=int, default=5)
    p.add_argument('--out', required=True); p.add_argument('--awq_table', required=True)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--n_token', type=int, default=16384)
    a = p.parse_args()
    from utils.func import get_net_info, process_dtype
    config = json.load(open(a.config))[a.model_name]
    gs = {'w': 128, 'k': 128, 'v': 128}                       # = post_search init_run (memory)
    sw, W = load(a.w_stats); sk, K = load(a.kv_stats); proto = sw['protocol']
    ni = lambda arch: get_net_info(arch, config, gs, n_token=a.n_token, residual_length=128, attn_sink=8)
    ref_kv, ref_w = K[0][0], W[0][0]
    mem_ref = ni(joint(ref_w, ref_kv))['memory']
    mw = np.array([ni(joint(w[0], ref_kv))['memory'] for w in W]) - mem_ref   # weight part (relative)
    mk = np.array([ni(joint(ref_w, k[0]))['memory'] for k in K])              # cache part + ref weight
    lw = np.array([w[1] for w in W]); lk = np.array([k[1] for k in K])
    cw = np.array([w[2] for w in W]); ck = np.array([k[2] for k in K])
    print(f'[pair] W {len(W)} x KV {len(K)} = {len(W) * len(K):,} pairs; memory {(mw.min() + mk.min()) / 2**30:.2f}'
          f'-{(mw.max() + mk.max()) / 2**30:.2f} GiB', flush=True)
    wkey = {json.dumps(w[0]['q']['w'], sort_keys=True): i for i, w in enumerate(W)}
    kkey = {json.dumps([k[0]['q']['k'], k[0]['q']['v'], k[0]['p']], sort_keys=True): j for j, k in enumerate(K)}
    meas = {}                                                   # (i, j) -> loss
    if a.seed_stats:
        for e in load(a.seed_stats)[1]:
            i = wkey.get(json.dumps(e[0]['q']['w'], sort_keys=True))
            j = kkey.get(json.dumps([e[0]['q']['k'], e[0]['q']['v'], e[0]['p']], sort_keys=True))
            if i is not None and j is not None: meas[(i, j)] = e[1]
    print(f'[pair] seed: {len(meas)} measured pairs', flush=True)
    os.makedirs(a.out, exist_ok=True)
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    self_test(); enable_kv_rotation(parts='kv')
    acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
        seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=proto['n_sample'],
        datasets=[proto['dataset']], dtype=process_dtype('bfloat16'),
        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
        k_quant_scheme='channel', v_quant_scheme='token', loss_func=proto['loss_func'],
        last_tokens=proto['last_tokens'], awq_table=a.awq_table)
    order_w = np.argsort(mw)
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        ij = np.array(list(meas)); y = np.log(np.array([meas[tuple(x)] for x in ij]))
        f = fit(feats(lw[ij[:, 0]], lk[ij[:, 1]], cw[ij[:, 0]], ck[ij[:, 1]]), y)
        pr = f(feats(lw[ij[:, 0]], lk[ij[:, 1]], cw[ij[:, 0]], ck[ij[:, 1]]))
        print(f'[pair] round {r}: fit on {len(ij)} pairs, train rho '
              f'{np.corrcoef(pr, y)[0, 1]:.3f}', flush=True)
        batch = []
        for B in a.budgets:
            lo, hi = a.window[0] * B, a.window[1] * B
            cand = []                                          # (pred, i, j) in the window
            for j in range(len(K)):                            # W range that fits with KV_j
                s = np.searchsorted(mw[order_w], lo - mk[j]); e = np.searchsorted(mw[order_w], hi - mk[j], 'right')
                if e <= s: continue
                ii = order_w[s:e]
                pj = f(feats(lw[ii], np.full(len(ii), lk[j]), cw[ii], np.full(len(ii), ck[j])))
                top = np.argsort(pj)[:3]
                cand += [(pj[t], int(ii[t]), j) for t in top]
            cand.sort(); used_w, used_k, got = set(), set(), 0
            for pv, i, j in cand:
                if (i, j) in meas or (i, j) in batch or i in used_w or j in used_k: continue
                batch.append((i, j)); used_w.add(i); used_k.add(j); got += 1
                if got >= a.k: break
        print(f'[pair] round {r}: measuring {len(batch)} pairs', flush=True)
        for n, (i, j) in enumerate(batch):
            m, _ = ev.eval(acc, joint(W[i][0], K[j][0]), 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            meas[(i, j)] = float(list(m.values())[0])
        # per-budget best so far (measured), and what the round added
        best = []
        for B in a.budgets:
            ok = [(v, k) for k, v in meas.items() if mw[k[0]] + mk[k[1]] <= a.window[1] * B]
            best.append(min(ok)[0] if ok else np.nan)
        print(f'[pair] round {r} done in {time.time() - t0:.0f}s; best measured per budget: '
              + ' '.join('%.3f' % b for b in best), flush=True)
        rows = [[joint(W[i][0], K[j][0]), v, float(cw[i]), float(ck[j])] for (i, j), v in meas.items()]
        json.dump(dict(archive=rows, candidates=[], protocol=proto, iteration=r,
                       pair_search=dict(w_stats=a.w_stats, kv_stats=a.kv_stats, seed=a.seed_stats,
                                        budgets=a.budgets, k=a.k)),
                  open(os.path.join(a.out, f'iter_{r}.stats'), 'w'))
    open(os.path.join(a.out, 'results.txt'), 'w').write(f'pair search: {len(meas)} measured pairs\nTotal time: done\n')


if __name__ == '__main__':
    main()
