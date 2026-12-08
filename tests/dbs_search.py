"""DECOMPOSED BUDGET SEARCH (DBS) -- a principled stage 2 (user, 2026-09-27: "the current second
stage is naively implemented, not the optimal search algorithm").

What the naive stage 2 does: NSGA-II over a 288-gene genome with an RBF surrogate on the raw genome,
targeting a 2-D (wbits, eff_kvbits) front, with a random DOE. What the problem actually has:
  * memory is EXACTLY additive over modules (verified to 0 bytes) and the budget is 1-D memory;
  * each axis is near-additive over modules: a ridge model on per-module option indicators,
    fitted on the stage-1 archive, predicts smargin with test R2 0.997-1.000 and within-budget rank
    rho 0.95-0.98 (Llama/Qwen, W and KV);
  * the W x KV interaction is low-dimensional (v5: main effects 98 %), but NOT additive at low
    budgets (MCKP's failure, 93) -- it has to be LEARNED from joint measurements.
So DBS decomposes exactly along that structure:
  1. per-axis surrogates f_W, f_KV: ridge on option indicators (log smargin), fitted on the
     stage-1 archives (thousands of real measurements per axis);
  2. per-axis DP (multiple-choice knapsack) on f with exact per-module memory costs -> the
     per-axis optimal allocation at every memory level (not limited to configs the stage-1 search
     happened to visit, unlike the grid / pair search);
  3. joint link: log L_joint ~ quadratic(f_W(w), f_KV(kv)), fitted on measured JOINT configs
     (seed = grid + pair search) and refitted each round;
  4. BUDGET-AGNOSTIC (user, 2026-09-27: stage 2 must not target the evaluation budgets): the
     candidates are the product of the two per-axis DP curves, i.e. points of the
     (wbits, eff_kvbits) plane -- context-length-agnostic, like the rest of stage 2. Each round
     stratifies that plane into n_bins x n_bins equal cells over its full range and measures the
     best-predicted unmeasured candidate of every cell; the link h is refitted in between;
  5. output: seed + measured, archive rows [arch, loss, wbits, eff_kvbits] -> post_search selects
     per budget afterwards, exactly like every other arm.

    python tests/dbs_search.py --w_stats W.stats --kv_stats KV.stats --seed_stats S.stats \
        --budgets <bytes...> --out <dir>
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KV_OPTS = [(b, g, p) for b in (2, 3, 4) for g in ((32, 64, 128) if b < 4 else (128,)) for p in (0, 16, 32, 48, 64)]


def load(p):
    s = json.load(open(p)); seen, U = set(), []
    for e in s['archive'] + s.get('candidates', []):
        k = json.dumps(e[0], sort_keys=True)
        if k not in seen: seen.add(k); U.append(e)
    return s, U


class Axis:
    """Additive surrogate over modules: option one-hot (drop the max-quality option) -> log loss."""
    def __init__(self, mods, opts, get, lam=3.0):
        self.mods, self.opts, self.get, self.lam = mods, opts, get, lam  # get(arch, m) -> option

    def enc(self, arch):
        x = np.zeros((len(self.mods), len(self.opts)))
        for mi, m in enumerate(self.mods):
            x[mi, self.opts.index(self.get(arch, m))] = 1
        return x.ravel()

    def fit(self, archs, y):
        X = np.array([self.enc(a) for a in archs]); t = np.log(y)
        self.mu = X.mean(0); Xc = X - self.mu
        self.w = np.linalg.solve(Xc.T @ Xc + self.lam * np.eye(X.shape[1]), Xc.T @ (t - t.mean()))
        self.b = t.mean() - self.mu @ self.w
        self.coef = self.w.reshape(len(self.mods), len(self.opts))
        return self

    def monotone(self, worse):
        """Project so a higher-quality option never predicts MORE loss than one it dominates.
        The stage-1 losses saturate at high bits (87, 92), so the raw fit is flat or even inverted
        there, and the DP curve would stop short of the all-max config (coverage, again).
        worse[o] = options that o dominates (strictly lower quality)."""
        order = sorted(range(len(self.opts)), key=lambda o: len(worse[o]))
        for o in order:
            if worse[o]:
                self.coef[:, o] = np.minimum(self.coef[:, o], self.coef[:, worse[o]].min(1))
        self.w = self.coef.ravel(); self.b = self.b   # b unchanged (mean offset)
        return self

    def pred(self, arch):
        return float(np.exp(self.enc(arch) @ self.w + self.b))


def dp(coef, cost, res, lo, hi):
    """min sum coef[m, o] s.t. sum cost[m, o] in budget grid; returns {level: (value, choice)} curve."""
    nm, no = coef.shape
    c = np.round((cost - cost.min(1, keepdims=True)) / res).astype(int)      # relative cost units
    base = cost.min(1).sum()
    cap = int(np.ceil((hi - base) / res)) + 1
    INF = 1e18; V = np.full(cap + 1, INF); V[0] = 0.0
    back = np.zeros((nm, cap + 1), dtype=np.int16)
    for m in range(nm):
        NV = np.full(cap + 1, INF); nb = np.zeros(cap + 1, dtype=np.int16)
        for o in range(no):
            s = c[m, o]
            if s > cap: continue
            cand = np.full(cap + 1, INF); cand[s:] = V[:cap + 1 - s] + coef[m, o]
            better = cand < NV; NV[better] = cand[better]; nb[better] = o
        V = NV; back[m] = nb
    curve = []
    best = INF; last = -1e18
    for lvl in range(cap + 1):                      # non-increasing envelope over memory (ties kept,
        if V[lvl] <= best + 1e-12 and base + lvl * res >= lo and (   # thinned to one per 4 res)
                V[lvl] < best - 1e-12 or lvl - last >= 4 or lvl == cap):
            best = min(best, V[lvl]); last = lvl
            ch = np.zeros(nm, dtype=int); l = lvl
            for m in range(nm - 1, -1, -1):
                o = back[m, l]; ch[m] = o; l -= c[m, o]
            curve.append((base + lvl * res, V[lvl], ch))
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--w_stats', required=True); p.add_argument('--kv_stats', required=True)
    p.add_argument('--seed_stats', required=True)
    p.add_argument('--budgets', type=float, nargs='*', default=[], help='REPORTING only (never used to pick)')
    p.add_argument('--window', type=float, nargs=2, default=[0.98, 1.005])
    p.add_argument('--rounds', type=int, default=3); p.add_argument('--n_bins', type=int, default=10)
    p.add_argument('--res_mib', type=float, default=1.0)
    p.add_argument('--out', required=True); p.add_argument('--awq_table', required=True)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--n_token', type=int, default=16384)
    p.add_argument('--dry', action='store_true', help='fit + DP + predicted picks only (no GPU)')
    a = p.parse_args()
    from utils.func import get_net_info
    config = json.load(open(a.config))[a.model_name]
    gs = {'w': 128, 'k': 128, 'v': 128}
    mem = lambda arch: get_net_info(arch, config, gs, n_token=a.n_token, residual_length=128, attn_sink=8)['memory']
    sw, W = load(a.w_stats); sk, K = load(a.kv_stats); ss, S = load(a.seed_stats); proto = sw['protocol']
    lin = list(W[0][0]['q']['w'].keys()); nl = len(W[0][0]['q']['w'][lin[0]]); L = len(K[0][0]['q']['k'])
    wm = [(k, l) for k in lin for l in range(nl)]
    km = [(t, l) for t in ('k', 'v') for l in range(L)]
    fw = Axis(wm, [2, 3, 4], lambda ar, m: ar['q']['w'][m[0]][m[1]]).fit([e[0] for e in W], np.array([e[1] for e in W]))
    fk = Axis(km, KV_OPTS, lambda ar, m: (ar['q'][m[0]][m[1]][0], ar['q'][m[0]][m[1]][1], ar['p'][m[0]][m[1]])) \
        .fit([e[0] for e in K], np.array([e[1] for e in K]))
    fw.monotone({0: [], 1: [0], 2: [0, 1]})
    dom = lambda o, q: (o != q and KV_OPTS[o][0] >= KV_OPTS[q][0] and KV_OPTS[o][1] <= KV_OPTS[q][1]
                        and KV_OPTS[o][2] <= KV_OPTS[q][2])
    fk.monotone({o: [q for q in range(len(KV_OPTS)) if dom(o, q)] for o in range(len(KV_OPTS))})
    # exact per-module memory costs around a reference (memory is additive per module, verified)
    ref = copy.deepcopy(S[0][0])
    for k in ref['q']['w']: ref['q']['w'][k] = [4] * nl
    for t in ('k', 'v'):
        ref['q'][t] = [[4, 128] for _ in range(L)]; ref['p'][t] = [0] * L
    m0 = mem(ref)
    cw = np.zeros((len(wm), 3))
    for mi, (k, l) in enumerate(wm):
        for oi, b in enumerate([2, 3, 4]):
            ar = copy.deepcopy(ref); ar['q']['w'][k][l] = b; cw[mi, oi] = mem(ar) - m0
    ck = np.zeros((len(km), len(KV_OPTS)))
    for mi, (t, l) in enumerate(km):
        for oi, (b, g, pr) in enumerate(KV_OPTS):
            ar = copy.deepcopy(ref); ar['q'][t][l] = [b, g]; ar['p'][t][l] = pr; ck[mi, oi] = mem(ar) - m0
    res = a.res_mib * 2 ** 20
    cur_w = dp(fw.coef, cw, res, -1e18, 0.0)          # full per-axis curves: up to the all-max config
    cur_k = dp(fk.coef, ck, res, -1e18, 0.0)
    print(f'[dbs] W curve {len(cur_w)} pts, KV curve {len(cur_k)} pts', flush=True)

    def build(chw, chk):
        ar = copy.deepcopy(ref)
        for mi, (k, l) in enumerate(wm): ar['q']['w'][k][l] = [2, 3, 4][chw[mi]]
        for mi, (t, l) in enumerate(km):
            b, g, pr = KV_OPTS[chk[mi]]; ar['q'][t][l] = [b, g]; ar['p'][t][l] = pr
        return ar
    # joint link on measured joint configs (seed = grid + pair search)
    meas = {json.dumps(e[0], sort_keys=True): (e[0], e[1]) for e in S}
    def feats(u, v):
        a_, b_ = np.log(u), np.log(v)
        return np.stack([np.ones_like(a_), a_, b_, a_ * b_, a_ * a_, b_ * b_], -1)
    def fit_h():
        ar = [x[0] for x in meas.values()]; y = np.log([x[1] for x in meas.values()])
        X = feats(np.array([fw.pred(x) for x in ar]), np.array([fk.pred(x) for x in ar]))
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        r = np.corrcoef(X @ w, y)[0, 1]
        return (lambda u, v: np.exp(feats(u, v) @ w)), r
    vw = np.exp(np.array([x[1] for x in cur_w]) + fw.b); vk = np.exp(np.array([x[1] for x in cur_k]) + fk.b)
    # (wbits, eff_kvbits) of every curve point -- the context-agnostic stage-2 coordinates
    ww = np.array([get_net_info(build(x[2], cur_k[-1][2]), config, gs)['wbits'] for x in cur_w])
    kk = np.array([get_net_info(build(cur_w[-1][2], x[2]), config, gs)['eff_kvbits'] for x in cur_k])
    gw = np.linspace(ww.min(), ww.max() + 1e-9, a.n_bins + 1); gk = np.linspace(kk.min(), kk.max() + 1e-9, a.n_bins + 1)
    bw = np.clip(np.searchsorted(gw, ww, 'right') - 1, 0, a.n_bins - 1)
    bk = np.clip(np.searchsorted(gk, kk, 'right') - 1, 0, a.n_bins - 1)
    print(f'[dbs] plane: wbits {ww.min():.2f}-{ww.max():.2f}, eff_kv {kk.min():.2f}-{kk.max():.2f}, '
          f'{a.n_bins}x{a.n_bins} cells', flush=True)
    ev = acc = None
    if not a.dry:
        from accelerate import Accelerator
        from evaluator import LlamaEvaluator
        from model.kv_rotation import enable_kv_rotation, self_test
        from utils.func import process_dtype
        self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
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
    os.makedirs(a.out, exist_ok=True)
    for r in range(1, a.rounds + 1):
        t0 = time.time(); h, rho = fit_h()
        print(f'[dbs] round {r}: link fit on {len(meas)} joint configs, r {rho:.3f}', flush=True)
        batch = []
        for cw_ in range(a.n_bins):                     # one candidate per (wbits, eff_kv) cell
            iw = np.where(bw == cw_)[0]
            for ck_ in range(a.n_bins):
                ik = np.where(bk == ck_)[0]
                if not len(iw) or not len(ik): continue
                pr = h(vw[iw][:, None].repeat(len(ik), 1).ravel(), np.tile(vk[ik], len(iw)))
                for o in np.argsort(pr):
                    i, j = iw[o // len(ik)], ik[o % len(ik)]
                    ar = build(cur_w[i][2], cur_k[j][2]); key = json.dumps(ar, sort_keys=True)
                    if key in meas: continue
                    batch.append(ar); break
        print(f'[dbs] round {r}: {len(batch)} cells to measure', flush=True)
        if a.dry:
            print(f'[dbs] dry run: {len(batch)} candidates'); return
        for ar in batch:
            m, _ = ev.eval(acc, ar, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            meas[json.dumps(ar, sort_keys=True)] = (ar, float(list(m.values())[0]))
        rows = []
        for ar, y in meas.values():
            ni = get_net_info(ar, config, gs, n_token=0)
            rows.append([ar, y, ni['wbits'], ni['eff_kvbits']])
        json.dump(dict(archive=rows, candidates=[], protocol=proto, iteration=r,
                       dbs=dict(seed=a.seed_stats, budgets=a.budgets)), open(os.path.join(a.out, f'iter_{r}.stats'), 'w'))
        best = []
        for B in a.budgets:
            v = [y for ar, y in meas.values() if mem(ar) <= a.window[1] * B]
            best.append(min(v) if v else np.nan)
        print(f'[dbs] round {r} ({len(batch)} measured, {time.time() - t0:.0f}s) best per budget: '
              + ' '.join('%.3f' % b for b in best), flush=True)
    open(os.path.join(a.out, 'results.txt'), 'w').write(f'dbs: {len(meas)} measured joint configs\nTotal time: done\n')


if __name__ == '__main__':
    main()
