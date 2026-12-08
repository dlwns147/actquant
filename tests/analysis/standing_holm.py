# 11-30 17:3x MULTIPLICITY CHECK (copy of standing_ci.py + bootstrap two-sided p and Holm over the 10 budgets per model x baseline). PER-BUDGET STANDING WITH PAIRED ITEM-BOOTSTRAP CIs (verdict = 8 HELMET / LongBench families at 16K, both models, A100 rows).
# ours = s0le (plain-J stage-2 pick); baselines = knapsack-FP16 and grid. Macro = mean of the 8 family means, items paired by input hash,
# 2000 bootstrap draws over items within each task. Success criterion (memory): better or similar (CI includes 0) at every budget.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    print(f'== {m}: ours (s0le) minus baseline, 8-family macro [95 % CI] | per family')
    for nm in ('knapsack', 'grid'):
        D, fi = A[nm]; W = L = 0; PV = []
        for b in range(10):
            I0 = items(S0[0], b); I1 = items(D, fi(b))
            if I0 is None or I1 is None: print(f'  b{b} {nm}: missing'); continue
            ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in I0}
            dif = {t: np.array([I0[t][k][0] - I1[t][k][0] for k in ks[t]]) for t in ks}
            fam = lambda rs=None: np.array([np.mean([np.mean(dif[t] if rs is None else dif[t][rs[t]]) for t in ts]) for ts in FAM.values()])
            d = fam(); B = []
            for _ in range(2000):
                rs = {t: rng.integers(0, len(dif[t]), len(dif[t])) for t in dif}; B.append(fam(rs).mean())
            lo, hi = np.percentile(B, [2.5, 97.5]); B = np.array(B); PV.append((b, d.mean(), min(1.0, 2 * min((B <= 0).mean(), (B >= 0).mean()) + 1 / len(B)))); tag = 'WIN' if lo > 0 else 'LOSS' if hi < 0 else 'tie'; W += tag == 'WIN'; L += tag == 'LOSS'
            a0, _ = arch(S0[0], b); mem = get_net_info(a0, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 if 'get_net_info' in dir() and 'cfg' in dir() else float('nan')
            print(f'  b{b} vs {nm:8s}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] {tag:4s} | ' + ' '.join(f'{f} {x:+.1f}' for f, x in zip(FAM, d)))
        print(f'  -> vs {nm}: WIN {W}, LOSS {L}, tie {10 - W - L}'); o = sorted(PV, key=lambda x: x[2]); k = len(o); hm = 0
        for r_, (bb, dd, pp) in enumerate(o):
            ad = max(hm, min(1.0, (k - r_) * pp)); hm = ad; print(f'     Holm: b{bb} d {dd:+.2f} p {pp:.4f} adjusted {ad:.4f}' + (' *' if ad < 0.05 else ''))
