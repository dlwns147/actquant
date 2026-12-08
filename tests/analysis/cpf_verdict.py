# 11-30 CPF SEARCH verdict (rule PROJECT.md 11-30 04:54): arm = cpfpick row where it differs from s0le, else s0le's row.
# Per budget: 8-family macro diff vs knapsack and vs s0le, paired item bootstrap CI (2000), Holm over 10 budgets; Wilcoxon over budgets vs s0le.
# Also token clues: mean generated tokens per family (arm vs s0le) on the differing rows.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); m = 'Qwen3-8B'
os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
CP = f'save/awq_table/2611301900_{m}_{T}_cpfpick'; R = {r['idx']: r for r in csv.DictReader(open(CP + '/archs.csv'))}
def arm(b):
    return (S0[0], b) if R[str(b)]['same_as_s0le'] == 'True' else (CP, b)
from scipy.stats import wilcoxon
for nm, (D, fi) in (('knapsack', A['knapsack']), ('s0le', S0)):
    print(f'== {m}: CPF arm minus {nm}, 8-family macro [95 % CI] | per family'); PV = []; W = L = 0; DS = []
    for b in range(10):
        Da, ia = arm(b); I0 = items(Da, ia); I1 = items(D, fi(b))
        if I0 is None or I1 is None: print(f'  b{b}: missing'); continue
        if nm == 's0le' and Da == S0[0]: print(f'  b{b}: same as s0le'); DS.append(0.0); continue
        ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in I0}
        dif = {t: np.array([I0[t][k][0] - I1[t][k][0] for k in ks[t]]) for t in ks}
        tok = {f: np.mean([np.mean([I0[t][k][1] - I1[t][k][1] for k in ks[t]]) for t in ts]) for f, ts in FAM.items()}
        fam = lambda rs=None: np.array([np.mean([np.mean(dif[t] if rs is None else dif[t][rs[t]]) for t in ts]) for ts in FAM.values()])
        d = fam(); B = np.array([fam({t: rng.integers(0, len(dif[t]), len(dif[t])) for t in dif}).mean() for _ in range(2000)])
        lo, hi = np.percentile(B, [2.5, 97.5]); p = min(1.0, 2 * min((B <= 0).mean(), (B >= 0).mean()) + 1 / len(B)); PV.append((b, d.mean(), p)); DS.append(d.mean())
        tag = 'WIN' if lo > 0 else 'LOSS' if hi < 0 else 'tie'; W += tag == 'WIN'; L += tag == 'LOSS'
        print(f"  b{b} {R[str(b)]['budget']} {'(s0le row)' if Da == S0[0] else '(CPF row) '}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] {tag:4s} | " + ' '.join(f'{f} {x:+.1f}' for f, x in zip(FAM, d)) + ' | dtok ' + ' '.join(f'{f[:3]} {x:+.1f}' for f, x in tok.items()))
    print(f'  -> WIN {W}, LOSS {L}'); o = sorted(PV, key=lambda x: x[2]); hm = 0
    for r_, (bb, dd, pp) in enumerate(o):
        ad = max(hm, min(1.0, (len(o) - r_) * pp)); hm = ad; print(f'     Holm: b{bb} d {dd:+.2f} p {pp:.4f} adj {ad:.4f}' + (' *' if ad < 0.05 else ''))
    if nm == 's0le' and len([x for x in DS if x != 0]) >= 2: print('  Wilcoxon over budgets (CPF - s0le):', wilcoxon(DS, zero_method='zsplit'))
