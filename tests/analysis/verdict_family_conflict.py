# 11-30 FAMILY CONFLICT ON THE VERDICT (judge-only read, chooses nothing). For every benchmarked arm config vs s0le (both models): per-family score
# differences (paired by input hash). How often do the 8 families agree in sign? Does the HELMET half predict the LongBench half? Leave-one-family-out:
# does the mean of the other 7 families predict the held-out family's sign? And per family, J's sign agreement. This bounds what ANY single
# benchmark-agnostic score can reach on the 8-family macro: if families disagree, the macro sign is a mixture choice, not a property of the config.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; ALL = []
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    Jr = {}
    for f in (f'save/taskstate/{m}_verdict.jsonl',):
        if os.path.exists(f): Jr = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f))}
    for b in range(10):
        a0, _ = arch(S0[0], b); I0 = items(S0[0], b)
        if I0 is None: continue
        for nm, (D, fi) in A.items():
            if not os.path.exists(D + '/archs.csv'): continue
            a, r = arch(D, fi(b))
            if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
            I = items(D, fi(b))
            if I is None: continue
            dF = {}
            for fm, ts in FAM.items():
                dt = []
                for t in ts:
                    c = set(I[t]) & set(I0[t]); dt.append(np.mean([I[t][k][0] - I0[t][k][0] for k in c]))
                dF[fm] = float(np.mean(dt))
            j1, j0 = Jr.get((D, str(fi(b)))), Jr.get((S0[0], str(b)))
            ALL.append(dict(m=m, b=b, arm=nm, dF=dF, dJ=None if j1 is None or j0 is None else j1 - j0))
F = list(ALL[0]['dF']); H = F[:4]; L = F[4:]
print(f'{len(ALL)} arm-vs-s0le configs (Qwen3 {sum(p["m"].startswith("Q") for p in ALL)}, Llama {sum(p["m"].startswith("L") for p in ALL)}); families {F}')
mac = np.array([np.mean(list(p['dF'].values())) for p in ALL]); big = np.abs(mac) > 0.5
D = np.array([[p['dF'][f] for f in F] for p in ALL])
nag = (np.sign(D) == np.sign(mac)[:, None]).sum(1)
print(f'  |macro| > 0.5: {big.sum()} configs; families agreeing with the macro sign: median {np.median(nag[big]):.0f} / 8, all 8 in {np.sum(nag[big] == 8)}, >= 6 in {np.sum(nag[big] >= 6)}')
hh, ll = D[:, :4].mean(1), D[:, 4:].mean(1); s = big & (np.abs(hh) > 0.25) & (np.abs(ll) > 0.25)
k = int(np.sum(np.sign(hh[s]) == np.sign(ll[s]))); print(f'  HELMET half vs LongBench half sign agreement (both |d| > 0.25): {k} / {s.sum()} = {k / max(s.sum(), 1):.2f} (p {binomtest(k, s.sum()).pvalue:.3f}); corr {np.corrcoef(hh, ll)[0, 1]:+.2f}')
print('  leave-one-family-out (other 7 families predict the held-out one, |held-out d| > 0.5) | J agreement with that family:')
tot = [0, 0]
for i, f in enumerate(F):
    rest = np.delete(D, i, 1).mean(1); sel = np.abs(D[:, i]) > 0.5; ok = np.sign(rest[sel]) == np.sign(D[sel, i]); tot[0] += ok.sum(); tot[1] += sel.sum()
    jj = [(p['dJ'] < 0) == (D[n, i] > 0) for n, p in enumerate(ALL) if sel[n] and p['dJ'] is not None]
    print(f'    {f:8s}: rest-of-verdict {ok.sum():3d} / {sel.sum():3d} = {ok.mean():.2f} | J {sum(jj):3d} / {len(jj):3d} = {np.mean(jj) if jj else float("nan"):.2f} | sd of d {D[:, i].std():.2f}')
print(f'  pooled leave-one-family-out: {tot[0]} / {tot[1]} = {tot[0] / tot[1]:.2f}')
jm = [(p['dJ'] < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and p['dJ'] is not None]
print(f'  J vs macro (|d| > 0.5): {sum(jm)} / {len(jm)} = {np.mean(jm):.2f}')
