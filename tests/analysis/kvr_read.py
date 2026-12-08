# 11-30 KVR READ (registered PROJECT.md 11-30 02:25; built from verdict_family_conflict.py). FAMILY CONFLICT ON THE VERDICT (judge-only read, chooses nothing). For every benchmarked arm config vs s0le (both models): per-family score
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
    Jr, Kr = {}, {}
    f = f'save/kvr/{m}_verdict.jsonl'
    if os.path.exists(f): Kr = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))}
    Jr = {k: x['J'] for k, x in Kr.items()}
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
            k1, k0 = Kr.get((D, str(fi(b)))), Kr.get((S0[0], str(b)))
            dk = None if k1 is None or k0 is None else {s: k1[s] - k0[s] for s in ('KVR', 'KVR_jsd')} | {'em': k0['em'] - k1['em']}
            ALL.append(dict(m=m, b=b, arm=nm, dF=dF, dJ=None if j1 is None or j0 is None else j1 - j0, dK=dk, lJ=None if j1 is None or j0 is None else float(np.log(j1) - np.log(j0))))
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

print('== KVR vs J (lower KVR / KVR_jsd / higher em = better; same runs for J)')
for sc in ('J', 'KVR', 'KVR_jsd', 'em'):
    get = (lambda p: p['dJ']) if sc == 'J' else (lambda p, sc=sc: None if p['dK'] is None else p['dK'][sc])
    mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and get(p) is not None and get(p) != 0]
    per = []
    for i, f in enumerate(F):
        sel = [(get(p) < 0) == (D[n, i] > 0) for n, p in enumerate(ALL) if abs(D[n, i]) > 0.5 and get(p) is not None and get(p) != 0]; per.append(f'{f} {np.mean(sel):.2f} ({len(sel)})')
    print(f'  {sc:7s}: macro {sum(mm)} / {len(mm)} = {np.mean(mm):.2f} (p {binomtest(sum(mm), len(mm)).pvalue:.3f}) | ' + ' '.join(per))
for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    for sc in ('J', 'KVR'):
        get = (lambda p: p['dJ']) if sc == 'J' else (lambda p: None if p['dK'] is None else p['dK']['KVR'])
        mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and p['m'] == mo and get(p) is not None]
        rr = [(get(p) < 0) == (D[n, 0] > 0) for n, p in enumerate(ALL) if abs(D[n, 0]) > 0.5 and p['m'] == mo and get(p) is not None]
        print(f'  {mo:22s} {sc:4s}: macro {np.mean(mm):.2f} ({len(mm)}) Recall {np.mean(rr):.2f} ({len(rr)})')
X = [(p['dJ'], p['dK']['KVR'], mac[n], D[n, 0]) for n, p in enumerate(ALL) if p['dK'] is not None and p['dJ'] is not None]
if X:
    X = np.array(X); print(f'  corr over configs: dJ-dKVR {np.corrcoef(X[:, 0], X[:, 1])[0, 1]:+.2f} | dKVR-macro {np.corrcoef(X[:, 1], X[:, 2])[0, 1]:+.2f} dJ-macro {np.corrcoef(X[:, 0], X[:, 2])[0, 1]:+.2f} | dKVR-Recall {np.corrcoef(X[:, 1], X[:, 3])[0, 1]:+.2f} dJ-Recall {np.corrcoef(X[:, 0], X[:, 3])[0, 1]:+.2f}')
# ---- 11-30 03:29 registered J + KVR combination C (weights from each model's MAD testbed rows only) ----
ST = {}
for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    Mr = [json.loads(l) for l in open(f'save/kvr/{mo}_mad.jsonl')]; ST[mo] = (np.log([r['J'] for r in Mr]).std(), np.array([r['KVR'] for r in Mr]).std())
print('== C = z(ln J) + z(KVR), sd from each model\'s MAD rows:', {k: (round(v[0], 3), round(v[1], 3)) for k, v in ST.items()})
dC = lambda p: None if p['dK'] is None or p['lJ'] is None else p['lJ'] / ST[p['m']][0] + p['dK']['KVR'] / ST[p['m']][1]
for sc, get in (('lnJ', lambda p: p['lJ']), ('C', dC)):
    mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and get(p) is not None]
    per = []
    for i, f in enumerate(F):
        sel = [(get(p) < 0) == (D[n, i] > 0) for n, p in enumerate(ALL) if abs(D[n, i]) > 0.5 and get(p) is not None]; per.append(f'{f} {np.mean(sel):.2f}')
    print(f'  {sc:4s}: macro {sum(mm)} / {len(mm)} = {np.mean(mm):.2f} (p {binomtest(sum(mm), len(mm)).pvalue:.3f}) | ' + ' '.join(per))
    for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
        mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and p['m'] == mo and get(p) is not None]
        rr = [(get(p) < 0) == (D[n, 0] > 0) for n, p in enumerate(ALL) if abs(D[n, 0]) > 0.5 and p['m'] == mo and get(p) is not None]
        print(f'      {mo:22s} macro {np.mean(mm):.2f} ({len(mm)}) Recall {np.mean(rr):.2f} ({len(rr)})')
