# 12-01 TAIL-RISK ATTENTION DISTORTION ON THE VERDICT (registered PROJECT.md 12-01; tests/tail_probe.py rows; verdict data only judge).
# Per model and budget, every benchmarked arm config that differs from s0le vs s0le: sign of d score (lower = better) vs the 8-family macro (|d| > 0.5).
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; SC = ('TAIL95', 'TAIL99', 'XT95', 'XT99', 'AOE', 'J'); AG = {k: {} for k in SC}; HT = []
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    if m.startswith('Qwen'): A['cpf'] = (f'save/awq_table/2611301900_{m}_{T}_cpfpick', lambda i: i)
    f = f'save/tail/{m}_verdict.jsonl'
    if not os.path.exists(f): print(f'== {m}: no rows'); continue
    R = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))}
    HT += [np.mean(np.array(x['cv99']) / np.array(x['tmean'])) for x in R.values()]
    vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in FAM.values()])
    print(f'== {m}: {len(R)} tail rows'); n = 0
    for b in range(10):
        a0, _ = arch(S0[0], b); I0 = items(S0[0], b); r0 = R.get((S0[0], str(b)))
        if I0 is None or r0 is None: continue
        v0 = vm(I0)
        for nm, (D, fi) in A.items():
            if not os.path.exists(D + '/archs.csv'): continue
            a, r = arch(D, fi(b))
            if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
            I = I_ = items(D, fi(b)); x = R.get((D, str(fi(b))))
            if I is None or x is None: continue
            dv = vm(I) - v0; n += 1; d = {k: np.log(x[k]) - np.log(r0[k]) for k in SC}
            if abs(dv) > 0.5:
                for k in SC: AG[k].setdefault(m, []).append((d[k] < 0) == (dv > 0))
            print(f'  b{b} {nm:9s}: verdict {dv:+.2f} | ' + ' '.join(f'dln{k} {d[k]:+.3f}' for k in SC))
    print(f'  {n} arm configs differing from s0le')
print(f'heavy-tail check: mean over configs of CVaR_0.99 / mean per layer = {np.mean(HT):.2f} (chi2-like light tail ~3)')
for k, v in AG.items():
    al = sum(v.values(), [])
    if al: print(f'  {k:6s}: {sum(al)} / {len(al)} = {np.mean(al):.2f} (p {binomtest(int(sum(al)), len(al)).pvalue:.3f}) | ' + ' '.join(f'{mm[:5]} {np.mean(vv):.2f} (n {len(vv)})' for mm, vv in v.items()))
