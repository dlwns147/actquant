# 11-30 AFR (attention-routing fidelity, tests/afr_probe.py) ON THE VERDICT (registered PROJECT.md 11-30 18:0x; verdict data only judge). Copy of aoe_verdict.py; J from the AOE rows (same J protocol). Per model and budget, every benchmarked arm config
# that differs from s0le vs s0le: sign of d AOE / d MOE (lower = better) and of d J (same run) against the 8-family verdict macro difference (|d| > 0.5).
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; AG = {'AFR16K': [], 'AFR4K': [], 'J': []}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    f = f'save/afr/{m}_verdict.jsonl'
    if not os.path.exists(f): print(f'== {m}: no rows'); continue
    R = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))}; JJ = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f'save/aoe/{m}_verdict.jsonl'))}
    for k_ in R: R[k_]['J'] = JJ.get(k_, np.nan)
    vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in FAM.values()])
    late = lambda x: float(np.mean(np.array(x['attn'])[np.array_split(np.arange(len(x['attn'])), 3)[2]]))
    print(f'== {m}: {len(R)} AFR rows'); n = 0
    for b in range(10):
        a0, _ = arch(S0[0], b); I0 = items(S0[0], b); r0 = R.get((S0[0], str(b)))
        if I0 is None or r0 is None: continue
        v0 = vm(I0)
        for nm, (D, fi) in A.items():
            if not os.path.exists(D + '/archs.csv'): continue
            a, r = arch(D, fi(b))
            if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
            I = items(D, fi(b)); x = R.get((D, str(fi(b))))
            if I is None or x is None: continue
            dv = vm(I) - v0; dT = x['AFR16384'] - r0['AFR16384']; dM = x['AFR4096'] - r0['AFR4096']; dJ = x['J'] - r0['J']; n += 1
            if abs(dv) > 0.5:
                AG['AFR16K'].append((dT < 0) == (dv > 0)); AG['AFR4K'].append((dM < 0) == (dv > 0)); AG['J'].append((dJ < 0) == (dv > 0))
            print(f'  b{b} {nm:9s}: verdict {dv:+.2f} | dAFR16K {dT:+.4f} dAFR4K {dM:+.4f} dJ {dJ:+.5f}')
    print(f'  {n} arm configs differing from s0le')
for k, v in AG.items():
    if v: print(f'  {k:4s} agreement with the verdict (|d| > 0.5): {sum(v)} / {len(v)} = {np.mean(v):.2f}, binomial p {binomtest(sum(v), len(v)).pvalue:.3f}')
