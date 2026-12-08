# 11-30 READ OF THE COUNTERFACTUAL-RESPONSE FIDELITY TEST (registered PROJECT.md 11-30 00:40). (1) MAD testbed: sign agreement of CRF (and
# |1 - gain|, 1 - median per-document corr, J of the same run) with the 8-family calibration macro on bootstrap-significant J-tied pairs (rule >= 8 / 10)
# and all pairs. (2) Verdict transfer: arm - s0le sign agreement on |verdict d| > 0.5 (rule >= J + 0.15, > 0.5, binomial p < 0.05). Verdict only judges.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); tot = {}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; mr = open('tests/analysis/mad_read.py').read(); exec(mr[mr.index("m = os.environ"):mr.index("X = {}")])
    f = f'save/crf/{m}_mad.jsonl'
    if not os.path.exists(f): print(f'== {m}: no CRF rows'); continue
    R = {str(x['idx']): x for x in map(json.loads, open(f))}; DS = json.load(open(D + '/design.json')); I = {}
    def rd(x):
        return dict(CRF=x['CRF'], gain=abs(1 - x['gain']), doc=1 - float(np.median(x['doc_corr'])), J=x['J'])
    print(f'== {m}: {len(R)} CRF rows')
    for e in DS:
        h, l = str(e['hi']), str(e['lo'])
        if h not in R or l not in R: continue
        for i in (e['hi'], e['lo']):
            if i not in I: I[i] = items(i)
        (Rh, Lh), (Rl, Ll) = I[e['hi']], I[e['lo']]
        cR = {t: set(Rh[t]) & set(Rl[t]) for t in Rh}; cL = {t: set(Lh[t]) & set(Ll[t]) for t in Lh}
        Rh2, Rl2 = ({t: {k: v[t][k] for k in cR[t]} for t in v} for v in (Rh, Rl)); Lh2, Ll2 = ({t: {k: v[t][k] for k in cL[t]} for t in v} for v in (Lh, Ll))
        d = (fams(Rh2, Lh2) - fams(Rl2, Ll2)).mean(); B = []
        for _ in range(500):
            rs = {t: rng.integers(0, len(Rh2[t]), len(Rh2[t])) for t in Rh2}; rs.update({t: rng.integers(0, len(Lh2[t]), len(Lh2[t])) for t in Lh2}); B.append((fams(Rh2, Lh2, rs) - fams(Rl2, Ll2, rs)).mean())
        lo_, hi_ = np.percentile(B, [2.5, 97.5]); sig = lo_ > 0 or hi_ < 0; a, b = rd(R[h]), rd(R[l])
        s = f"  {e['direction']:5s} b {e['budget']:.3f}: macro {d:+.2f}{' *' if sig else '  '} | " + ' '.join(f"{k} {a[k] - b[k]:+.4f}{'ok' if (a[k] < b[k]) == (d > 0) else '--'}" for k in ('CRF', 'gain', 'doc', 'J'))
        print(s)
        for k in a:
            ok = (a[k] < b[k]) == (d > 0); tot.setdefault((m, k), [[], []]); tot[(m, k)][0].append(ok)
            if sig: tot[(m, k)][1].append(ok)
for k in ('CRF', 'gain', 'doc', 'J'):
    al = sum([tot.get((m, k), [[], []])[0] for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct')], []); sg = sum([tot.get((m, k), [[], []])[1] for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct')], [])
    if al: print(f'  {k:5s}: significant pairs {sum(sg)} / {len(sg)} (binomial p {binomtest(sum(sg), len(sg)).pvalue if sg else float("nan"):.3f}) | all pairs {sum(al)} / {len(al)}')

print('== VERDICT TRANSFER')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; AG = {'CRF': [], 'gain': [], 'J': []}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    f = f'save/crf/{m}_verdict.jsonl'
    if not os.path.exists(f): print(f'== {m}: no rows'); continue
    R = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))}
    vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in FAM.values()])
    print(f'== {m}: {len(R)} CRF rows'); n = 0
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
            dv = vm(I) - v0; dT = x['CRF'] - r0['CRF']; dL = abs(1 - x['gain']) - abs(1 - r0['gain']); dJ = x['J'] - r0['J']; n += 1
            if abs(dv) > 0.5:
                AG['CRF'].append((dT < 0) == (dv > 0)); AG['gain'].append((dL < 0) == (dv > 0)); AG['J'].append((dJ < 0) == (dv > 0))
            print(f'  b{b} {nm:9s}: verdict {dv:+.2f} | dCRF {dT:+.4f} d|1-gain| {dL:+.4f} dJ {dJ:+.5f}')
    print(f'  {n} arm configs differing from s0le')
for k, v in AG.items():
    if v: print(f'  {k:4s} agreement with the verdict (|d| > 0.5): {sum(v)} / {len(v)} = {np.mean(v):.2f}, binomial p {binomtest(sum(v), len(v)).pvalue:.3f}')
