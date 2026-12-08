# 11-30 RELIABILITY CEILING OF THE VERDICT (zero GPU; classical test theory): split every task's items into random halves; per arm-vs-s0le
# config the 8-family macro difference on each half; the half-vs-half sign agreement (and Spearman-Brown corrected correlation) bounds how
# well ANY score can agree with the full-item verdict sign. 200 random splits.
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
rng = np.random.default_rng(0); P = []
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g); S0 = g['S0']
    for b in range(10):
        a0, _ = g['arch'](S0[0], b); I0 = g['items'](S0[0], b)
        if I0 is None: continue
        for nm, (Dd, fi) in g['A'].items():
            if not os.path.exists(Dd + '/archs.csv'): continue
            a, r = g['arch'](Dd, fi(b))
            if a is None or g['key'](a) == g['key'](a0) or r.get('same_as_s0le') == 'True': continue
            I = g['items'](Dd, fi(b))
            if I is None: continue
            P.append((m, {t: np.array([I[t][k][0] - I0[t][k][0] for k in sorted(set(I[t]) & set(I0[t]))]) for t in I0}, list(g['FAM'].values())))
def mac(dt, fam, sel=None):
    return np.mean([np.mean([np.mean(dt[t] if sel is None else dt[t][sel[t]]) for t in ts]) for ts in fam])
full = np.array([mac(dt, fam) for _, dt, fam in P]); big = np.abs(full) > 0.5
ag, cor = [], []
for _ in range(200):
    h1, h2 = [], []
    for _, dt, fam in P:
        s = {t: rng.permutation(len(dt[t])) for t in dt}; A = {t: s[t][: len(s[t]) // 2] for t in s}; B = {t: s[t][len(s[t]) // 2:] for t in s}
        h1.append(mac(dt, fam, A)); h2.append(mac(dt, fam, B))
    h1, h2 = np.array(h1), np.array(h2); ag.append(np.mean(np.sign(h1[big]) == np.sign(h2[big]))); r = np.corrcoef(h1, h2)[0, 1]; cor.append(2 * r / (1 + r))
print(f'{len(P)} arm-vs-s0le configs, {big.sum()} with |full macro| > 0.5')
print(f'half-vs-half sign agreement on those: mean {np.mean(ag):.2f} [{np.percentile(ag, 2.5):.2f}, {np.percentile(ag, 97.5):.2f}]; Spearman-Brown full-length reliability {np.mean(cor):.2f}')
print('reading: a half-test agrees with another half-test at this rate; the full verdict is more reliable (SB), so the ceiling for ANY score is between this and ~1')
