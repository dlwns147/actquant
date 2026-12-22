"""hazard187.py (CPU, exploratory; ideas i4 decision, frozen prediction there): hazard of re-stating a correct cell as a function of tokens since its last correct statement, HX and A8 vs exact.
Content decay with age (H-INNOV / churn) predicts the HX / EE ratio RISES with age; read noise at decisions predicts a FLAT ratio. Same parser as textfail187 (statements before </think>)."""
import json, re, sys
import numpy as np
sys.path.insert(0, 'experiments/E-0187/code'); import textfail187 as X
E = [0, 50, 100, 200, 400, 800, 1600, 3200, 6400, 16384]; nb = len(E) - 1; AR = ('EE', 'HX', 'A8', 'Q9')
def ev(r, gold):
    t = r['text']; sc = r['n_gen'] / max(len(t), 1); hd = gold['header'][1:]; G = {(int(w[0]), a): X.norm(v) for w in gold['rows'] for a, v in zip(hd, w[1:])}; val = {v: a for (h, a), v in G.items()}; vals = sorted(val, key=len, reverse=True)
    th = t.find('</think>'); end = (th if th >= 0 else len(t)) * sc; pos = 0; last = {}; k = np.zeros(nb); x = np.zeros(nb)
    def expo(a): return np.clip(np.minimum(a, E[1:]) - np.array(E[:-1]), 0, None)
    for line in t.split('\n'):
        p0 = pos * sc; pos += len(line) + 1
        if p0 > end: break
        for s in re.split(r'(?<=[.;])\s|→|->', line):
            hs = set(re.findall(r'\b(?:house|h)\s*#?(\d)\b', s, re.I)); ns = ' ' + X.norm(s) + ' '
            if len(hs) != 1 or X.HYP.search(s) or re.search(r'\b(left|right|next|between|neighbor)', s, re.I): continue
            h = int(next(iter(hs)))
            for v in vals:
                if ' ' + v + ' ' in ns and G.get((h, val[v])) == v:
                    c = (h, v)
                    if c in last:
                        a = p0 - last[c]; x += expo(a); k[min(np.searchsorted(E, a, side='right') - 1, nb - 1)] += 1
                    last[c] = p0
    for c, u in last.items(): x += expo(end - u)
    return np.stack([k, x])
P = X.prompts(); ids = sorted(P); M = {}
for a in AR: R = {r['id']: r for r in map(json.loads, open(X.D + f'E-0187/results/rows_{a}_zebra.jsonl'))}; M[a] = np.stack([ev(R[i], P[i][1]['gold']) for i in ids])
rng = np.random.default_rng(0); ix = rng.integers(0, len(ids), (2000, len(ids))); hz = lambda m: m[..., 0, :] / m[..., 1, :]
B = {a: hz(M[a][ix].sum(1)) for a in AR}; H = {a: hz(M[a].sum(0)) for a in AR}; out = {}
print('age bin      ', *[f'{E[i]}-{E[i+1]}' for i in range(nb)]); print('EE per 1K    ', (1000 * H['EE']).round(2)); print('events HX    ', M['HX'].sum(0)[0].astype(int))
for a in AR[1:]:
    q = B[a] / B['EE']; out[a] = dict(ratio=(H[a] / H['EE']).tolist(), lo=np.percentile(q, 2.5, 0).tolist(), hi=np.percentile(q, 97.5, 0).tolist()); print(a, '/ EE', ' '.join(f'{x:.2f}[{l:.2f},{h:.2f}]' for x, l, h in zip(*out[a].values())))
    y = np.log(q[:, 1:]); z = np.arange(nb - 1) - (nb - 2) / 2; sl = (y * z).sum(1) / (z ** 2).sum(); out[a]['slope_per_doubling'] = [float(sl.mean()), *np.percentile(sl, [2.5, 97.5]).tolist()]; print('  log-ratio slope per age doubling', np.round(out[a]['slope_per_doubling'], 3))
json.dump(dict(edges=E, EE=H['EE'].tolist(), **out), open('experiments/E-0187/results/hazard187.json', 'w'))
