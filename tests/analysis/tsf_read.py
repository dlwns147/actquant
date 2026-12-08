# 11-29 READ OF THE TASK-STATE FIDELITY TEST (registered 11-29 22:1x). For both models' MAD pairs (J-tied, equal memory): sign agreement of
# TSF (and per-layer-third 1 - CKA, last-layer 1 - CKA, mean cosine distance) with the 8-family calibration macro difference, on the pairs
# outside their item-bootstrap CI and on all pairs; J of the same run alongside. Rule: TSF >= 8 / 9 significant pairs and all-pair agreement >= J's.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); tot = {}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; mr = open('tests/analysis/mad_read.py').read(); exec(mr[mr.index("m = os.environ"):mr.index("X = {}")])
    f = f'save/taskstate/{m}_mad.jsonl'
    if not os.path.exists(f): print(f'== {m}: no TSF rows'); continue
    R = {str(x['idx']): x for x in map(json.loads, open(f))}; DS = json.load(open(D + '/design.json')); I = {}
    def rd(x):
        c = np.array(x['cka']); n = len(c); th = np.array_split(np.arange(n), 3)
        return dict(TSF=x['TSF'], early=float(np.mean(1 - c[th[0]])), mid=float(np.mean(1 - c[th[1]])), late=float(np.mean(1 - c[th[2]])), last=float(1 - c[-1]), cos=float(np.mean(x['cos'])), J=x['J'])
    print(f'== {m}: {len(R)} TSF rows')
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
        s = f"  {e['direction']:5s} b {e['budget']:.3f}: macro {d:+.2f}{' *' if sig else '  '} | " + ' '.join(f"{k} {a[k] - b[k]:+.4f}{'ok' if (a[k] < b[k]) == (d > 0) else '--'}" for k in ('TSF', 'early', 'mid', 'late', 'last', 'cos', 'J'))
        print(s)
        for k in a:
            ok = (a[k] < b[k]) == (d > 0); tot.setdefault((m, k), [[], []]); tot[(m, k)][0].append(ok)
            if sig: tot[(m, k)][1].append(ok)
for k in ('TSF', 'early', 'mid', 'late', 'last', 'cos', 'J'):
    al = sum([tot.get((m, k), [[], []])[0] for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct')], []); sg = sum([tot.get((m, k), [[], []])[1] for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct')], [])
    if al: print(f'  {k:5s}: significant pairs {sum(sg)} / {len(sg)} (binomial p {binomtest(sum(sg), len(sg)).pvalue if sg else float("nan"):.3f}) | all pairs {sum(al)} / {len(al)}')
