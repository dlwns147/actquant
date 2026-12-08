"""11-30 read of tests/head_sens_probe.py (PROJECT.md 11-30 12:4x). Per budget and error measure (oerr = post-o_proj squared error,
PRIMARY; rel; kl): measured 2/3/4-bit error ratios vs the uniform-quantiser theory (5.44 / 1 / 0.22); the error of the 4 random DOE
splits and of the ORACLE equal-memory split (per 3-bit layer, every assignment in {2,3,4}^8 with as many heads at 2 as at 4), both
relative to the uniform layer bits; and whether the predicted error change of the 8 random variants orders their observed RULER margin /
calibration macro change (hdread_1664136)."""
import sys, csv, json, itertools
import numpy as np
sys.path.insert(0, '.')
m = 'Qwen3-8B'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
Z = np.load(f'save/headsens/{m}.npz'); rows = list(csv.DictReader(open(f'save/awq_table/2611301000_{m}_{T_}_headdoe/archs.csv')))
OBS = {('5.155', 'rand0'): (0.24, -0.185), ('5.155', 'rand1'): (-0.26, -0.309), ('5.155', 'rand2'): (-0.16, -0.109), ('5.155', 'rand3'): (0.36, -0.283),
       ('5.762', 'rand0'): (-0.45, -0.208), ('5.762', 'rand1'): (-0.32, -0.091), ('5.762', 'rand2'): (-0.04, -0.149), ('5.762', 'rand3'): (-0.61, -0.108)}  # (macro, RULER margin) minus base, hdread_1664136
budgets = sorted({k.split('__')[0] for k in Z.files}); BI = {2: 0, 3: 1, 4: 2}
ASSIGN = [np.array(x) for x in itertools.product((2, 3, 4), repeat=8) if x.count(2) == x.count(4)]
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spear(x, y): return float(np.corrcoef(rank(x), rank(y))[0, 1])
for meas in ('oerr', 'rel', 'kl'):
    print(f'==== measure {meas}' + (' (PRIMARY)' if meas == 'oerr' else ''))
    pred, obs_m, obs_r = [], [], []
    for b in budgets:
        E = Z[f'{b}__{meas}']; kb = Z[f'{b}__kbits']; L3 = [l for l in range(len(kb)) if kb[l] == 3]
        e3 = E[L3, :, 1]; r2 = np.median(E[L3, :, 0] / e3); r4 = np.median(E[L3, :, 2] / e3)
        Eu = e3.sum(); Eall = sum(E[l, :, BI[int(kb[l])]].sum() for l in range(len(kb)))
        spread = np.median([np.sort(E[l, :, 1])[-4:].mean() / np.sort(E[l, :, 1])[:4].mean() for l in L3])
        orac, ko = 0.0, []
        for l in L3:
            c = np.array([E[l, np.arange(8), [BI[x] for x in s]].sum() for s in ASSIGN]); j = int(c.argmin()); orac += c[j]; ko.append(int((ASSIGN[j] == 4).sum()))
        print(f'  budget {b}: {len(L3)} layers at K=3 | error ratio 2/3 {r2:.2f} (theory 5.44), 4/3 {r4:.3f} (theory 0.22) | head spread top4/bottom4 at 3 bits, median over layers {spread:.2f} (break-even ~5.7)')
        print(f'    oracle split vs uniform: {100 * (orac / Eu - 1):+.1f} % of the 3-bit layers\' error ({100 * (orac - Eu) / Eall:+.2f} % of all K error); heads at 4 bits per layer in the oracle {np.bincount(ko, minlength=5).tolist()} (k = 0..4)')
        for r in rows:
            if r['budget'] != b or not r['variant'].startswith('rand'): continue
            h = json.loads(r['arch_json'])['h']['k']; Er = sum(E[int(l), np.arange(8), [BI[x] for x in bits]].sum() for l, bits in h.items())
            pred.append(Er / Eu - 1); om, orr = OBS[(b, r['variant'])]; obs_m.append(om); obs_r.append(orr)
            print(f'    {r["variant"]}: predicted {100 * (Er / Eu - 1):+.1f} % | observed macro {om:+.2f}, RULER margin {orr:+.3f}')
    print(f'  8 random variants: Spearman(predicted error change, RULER margin) {spear(pred, obs_r):+.2f}, (.., macro) {spear(pred, obs_m):+.2f}  (a valid measure: <= -0.5)')
