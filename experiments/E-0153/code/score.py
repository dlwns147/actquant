"""E-0153 p1 steps 2,4,5: frozen per-plan scores (results/p1_scores.json) and sign records per score."""
import json, sys, numpy as np, torch, itertools, collections
from scipy.stats import beta, spearmanr
S = '/tmp/claude-0/s/521801567167/scratchpad/'
d = json.load(open(S + 'pairs.json')); plans = d['plans']; pairs = d['pairs']
# ---- Eq. 8 2K table (one table for all plans): E-0118 calib118.pt cost[768, widths 2,4,6,8,16,32] = WikiText-2 train 32x2048, seed 0
C = torch.load('/SSD/actquant_rloop/E-0128/p52/calib152.pt', weights_only=False)
cost = C['cost'].numpy().astype(float); widx = {w: i for i, w in enumerate(C['widths'])}
z = np.load('/SSD/actquant_rloop/E-0128/p29_decay.npz', allow_pickle=True)
dt = z['dt_bias'].astype(float); sp = np.where(dt > 20, dt, np.log1p(np.exp(np.minimum(dt, 20))))
mem = (1 / (np.exp(z['A_log'].astype(float)) * sp)).reshape(-1)   # memory length in tokens (p29 step 3 formula, input-independent part)
lw = np.log(np.maximum(mem, 1.0001))
# ---- builder labels (what cost/rule built each plan) -- from E-0128 / E-0136 probe notes
EQ8, EQ8o, JSD, MIX, CON = 'Eq8-2K', 'Eq8-other-corpus', 'JSD', 'JSD+Eq8-mixed', 'constructed/hybrid'
LAB = {
 'P50DG6': (EQ8, 'p50 DG: Eq.8 2K pooled to 96 groups, exact DP'), 'G6k3': (EQ8, 'E-0136 GGA+PW paper rule (Eq.8 2K, 2-stage DP, fp16 pivots)'),
 'P50D6': (EQ8, 'p50 D: Eq.8 2K head DP'), 'A6k3': (EQ8, 'E-0136 A: our DP on Eq.8 2K'), 'P50DG7': (EQ8, 'DG pooled'), 'P52JB7': (JSD, 'p52 J: stride-128 JSD gains, menu B'),
 'P55JG7': (JSD, 'p55 JSD head DP menu C, pooled'), 'P56GB7': (EQ8, 'GGA paper rule with p52 width-3 Eq.8 costs'), 'P73HX0': (CON, 'p73 H7 with layer-0 widths from HG7'),
 'P56GC7': (EQ8, 'GGA paper rule menu C'), 'P50D7': (EQ8, 'D head DP'), 'P73HX1017': (CON, 'p73 H7 with layers 10-17 widths from HG7'), 'P52DGB7': (EQ8, 'DG pooled, menu B'),
 'P52JA7': (JSD, 'p52 J menu A'), 'P54DGC7': (EQ8, 'DG pooled menu C'), 'G7k3': (EQ8, 'GGA paper rule'), 'P138A': (EQ8, 'DB7: head DP Eq.8 2K menu B (= P52DB7)'),
 'P54DC7': (EQ8, 'DC menu C head DP'), 'P55JH7': (JSD, 'p55 JSD head DP menu C'), 'P64JD7': (JSD, 'p64 JSD head gains stride 128 from 2-bit base'), 'P66RG7': (JSD, 'p66 regression of JSD bundle gains'),
 'P69H7': (JSD, 'p69 H: head JSD costs, head DP'), 'P69HG7': (JSD, 'p69 HG: JSD costs pooled to groups'), 'P138B': (EQ8o, 'E-0138 B: Eq.8 x horizon scale'), 'P138C': (EQ8o, 'E-0138 C: Eq.8 on 24 non-bench 16K traces'),
 'A7k3': (EQ8, 'E-0136 A'), 'P35JW': (JSD, 'p35 JSD, WikiText, 96 groups'), 'P42S26': (CON, 'p42 hand edit of DG82 groups'), 'P42S16': (CON, 'p42 hand edit of DG82 groups'),
 'P47AQ82s': (JSD, 'p47 actquant WikiText 128-window JSD, 96 groups, single score'), 'P44AQ6': (JSD, 'p44 actquant WikiText JSD (4 windows)'), 'P56GC9': (EQ8, 'GGA paper rule menu C'),
 'DG82': (EQ8, 'DG pooled'), 'DW16': (JSD, 'DW: JSD (W16/W4 trace) 96 groups; DW16 = DW82 bit for bit'), 'P40WS': (EQ8o, 'p40 Eq.8 on WikiText seed 1'), 'PJ33': (EQ8, 'state = DG82; KV from JSD joint'),
 'P35GM': (EQ8o, 'p35 Eq.8 on MATH generated text'), 'P35JM': (JSD, 'p35 JSD on MATH text'), 'P40MA': (EQ8o, 'p40 Eq.8 on MATH all'), 'D82': (EQ8, 'D head DP Eq.8 2K'), 'MX82': (EQ8, 'state = D82; KV from JSD joint'),
 'P51AH82s': (JSD, 'p51 head w2-JSD DP'), 'JLO82': (JSD, 'p12 joint, low weight variant'), 'P52JB9': (JSD, 'p52 J'), 'P52DGB9': (EQ8, 'DG pooled'), 'P52DA9': (EQ8, 'D menu A'), 'P64JD9': (JSD, 'p64'), 'P66RG9': (JSD, 'p66'),
 'G82': (EQ8, 'GGA paper rule'), 'P52DB9': (EQ8, 'DB head DP menu B'), 'P56GB9': (EQ8, 'GGA paper rule'), 'P69H9': (JSD, 'p69 H'), 'P69HG9': (JSD, 'p69 HG'), 'JG72': (EQ8, 'state: Eq.8 pooled; KV from JSD joint J72'),
 'P48X72kv': (CON, 'p48 hybrid'), 'JW72': (JSD, 'joint JSD'), 'P47AQJ72s': (JSD, 'p47 single-score JSD joint'), 'P48X72st': (CON, 'p48 hybrid'), 'J72': (EQ8, 'p12 joint: state Eq.8 x alpha, KV JSD'),
 'JG82': (EQ8, 'state Eq.8 pooled; KV from JW82'), 'JW82': (JSD, 'joint JSD'), 'P47AQJ82s': (JSD, 'p47'), 'P62C82': (MIX, 'p62 one-currency: measured stride-1 JSD where available, scaled Eq.8 otherwise'), 'P65C82': (JSD, 'p65 stride-16 JSD'),
 'P65C72': (JSD, 'p65'), 'P62C72': (MIX, 'p62'), 'JG93': (EQ8, 'state Eq.8 pooled; KV from JW93'), 'JW93': (JSD, 'joint JSD'), 'P50DG12': (EQ8, 'DG'), 'DK12': (EQ8, 'D'), 'G12k3': (EQ8, 'GGA rule'), 'A12k3': (EQ8, 'A'),
 'P65C93': (JSD, 'p65'), 'P62C93': (MIX, 'p62'), 'DK15': (EQ8, 'D'), 'G15k3': (EQ8, 'GGA'), 'P50DG15': (EQ8, 'DG'), 'A15k3': (EQ8, 'A'), 'DW93': (JSD, 'DW JSD'), 'DG93': (EQ8, 'DG'), 'G93': (EQ8, 'GGA'), 'D93': (EQ8, 'D'),
}
# ---- whole-plan JSD, lower = better; one harness = one dict (plan name -> value); sources in the report
JH = {
 'p29_W4trace_s1 (x1e-4, 40 traces, W16 student, stride 1)': {'D82': 21.91, 'DG82': 22.10, 'DW16': 18.66, 'JG72': 27.86, 'JW72': 24.95},
 'p29_W4trace_s128 (x1e-4)': {'D82': 4.577, 'DG82': 4.672, 'DW16': 4.450, 'JG72': 11.113, 'JW72': 10.922},
 'p48_WT2x128win_s1 (minus U_base, x1e-4)': {'DG82': 28.50, 'P47AQ82s': 28.77, 'G82': 34.80, 'DW16': 31.11},
 'p48_WT2x128win_s128 (minus U_base, x1e-4)': {'DG82': 14.41, 'P47AQ82s': 14.13, 'G82': 14.84, 'DW16': 14.50},
 'p74_WT2_last512_s16_replayK3on (x1e-3)': {'P69H7': 8.43, 'P138A': 9.44, 'P69HG7': 7.46, 'P69H9': 3.09, 'P52DB9': 3.13},
 'p72_MATHgen_P60F32trace_full (x1e-3)': {'P69H7': 6.83, 'P138A': 5.49, 'P69HG7': 4.94},
 'p7x_24nonbench_traces_full (x1e-3)': {'P69H7': 7.42, 'P138A': 6.24, 'P69HG7': 5.50},
}
name2pid = {p['name']: k for k, p in plans.items()}
P52DB9 = name2pid['P52DB9']
out = {}
for pid, p in plans.items():
    b = np.array(p['bits']); c = cost[np.arange(768), [widx[int(x)] for x in b]]
    out[pid] = dict(name=p['name'], bytes=p['bytes'], eq8_2k=float(c.sum()), eq8_worst=float(c.max()), n2bit=int((b == 2).sum()), logmem_width=float((lw * b).sum() / lw.sum()),
                    hist={int(w): int((b == w).sum()) for w in (2, 4, 6, 8, 16, 32) if (b == w).sum()}, label=LAB.get(p['name'], (None, None))[0], built_by=LAB.get(p['name'], (None, None))[1],
                    acc=p['acc'], n_cells=p['n_cells'], files=p['files'], jsd={h: v[p['name']] for h, v in JH.items() if p['name'] in v})
json.dump(dict(eq8_2k_table='/SSD/actquant_rloop/E-0128/p52/calib152.pt (E-0128 p52 calib; WikiText-2 train 32x2048 seed 0, widths 2,3,4,6,8,16,32; differs from calib118 by <=5.2% relative, rerun noise)', eq8_4k='not available in the records for these plans (see report)',
               memory_length='p29_decay.npz: 1/(exp(A_log)*softplus(dt_bias)), weight log(mem)', jsd_harnesses=JH, plans=out), open('results/p1_scores.json', 'w'), indent=1)
missing = [p['name'] for p in plans.values() if p['name'] not in LAB]
print('plans', len(plans), 'unlabelled', len(missing), missing[:20])
# ---- pairs
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k); return lo, hi
SC = [('Eq8_2K', lambda s: s['eq8_2k'], -1, 'Eq8'), ('Eq8_worst_head', lambda s: s['eq8_worst'], -1, 'Eq8'), ('n_2bit_heads', lambda s: s['n2bit'], -1, None), ('logmem_mean_width', lambda s: s['logmem_width'], +1, None)]
TAU = 3.6
res = {}
rows = []
for p in pairs:
    A, B = out[p['A']], out[p['B']]
    se = p['se_re']; z_ = p['d_re'] / se
    rows.append(dict(p, z=z_, zadj=p['d_re'] / np.sqrt(se**2 + (TAU**2 if p['n_bundles'] == 1 else 0)), la=A['label'], lb=B['label']))
json.dump(rows, open('results/p1_pairs.json', 'w'), default=float, indent=0)
def sign_table(rows, zcol, thr=2.0):
    dec = [r for r in rows if abs(r[zcol]) > thr]; res = {}
    for name, f, sgn, built in SC:
        k = n = tie = 0; pl = collections.Counter(); sh = collections.defaultdict(lambda: [0, 0])
        recs = []
        for r in dec:
            if built == 'Eq8' and EXCL == 'strict' and (r['la'] in (EQ8, EQ8o) or r['lb'] in (EQ8, EQ8o)): continue
            if built == 'Eq8' and EXCL == 'main' and (r['la'] == EQ8 or r['lb'] == EQ8): continue
            ds = (f(out[r['A']]) - f(out[r['B']])) * sgn   # >0: score says A better
            if ds == 0: tie += 1; continue
            ok = (ds > 0) == (r['d_re'] > 0); n += 1; k += ok; pl[r['A']] += 1; pl[r['B']] += 1; recs.append((r['A'], r['B'], ok))
        res[name] = (k, n, tie, len(pl), recs)
    return res
def spear(rows, f, sgn):
    x = [(f(out[r['A']]) - f(out[r['B']])) * sgn for r in rows]; y = [r['d_re'] for r in rows]; return spearmanr(x, y)[0] if len(set(x)) > 1 else float('nan')
# self-built exclusion needs per-score: Eq8-family for Eq8 scores; JSD handled separately; simple rules none ('without self-built' for them = same set)
final = {}
for zcol in ('z', 'zadj'):
    for EXCL in ('none', 'main', 'strict'):
        t = sign_table(rows, zcol); final[(zcol, EXCL)] = t
        print(f'--- decisive by {zcol} (|z|>2), exclusion {EXCL}; decisive pairs {sum(abs(r[zcol])>2 for r in rows)} of {len(rows)}')
        for name, (k, n, tie, npl, recs) in t.items():
            lo, hi = cp(k, n) if n else (float('nan'),) * 2
            # leave-one-plan-out range
            pls = set(x for r in recs for x in r[:2]); rr = []
            for q in pls:
                kk = sum(ok for a, b, ok in recs if q not in (a, b)); nn = sum(1 for a, b, ok in recs if q not in (a, b)); rr.append(kk / nn if nn else float('nan'))
            print(f'{name:20s} right {k}/{n} = {k/max(n,1):.3f} [{lo:.3f},{hi:.3f}] score-ties {tie} plans {npl} LOPO {min(rr) if rr else 0:.3f}-{max(rr) if rr else 0:.3f}')
        if EXCL == 'none':
            for name, f, sgn, _ in SC:
                print('   spearman(all pairs)', name, round(spear(rows, f, sgn), 3), ' decisive only', round(spear([r for r in rows if abs(r[zcol]) > 2], f, sgn), 3))
