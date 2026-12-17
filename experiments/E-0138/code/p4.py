"""E-0138 p4 (offline, CPU): does the adjoint horizon flip equal-byte same-layer width exchanges, reproducibly in both split halves?
E (H=2048), F4 (H=4096): p2 tables, same write positions. C: p1 table (16K, other positions). usage: python3 code/p4.py"""
import json, numpy as np, torch
from collections import Counter
from scipy.stats import spearmanr
D = '/SSD/actquant_rloop/E-0138'; L, H = 24, 32; W = [2, 3, 4, 6, 8, 16, 32]; BANDS = ['0-5', '6-11', '12-17', '18-23']
load = lambda f: torch.load(f'{D}/{f}.pt', map_location='cpu', weights_only=False)
P = {'E': load('p2_E_h2048'), 'F4': load('p2_F4_h4096'), 'C': load('C_ce24')}
T = {k: {s: v[key].double().numpy() for s, key in (('all', 'cost'), ('a', 'cost_a'), ('b', 'cost_b'))} for k, v in P.items()}
out = {}
# ---- setup check
assert P['E']['names'] == P['F4']['names'] == P['C']['names'] == sorted(P['E']['names']) and P['E']['H'] == [H] * L and T['E']['all'].shape == (768, 7)
arm = np.load(f'{D}/dpwork/E-0138/results/stage1/arm_C.npz')['cost']; assert np.allclose(arm, T['C']['all'])
st = {k: [(s['id'], s['t0'], s['c']) for s in P[k]['seq_stats']] for k in ('E', 'F4')}
end = {i: n - 1 for i, n in zip(P['E']['ids'], P['E']['n_tok'])}
pos = {k: [p.numpy() for p in P[k]['pos']] for k in P}
setup = dict(names=[str(n) for n in P['E']['names'][:3]], n_cuts=len(st['E']), same_trace_t0=[x[:2] for x in st['E']] == [x[:2] for x in st['F4']],
             same_ids_ntok=P['E']['ids'] == P['F4']['ids'] == P['C']['ids'] and P['E']['n_tok'] == P['F4']['n_tok'] == P['C']['n_tok'],
             reservoir_pos_identical_E_F4=all(np.array_equal(a, b) for a, b in zip(pos['E'], pos['F4'])),
             n_items={k: sorted(set(P[k]['n_items'])) for k in P},
             cuts_window_differs=sum(a[2] != b[2] for a, b in zip(st['E'], st['F4'])),
             cuts_F4_reaches_trace_end=sum(c == end[i] for i, _, c in st['F4']), cuts_E_reaches_trace_end=sum(c == end[i] for i, _, c in st['E']),
             C_vs_E_t_values_shared_layer0=len(set(pos['C'][0].tolist()) & set(pos['E'][0].tolist())), C_same_pos_across_layers=all(np.array_equal(pos['C'][0], p) for p in pos['C']))
out['setup'] = setup; print(setup)
# ---- exchange sets: rows (hi head, lo head, narrow x, wide y); margin D = [c_hi(y)+c_lo(x)] - [c_hi(x)+c_lo(y)]  (D<0: hi should get the wide y)
def allpairs(x, y):
    i, j = np.triu_indices(H, 1); o = H * np.repeat(np.arange(L), len(i))
    return np.stack([o + np.tile(i, L), o + np.tile(j, L), np.full(len(o), x), np.full(len(o), y)], 1)
p3 = json.load(open('results/probes/p3.json'))
arm_A = 4.6e-4 * np.load(f'{D}/dpwork/E-0138/results/stage1/arm_A.npz')['cost']; MA, MC = arm_A, 4.6e-4 * arm
p3set = {}; cnt = {}
for k in 'AC':
    rows = []
    for r in p3['layers']:
        l = r['layer']; bA = r['at'][k]['bits_A_opt']; n = 0
        for i in range(H):
            for j in range(i + 1, H):
                x, y = bA[i], bA[j]
                if x == y: continue
                hi, lo, x2, y2 = (j, i, y, x) if y > x else (i, j, x, y)     # p3: hi = currently narrower, gets the wider y2
                h, q = l * H + hi, l * H + lo
                d = {m: M[h, W.index(y2)] + M[q, W.index(x2)] - M[h, W.index(x2)] - M[q, W.index(y2)] for m, M in (('A', MA), ('C', MC))}
                if d['C'] < -1e-12 * abs(MC[h, W.index(x2)]) and d['A'] > 0:
                    n += 1
                    if y2 >= 4: rows.append((q, h, y2, x2))       # x2 wide, y2 narrow; stored as (narrow head, wide head, narrow, wide)
        assert n == r['at'][k]['n_swaps'], (k, l, n, r['at'][k]['n_swaps'])
    p3set[k] = rows; cnt[k] = len(rows)
print('p3 >=4-bit swaps', cnt)
uniq = sorted(set(p3set['A']) | set(p3set['C']))
SETS = {'p3_A_totals': np.array(p3set['A']), 'p3_C_totals': np.array(p3set['C']), 'p3_union': np.array(uniq), 'all_4_6': allpairs(4, 6), 'all_6_8': allpairs(6, 8)}
def margins(M, R):
    h, q = R[:, 0], R[:, 1]; x = np.array([W.index(v) for v in R[:, 2]]); y = np.array([W.index(v) for v in R[:, 3]])
    return M[h, y] + M[q, x] - M[h, x] - M[q, y]
def gsum(M, R):
    h, q = R[:, 0], R[:, 1]; x = np.array([W.index(v) for v in R[:, 2]]); y = np.array([W.index(v) for v in R[:, 3]])
    return np.abs(M[h, x] - M[h, y]) + np.abs(M[q, x] - M[q, y])
ex = {}
for name, R in SETS.items():
    S = {k: {s: np.sign(margins(T[k][s], R)) for s in ('all', 'a', 'b')} for k in T}
    rel = {k: np.abs(margins(T[k]['all'], R)) / gsum(T[k]['all'], R) for k in T}
    band = R[:, 0] // H // 6
    o = dict(n=len(R), zero_margins={k: int((S[k]['all'] == 0).sum()) for k in T})
    o['half_disagree_within'] = {k: int((S[k]['a'] * S[k]['b'] < 0).sum()) for k in T}
    for X, Y in (('E', 'F4'), ('F4', 'C'), ('E', 'C')):
        flip = S[X]['all'] * S[Y]['all'] < 0
        rep = flip.copy()
        for s in ('a', 'b'): rep &= (S[X][s] == S[X]['all']) & (S[Y][s] == S[Y]['all'])
        half = {s: int((S[X][s] * S[Y][s] < 0).sum()) for s in ('a', 'b')}
        c = dict(flips=int(flip.sum()), share=float(flip.mean()), flips_in_half=half, reproducible=int(rep.sum()), reproducible_share=float(rep.mean()),
                 by_band={b: dict(n=int((band == i).sum()), flips=int(flip[band == i].sum()), reproducible=int(rep[band == i].sum())) for i, b in enumerate(BANDS)},
                 layers_with_reproducible=len(set((R[rep, 0] // H).tolist())))
        if rep.any():
            strength = np.minimum(rel[X], rel[Y])          # smaller of the two relative margins |D| / (|gain_hi| + |gain_lo|)
            c['median_strength_reproducible'] = float(np.median(strength[rep])); c['reproducible_with_strength_over_0.1'] = int((rep & (strength > 0.1)).sum())
            top = np.where(rep)[0][np.argsort(-strength[rep])][:10]
            mx, my = margins(T[X]['all'], R), margins(T[Y]['all'], R)
            c['top10'] = [dict(layer=int(R[i, 0] // H), head_narrow=int(R[i, 0] % H), head_other=int(R[i, 1] % H), widths=[int(R[i, 2]), int(R[i, 3])],
                               rel_X=float(np.sign(mx[i]) * rel[X][i]), rel_Y=float(np.sign(my[i]) * rel[Y][i])) for i in top]
        o[f'{X}_vs_{Y}'] = c
    ex[name] = o
    print(name, o['n'], o['half_disagree_within'], {k: (v['flips'], round(v['share'], 4), v['flips_in_half'], v['reproducible'], v.get('reproducible_with_strength_over_0.1'), v.get('median_strength_reproducible')) for k, v in o.items() if '_vs_' in k})
out['exchanges'] = ex
# ---- per-width Spearman and within-layer top-8 overlap (score = head cost at that width)
def top(v): return [set(np.argsort(-v[l * H:(l + 1) * H])[:8]) for l in range(L)]
def ov(u, v): return float(np.mean([len(a & b) / 8 for a, b in zip(top(u), top(v))]))
rank = {}
for b in (2, 3, 4, 6, 8):
    i = W.index(b); r = {}
    pairs = {'E~F4': (('E', 'all'), ('F4', 'all')), 'F4~C': (('F4', 'all'), ('C', 'all')), 'E~C': (('E', 'all'), ('C', 'all')),
             'E_a~b': (('E', 'a'), ('E', 'b')), 'F4_a~b': (('F4', 'a'), ('F4', 'b')), 'C_a~b': (('C', 'a'), ('C', 'b'))}
    for n, ((x, s), (y, t)) in pairs.items():
        u, v = T[x][s][:, i], T[y][t][:, i]
        within = [spearmanr(u[l * H:(l + 1) * H], v[l * H:(l + 1) * H]).statistic for l in range(L)]
        r[n] = dict(spearman_768=float(spearmanr(u, v).statistic), spearman_within_layer_median=float(np.median(within)), top8_overlap=ov(u, v))
    rank[b] = r; print(b, {n: tuple(round(z, 4) for z in d.values()) for n, d in r.items()})
out['rank'] = rank
json.dump(out, open('results/probes/p4.json', 'w'), indent=1)
for n in ex:
    for c in ('E_vs_F4', 'F4_vs_C', 'E_vs_C'):
        e = ex[n][c]; print(n, c, 'bands', {b: (d['n'], d['flips'], d['reproducible']) for b, d in e['by_band'].items()}, 'layers', e['layers_with_reproducible'])
for n in ('p3_union', 'all_4_6', 'all_6_8'):
    for c in ('E_vs_F4',):
        for t in ex[n][c].get('top10', []): print(n, c, t)
