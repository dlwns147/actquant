"""E-0183 steps B+C plan builder (CPU). All plans at ONE deployed total T = by(HX1017) = 6,997,856 B (engine arrays 6,997,760 + 96 counters, E-0182).
DP = lib157.dp with the EXACT budget (v[bu], not argmin over <=), costs as named. Template plan file = DB7.pt (as dp178.save_plan).
Hybrids: B2T with HX1017 widths on layer block X (192 heads), bytes repaired by a frozen deterministic greedy on heads OUTSIDE X (B2 cost per byte, moves that would overshoot the exact target are skipped).
Control: no restore; the compensation moves of the two largest-|delta| hybrids (down outside 6-11, up outside 0-5 on untouched heads) + exact net fix. usage: mk183.py OUTDIR"""
import sys, os, json, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); R = '/SSD/actquant_rloop'; MENU = [2, 3, 4, 6, 8]; HB = np.array([L.hb(w) for w in MENU])
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
HXF = f'{R}/E-0172/plans/HX1017.pt'; DBF = f'{R}/E-0172/plans/DB7.pt'; hx = bits(HXF); db7 = bits(DBF); b2old = bits(f'{R}/E-0178/alloc/B2.pt'); b1 = bits(f'{R}/E-0178/alloc/B1.pt'); b2c_old = bits(f'{R}/E-0178/alloc/B2c.pt')
T = L.by(hx); bu = (T - L.FIX) // 128; assert L.FIX + bu * 128 == T
cf = np.load(f'{R}/E-0178/alloc/cost_fit.npz'); cB2 = cf['B2'].astype(float); cB2c = cf['B2c'].astype(float)
c5 = np.load(f'{R}/E-0179/agg3/cost3.npz')['c5'].astype(float); c5q = c5[:, [0, 1, 2, 3, 4]]; c5n = c5[:, [5, 1, 2, 3, 4]]
eq8 = np.load(f'{R}/E-0128/p52/calib152.npz')['cost'][:, :5].astype(float)
idx = lambda b: np.array([MENU.index(int(x)) for x in b])
def dp_exact(cost, budget_units):
    N, Cn = cost.shape; units = np.tile(L.UNITS, (N, 1)); v = np.full(budget_units + 1, np.inf); v[0] = 0.; back = np.full((N, budget_units + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[i, j]); t = v[:budget_units + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    assert np.isfinite(v[budget_units]); rem = budget_units; ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[i, j])
    assert rem == 0; return np.array([MENU[x] for x in ch])
def dpplan(c): return dp_exact(c, bu)
def greedy(b, cost, heads, target_delta):
    """move bytes by exactly target_delta (+ = add bytes, - = remove) using single menu-step moves on `heads`, best cost-change per byte first, skipping moves that overshoot. returns (b, touched, remaining)."""
    b = b.copy(); rem = target_delta; touched = set(); heads = np.array(sorted(heads))
    while rem != 0:
        best = None; w = idx(b[heads]); s = np.sign(rem)
        for n_, h in enumerate(heads):
            i = w[n_]; j = i + int(s)
            if j < 0 or j > 4: continue
            db = int(HB[j] - HB[i])                                               # bytes change of the move (signed)
            if abs(db) > abs(rem): continue
            dc = cost[h, j] - cost[h, i]                                          # cost change
            key = dc / abs(db)                                                    # lower is better (negative = cost falls)
            if best is None or key < best[0] - 1e-18 or (abs(key - best[0]) <= 1e-18 and h < best[1]): best = (key, int(h), j, db)
        if best is None: break
        _, h, j, db = best; b[h] = MENU[j]; rem -= db; touched.add(h)
    return b, touched, rem
def finish(b, cost, allowed, touched, rem):
    """exact fix for a remainder `rem` bytes the single-step greedy cannot hit: exact DP (B2 cost) over S = the K untouched allowed heads (touched heads stay as the greedy left them) with the smallest |marginal cost per byte| of an up/down step."""
    if rem == 0: return b, touched
    w = idx(b); sc = []
    for h in allowed:
        if h in touched: continue
        i = w[h]; v = []
        if i > 0: v.append(abs(cost[h, i - 1] - cost[h, i]) / (HB[i] - HB[i - 1]))
        if i < 4: v.append(abs(cost[h, i + 1] - cost[h, i]) / (HB[i + 1] - HB[i]))
        sc.append((min(v), int(h)))
    for K in (80, 200, 400, 768):
        S = np.array(sorted(set(h for _, h in sorted(sc)[:K]))); cur = int(sum(L.hb(int(x)) for x in b[S])); bu_s = (cur + rem) // 128
        assert (cur + rem) % 128 == 0
        try: nb = dp_exact(cost[S], bu_s)
        except AssertionError: continue
        out = b.copy(); out[S] = nb; return out, set(touched) | set(int(h) for h in S[nb != b[S]])
    raise RuntimeError('finish infeasible')
def save(name, b):
    tm = torch.load(DBF, map_location='cpu', weights_only=False); ks = sorted(tm['plan']); e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{OUT}/{name}.pt'; torch.save(e, f); return dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), by=L.by(b), hist={int(w): int((b == w).sum()) for w in MENU},
        diff_HX1017=int((b != hx).sum()), diff_B2T=None)
# template second element identical?
tmh = torch.load(HXF, map_location='cpu', weights_only=False); tmd = torch.load(DBF, map_location='cpu', weights_only=False)
tmpl_same = all(torch.equal(torch.as_tensor(tmh['plan'][k][1]), torch.as_tensor(tmd['plan'][k][1])) for k in tmh['plan']); print('template w equal HX1017 vs DB7:', tmpl_same, 'top keys', [k for k in tmh if k != 'plan'] == [k for k in tmd if k != 'plan'])
P = {}; P['HX1017'] = hx.copy(); P['B2old'] = b2old; P['B2T'] = dpplan(cB2); P['B2cT'] = dpplan(cB2c); P['DB7T'] = dpplan(eq8 * L.ALPHA); P['C5q'] = dpplan(c5q); P['C5n'] = dpplan(c5n)
blocks = {'0_5': range(0, 6), '6_11': range(6, 12), '12_17': range(12, 18), '18_23': range(18, 24)}
hm = lambda ls: np.concatenate([np.arange(l * 32, (l + 1) * 32) for l in ls])
b2t = P['B2T']; info = {}
D = {}
for nm, ls in blocks.items():
    X = hm(ls); b = b2t.copy(); b[X] = hx[X]; delta = L.by(b) - T                         # >0: restore costs bytes, shave outside
    outside = np.setdiff1d(np.arange(768), X); bb, touched, rem = greedy(b, cB2, outside, -delta); bb, touched = finish(bb, cB2, outside, touched, rem); assert L.by(bb) == T, nm
    P['H' + nm] = bb; D[nm] = delta; info['H' + nm] = dict(restore_delta_bytes=int(delta), n_comp_heads=len(touched), n_comp_changed=int((bb[outside] != b2t[outside]).sum()), comp_layers=sorted({h // 32 for h in touched}))
# control (no restore): the compensation moves of the two largest-|delta| hybrids: shave D[0_5] bytes outside 0-5 (as H0_5), add |D[6_11]| bytes outside 6-11 on untouched heads (as H6_11), then exact net fix
assert D['0_5'] > 0 and D['6_11'] < 0
b = b2t.copy(); all_ = np.arange(768)
b, t1, r1 = greedy(b, cB2, np.setdiff1d(all_, hm(blocks['0_5'])), -D['0_5']); b, t1 = finish(b, cB2, np.setdiff1d(all_, hm(blocks['0_5'])), t1, r1)
cand2 = np.setdiff1d(np.setdiff1d(all_, hm(blocks['6_11'])), np.array(sorted(t1))); b, t2, r2 = greedy(b, cB2, cand2, -D['6_11']); b, t2 = finish(b, cB2, cand2, t2, r2)
net = T - L.by(b); touched = t1 | t2
if net != 0:
    pool = np.setdiff1d(all_, np.array(sorted(touched))); b, t3, r3 = greedy(b, cB2, pool, net); touched |= t3; b, touched = finish(b, cB2, pool, touched, r3)
assert L.by(b) == T; P['CTRL'] = b
info['CTRL'] = dict(shave_bytes=int(D['0_5']), add_bytes=int(-D['6_11']), net_fix=int(net), n_changed_vs_B2T=int((b != b2t).sum()))
meta = {}
for nm, b in P.items():
    m = save(nm, b); m['diff_B2T'] = int((b != b2t).sum()); m['diff_DB7_E0177'] = int((b != db7).sum()); m.update(info.get(nm, {})); meta[nm] = m
    print(nm, m['by'], m['hist'], 'diff HX', m['diff_HX1017'], 'diff B2T', m['diff_B2T'])
# block narrowing statistics for the written prediction
stat = {}
for nm, ls in blocks.items():
    X = hm(ls); stat[nm] = dict(heads_narrowed_by_B2T=int((b2t[X] < hx[X]).sum()), bits_removed=int(np.maximum(hx[X] - b2t[X], 0).sum()), bytes_B2T_minus_HX=int(sum(L.hb(int(x)) for x in b2t[X]) - sum(L.hb(int(x)) for x in hx[X])))
json.dump(dict(T=T, plans=meta, block_stats=stat, template_w_equal=tmpl_same, ties={a + '==' + c: bool(np.array_equal(P[a], P[c])) for a in P for c in P if a < c and np.array_equal(P[a], P[c])}, B1_eq_B2c_old=bool((b1 == b2c_old).all()), B2cT_vs_B2c_old=int((P['B2cT'] != b2c_old).sum())), open(f'{OUT}/plans183.json', 'w'), indent=1)
print(json.dumps(stat, indent=1)); print(json.dumps(info, indent=1))
