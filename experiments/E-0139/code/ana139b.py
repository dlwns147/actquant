"""E-0139 p2 analysis (CPU). usage: python ana139b.py <gram.npz> <pick.json> <out json>
Exchange (h1: w->w', h2: w'->w, w<w') on the A-conditional-optimum background (= saved A plan) of the layer, sum over all trace tokens:
 dF = change of ||sum_h e_h||^2 = solo + inter + cross (exact).  ratio = |inter + cross| / |solo|.  dL = same swap priced by the state-read price (nsm1 local L).
Listed set for the stop rule = 20 largest |solo|.  JSD exchange (fixed before results): among listed with ratio < 0.3, the largest |solo|."""
import sys, json, numpy as np
d = np.load(sys.argv[1]); P = json.load(open(sys.argv[2])); J = int(d['layer']); W = [int(x) for x in d['widths']]
Gt, Lt, nt = d['G'], d['L'], d['ntok']; rec = P['layers'][str(J)]; b = rec['bits_A_opt']; assert b == rec['bits_A_saved']
idx = lambda w, h: W.index(w) * 32 + h
bg = [idx(b[h], h) for h in range(32)]
def terms(G, L, i, j):
    w, x = b[i], b[j]; n1, o1, n2, o2 = idx(x, i), idx(w, i), idx(w, j), idx(x, j)
    g = lambda a, c: G[a, c]
    solo = g(n1, n1) - g(o1, o1) + g(n2, n2) - g(o2, o2)
    inter = 2 * g(n1, n2) - 2 * g(o1, o2)
    R = [bg[h] for h in range(32) if h not in (i, j)]
    cross = 2 * (G[n1, R].sum() - G[o1, R].sum() + G[n2, R].sum() - G[o2, R].sum())
    tot = lambda s: G[np.ix_(s, s)].sum()
    new = bg.copy(); new[i] = n1; new[j] = n2
    dF = tot(new) - tot(bg)
    assert abs(dF - solo - inter - cross) <= 1e-7 * max(tot(bg), 1)
    wi, wx = W.index(w), W.index(x)
    dL = L[wx, i] - L[wi, i] + L[wi, j] - L[wx, j]
    return solo, inter, cross, dF, dL
G, L = Gt.sum(0), Lt.sum(0)
disp = {(e[0], e[1]) for e in rec['lst'] if e[2] != e[3]}
X = []
for i in range(32):
    for j in range(32):
        if b[i] < b[j]:
            solo, inter, cross, dF, dL = terms(G, L, i, j)
            per = [terms(Gt[t], Lt[t], i, j) for t in range(len(nt))]
            X.append(dict(h1=i, h2=j, type=f'{b[i]}<>{b[j]}', solo=solo, inter=inter, cross=cross, dF=dF, dL=dL, ratio=abs(inter + cross) / abs(solo),
                          r_inter=abs(inter / solo), r_cross=abs(cross / solo), disputed=(i, j) in disp,
                          trace_ratio_lt03=int(sum(abs(p[1] + p[2]) < 0.3 * abs(p[0]) for p in per)), trace_sign_dF=int(sum(np.sign(p[3]) == np.sign(dF) for p in per))))
def summ(S):
    if not S: return dict(n=0)
    r = np.array([x['ratio'] for x in S]); f = lambda a, c: float(np.mean([np.sign(x[a]) == np.sign(x[c]) for x in S]))
    return dict(n=len(S), frac_lt03=float((r < 0.3).mean()), frac_lt1=float((r < 1).mean()), q25=float(np.quantile(r, .25)), median=float(np.median(r)), q75=float(np.quantile(r, .75)),
                med_inter=float(np.median([x['r_inter'] for x in S])), med_cross=float(np.median([x['r_cross'] for x in S])),
                sign_solo_eq_dF=f('solo', 'dF'), sign_dL_eq_dF=f('dL', 'dF'), sign_dL_eq_solo=f('dL', 'solo'),
                med_trace_sign_dF=float(np.median([x['trace_sign_dF'] for x in S])))
listed = sorted(X, key=lambda x: -abs(x['solo']))[:20]
types = sorted({x['type'] for x in X})
ok = [x for x in listed if x['ratio'] < 0.3]
bgsum = G[np.ix_(bg, bg)].sum(); diag = sum(G[a, a] for a in bg)
res = dict(layer=J, ntok=nt.tolist(), chk=json.loads(str(d['chk'])), bits=b, bg_total=float(bgsum), bg_sum_of_solo=float(diag),
           uniform={w: float(G[np.ix_([idx(w, h) for h in range(32)], [idx(w, h) for h in range(32)])].sum() / sum(G[idx(w, h), idx(w, h)] for h in range(32))) for w in W},
           listed=summ(listed), listed_types={t: sum(x['type'] == t for x in listed) for t in types}, disputed34=summ([x for x in X if x['disputed'] and x['type'] == '3<>4']),
           disputed_all=summ([x for x in X if x['disputed']]), all=summ(X), by_type={t: summ([x for x in X if x['type'] == t]) for t in types},
           pick=(max(ok, key=lambda x: abs(x['solo'])) if ok else None), listed_rows=listed, disputed_rows=[x for x in X if x['disputed']])
json.dump(res, open(sys.argv[3], 'w'), default=float)
for k in ('layer', 'chk', 'bg_total', 'bg_sum_of_solo', 'uniform', 'listed', 'listed_types', 'disputed34', 'disputed_all', 'all', 'by_type', 'pick'): print(k, json.dumps(res[k], default=float))
