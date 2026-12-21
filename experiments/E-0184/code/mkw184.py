"""E-0184 D1 width plans around HX1017 (E-0183 deployed total 6,997,856 B, lib157 byte ledger, menu 2/3/4/6/8).
 Wp  (W+):  every head of GDN layers 10-14 one menu step up (8 stays 8); adds D bytes.
 Wc:        the same D bytes added in layers 17-23 (up-moves only), spread as evenly as possible: exact-byte DP, cost = sum over heads of squared bytes moved (even spread).
 Weq:       W+ funded by down-moves on the 6/8-bit heads of layers 0-6 (floor 3 bit) plus, only for byte exactness, 3->2 moves on 3-bit heads of layers 0-6
            (6/8-bit donor steps are multiples of 2,048 B, D is not); exact -D bytes, same DP rule (squared bytes: even spread over donors).
Template = HX1017.pt (second element w per head unchanged). usage (container, CPU): mkw184.py OUTDIR"""
import sys, os, json, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); MENU = [2, 3, 4, 6, 8]; HB = {w: L.hb(w) for w in MENU}; U = 256
HXF = '/SSD/actquant_rloop/E-0183/plans/HX1017.pt'; tm = torch.load(HXF, map_location='cpu', weights_only=False); ks = sorted(tm['plan'])
hx = np.concatenate([tm['plan'][k][0].numpy() for k in ks]).astype(int); T = L.by(hx); assert T == 6997856
hm = lambda ls: [l * 32 + h for l in ls for h in range(32)]
def dp(b, heads, opts, target):
    """exact: sum over heads of (hb(new) - hb(old)) == target bytes; minimise sum (menu-step distance)^2; opts(h) -> allowed widths."""
    assert target % U == 0; tu = target // U; sgn = 1 if tu >= 0 else -1; tu = abs(tu)
    best = {0: (0, [])}
    for h in heads:
        w0 = int(b[h]); nb = {}
        for w in opts(w0):
            du = (HB[w] - HB[w0]) // U * sgn
            if du < 0: continue
            c = ((HB[w] - HB[w0]) // U) ** 2                       # squared bytes per head: spreads the bytes as evenly as the menu allows
            for u, (cc, ch) in best.items():
                v = u + du
                if v > tu: continue
                if v not in nb or cc + c < nb[v][0]: nb[v] = (cc + c, ch + [(h, w)] if w != w0 else ch)
        best = nb
    assert tu in best, 'infeasible'
    out = b.copy()
    for h, w in best[tu][1]: out[h] = w
    return out
P = {}
wp = hx.copy()
for h in hm(range(10, 15)): wp[h] = MENU[min(MENU.index(int(hx[h])) + 1, 4)]
D = L.by(wp) - T; P['Wp'] = wp
P['Wc'] = dp(hx, hm(range(17, 24)), lambda w0: [w for w in MENU if w >= w0], D)
don = [h for h in hm(range(0, 7)) if hx[h] in (6, 8, 3)]     # 3-bit heads only for byte exactness (steps of 6/8-bit donors are multiples of 2,048 B; D is not)
P['Weq'] = dp(wp, don, lambda w0: [w for w in MENU if (3 <= w <= w0) or (w0 == 3 and w in (2, 3))], -D)
info = dict(T=int(T), D_added=int(D))
for n, b in P.items():
    e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{OUT}/{n}.pt'; torch.save(e, f)
    info[n] = dict(by=int(L.by(b)), delta=int(L.by(b) - T), heads_changed=int((b != hx).sum()), changed_layers=sorted({int(h) // 32 for h in np.nonzero(b != hx)[0]}),
                   hist={w: int((b == w).sum()) for w in MENU}, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
assert info['Weq']['by'] == T and info['Wc']['by'] == T + D == info['Wp']['by']
json.dump(info, open(f'{OUT}/plansw184.json', 'w'), indent=1); print(json.dumps(info))
