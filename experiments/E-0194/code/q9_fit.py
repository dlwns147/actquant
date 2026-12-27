"""q9_fit.py: constants, provisional low-bit plan and gate of the 9B from the law files E-0194/q9/law/PLAN.CONST.SPEC.TAG.jsonl.gain.npz (q9_law.py). TAG = 'none' or the key of the loss array (env Q9_LOSS).
Both precisions are fitted WITH the extra loss x on: the law is taken relative to it, a' = (1 + a) / (1 + x) - 1, b' alike, c' = c (an exact codec gives 0 0 0), and mkcmp.command / second act on that. ah = 0, as for the 4B's uniform maps.
  const PLAN 1|2       pass 1 from PLAN.ZERO.law (command, soft) -> coef/PLANp1.TAG ; pass 2 secant from ZERO and p1 -> coef/PLANu.TAG (= law39.py const)
  compose              A2p = widths {2,3,4,6,8} of least sum |a'| (from U{w}.u.law) at 6,998,368 state bytes (integer program) -> plans/A2p.pt ; its constants = per head those of U{w} -> coef/A2pc.TAG
  refit                once: per head log(1 + h') = log(1 + h) - [log(1 + b'_A2p) - log(1 + b'_U8)] / e on the LAW texts (c alike; e = that head's measured log response in U{w}) -> coef/A2pq.TAG
  verdict CONST        gate texts: A2p.CONST against U8.u (both with loss) and U8.u.none (no loss): signed mean and mean absolute per-head differences of b, c over the loss heads, and
                       ra = sum |a_low - a_8| / sum |a_U8,no loss - a_8| ; PASS if |mean| <= .03 (b and c) and ra <= .25
  report               every law file on disk: signed and absolute means of a' b' c', and the response e to the constants"""
import glob, json, os, sys
import numpy as np
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(C, '..', '..', 'E-0191', 'code'))
import mkcmp as K
A = os.environ.get('Q9_ROOT', '/SSD/actquant_rloop'); Q = A + '/E-0194/q9'
LOSS = os.environ.get('Q9_LOSS', 'NONE'); TAG = 'none' if LOSS == 'NONE' else LOSS.rsplit(':', 1)[1]
X = np.zeros((24, 32)) if LOSS == 'NONE' else np.load(LOSS.rsplit(':', 1)[0])[LOSS.rsplit(':', 1)[1]].astype(float)
W = (2, 3, 4, 6, 8); PB = 6998368; LO = np.array([-.5, -1, -1]); HI = np.array([.02, .5, .5])
path = lambda p, c, s, t=TAG: f'{Q}/law/{p}.{c}.{s}.{t}.jsonl.gain.npz'


def law(p, c, s, t=TAG, rel=True):
    """[24, 32, 3], ok [24, 32]"""
    l, ok = K.fit(np.load(path(p, c, s, t))['gram'].astype(float).sum(0)); l = np.array(l)
    r = l.copy(); x = 0 if t == 'none' else X
    for i in (0, 1): r[..., i] = (1 + l[..., i]) / (1 + x) - 1
    ok = ok & ~((r <= LO) | (r >= HI)).any(-1)
    return (r if rel else l), ok


def coef(n, t=TAG):
    z = np.load(f'{Q}/coef/{n}.{t}_cmp.npz'); return np.stack([z[x] for x in ('ah', 'bh', 'ch')], -1).astype(float)


def save(n, h, plan):
    os.makedirs(Q + '/coef', exist_ok=True); f = f'{Q}/coef/{n}.{TAG}_cmp.npz'; assert h.shape == (24, 32, 3) and np.isfinite(h).all()
    np.savez(f, ah=h[..., 0], bh=h[..., 1], ch=h[..., 2], kap=K.KAP, tau=K.TAU, plan=plan); print('[q9fit] constants', f)


def show(name, l, ok):
    print(f'[q9fit] {name}: good heads {int(ok.sum())} of 768; signed mean a b c {l[ok].mean(0).round(4).tolist()}; mean absolute {np.abs(l[ok]).mean(0).round(4).tolist()}')


def const(p, n):
    l0, ok = law(p, 'ZERO', 'law'); l0 = np.clip(l0, LO, HI); show(f'{p} without constants', l0, ok)
    if n == 1: h = np.stack(K.command(*np.moveaxis(l0, -1, 0), soft=K.SOFT), -1)
    else:
        h0 = coef(p + 'p1'); l1, o1 = law(p, 'p1', 'law'); ok = ok & o1; show(f'{p} pass 1', l1, ok); h = np.stack(K.second([(np.zeros_like(h0), l0), (h0, l1)]), -1)
    h[..., 0] = 0; h[~ok] = 0; save(f'{p}{"p1" if n == 1 else "u"}', h, p)


def response(p):
    """per head log response of b', c' to the constant: (log(1 + l'_u) - log(1 + l'_0)) / log1p(h_u), as mkcmp.second"""
    l0, o0 = law(p, 'ZERO', 'law'); lu, ou = law(p, 'u', 'law'); h = coef(p + 'u'); E = np.ones((24, 32, 3)); use = np.zeros((24, 32, 3), bool)
    for i in (1, 2):
        x = np.log1p(h[..., i]); y0, y1 = (np.log(np.maximum(1 + l[..., i], .02)) for l in (l0, lu)); use[..., i] = o0 & ou & (np.abs(x) > .02)
        E[..., i] = np.where(use[..., i], np.clip((y1 - y0) / np.where(use[..., i], x, 1), .5, 4), 1)
    return E, use


def compose():
    import torch
    cost = np.zeros((768, len(W)))
    for i, w in enumerate(W):
        l, ok = law(f'U{w}', 'u', 'law'); a = np.abs(l[..., 0]).reshape(-1); ok = ok.reshape(-1); cost[:, i] = np.where(ok, a, np.median(a[ok]))
    units = [(w * 2048 + 256 + (1024 if w == 2 else 256)) // 128 for w in W]; budget = (PB - 8 * 264 * 768 - 96) // 128
    best = np.zeros(budget + 1); pick = np.zeros((768, budget + 1), np.int8)
    for n in range(768):
        cand = np.full((len(W), budget + 1), np.inf)
        for i, u in enumerate(units): cand[i, u:] = best[:budget + 1 - u] + cost[n, i]
        pick[n] = cand.argmin(0); best = cand.min(0)
    assert np.isfinite(best[budget]); j = np.zeros(768, int); left = budget
    for n in range(767, -1, -1): j[n] = pick[n, left]; left -= units[j[n]]
    bits = np.array(W)[j].reshape(24, 32); by = sum(units[i] for i in j) * 128 + 8 * 264 * 768 + 96; assert by <= PB
    P = torch.load(Q + '/plans/U4.pt', map_location='cpu', weights_only=False)
    for k in range(24): P['plan'][k] = (torch.as_tensor(bits[k]).to(P['plan'][k][0].dtype), P['plan'][k][1])
    torch.save(P, Q + '/plans/A2p.pt')
    U = np.stack([coef(f'U{w}u') for w in W]); h = U[j.reshape(24, 32), np.arange(24)[:, None], np.arange(32)[None]]; save('A2pc', h, 'A2p')
    print(f'[q9fit] A2p: {by} bytes (limit {PB}), heads by width {dict((int(w), int((bits == w).sum())) for w in W)}, sum |a\'| {cost[np.arange(768), j].sum():.3f}')


def refit():
    bits = None
    import torch
    P = torch.load(Q + '/plans/A2p.pt', map_location='cpu', weights_only=False)['plan']; bits = np.stack([P[k][0].numpy() for k in range(24)]).astype(int)
    E = {w: response(f'U{w}') for w in W}; e = np.ones((24, 32, 3))
    for w in W: e[bits == w] = E[w][0][bits == w]
    h = coef('A2pc'); l, o = law('A2p', 'c', 'law'); r, orf = law('U8', 'u', 'law'); ok = o & orf; h2 = h.copy()
    for i in (1, 2):
        d = np.log(np.maximum(1 + l[..., i], .02)) - np.log(np.maximum(1 + r[..., i], .02))
        h2[..., i] = np.where(ok, np.clip(np.expm1(np.log1p(h[..., i]) - d / e[..., i]), -.5, 3), h[..., i])
    print(f'[q9fit] refit on the law texts: heads changed {int(ok.sum())} of 768'); save('A2pq', h2, 'A2p')


def verdict(c):
    g, og = law('A2p', c, 'gate', rel=False); r, orf = law('U8', 'u', 'gate', rel=False); u, ou = law('U8', 'u', 'gate', 'none', rel=False)
    assert TAG != 'none'; sel = (X < 0) & og & orf & ou; d = g - r
    ra = float(np.abs(d[sel][:, 0]).sum() / max(np.abs(u - r)[sel][:, 0].sum(), 1e-30))
    o = dict(const=c, heads=int(sel.sum()), mean_db=float(d[sel][:, 1].mean()), mean_dc=float(d[sel][:, 2].mean()), abs_db=float(np.abs(d[sel][:, 1]).mean()), abs_dc=float(np.abs(d[sel][:, 2]).mean()),
             abs_db_p95=float(np.percentile(np.abs(d[sel][:, 1]), 95)), abs_dc_p95=float(np.percentile(np.abs(d[sel][:, 2]), 95)), abs_da=float(np.abs(d[sel][:, 0]).mean()), ra=ra)
    o['PASS'] = abs(o['mean_db']) <= .03 and abs(o['mean_dc']) <= .03 and ra <= .25
    np.save(f'{Q}/gate_{c}.{TAG}.npy', d); json.dump(o, open(f'{Q}/gate_{c}.{TAG}.json', 'w'), indent=1); print('[q9fit] GATE', json.dumps(o))


def report():
    for f in sorted(glob.glob(Q + '/law/*.gain.npz')):
        p, c, s, t = os.path.basename(f).split('.')[:4]
        if t not in (TAG, 'none'): continue
        l, ok = law(p, c, s, t); show(f'{p} {c} {s} texts, loss {t}', l, ok)
    for w in W:
        if os.path.exists(path(f'U{w}', 'u', 'law')):
            e, use = response(f'U{w}'); print(f'[q9fit] U{w} loss {TAG}: response to the constants, median over used heads b {np.median(e[..., 1][use[..., 1]]):.3f} c {np.median(e[..., 2][use[..., 2]]):.3f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'const': const(a[1], int(a[2]))
    elif a[0] == 'compose': compose()
    elif a[0] == 'refit': refit()
    elif a[0] == 'verdict': verdict(a[1])
    elif a[0] == 'report': report()
    else: raise SystemExit('?')
