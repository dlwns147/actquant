"""kern405.py (step 405, arm R1): write rule 'roll' = FILL (kern300.py, fill300.py; neither edited) with the matrix rounded at EVERY token: the 8 slots are a rolling window of raw inputs, and each write folds the oldest slot alone into the matrix
 _f1   kern300's _f1 (text taken from it) with: the fold's loop over 1 slot, the oldest, in place of 8; the write in hand not folded (gate 1, beta 0 read from ONE, so that the order of every sum stays Z9's; test405.py); 8 writes stay pending after it. Read, scale fit, slots: Z9's lines
 _f2   kern300's own, the same object: where it asks 'nothing pending, so a fold' it is given FD (0 = this head folds now)
 _key  kern300's own
 The first 8 writes after a prompt only fill the slots, as in Z9: first encode at the 9th. Nothing may be lowered under this rule (convert refuses)
 FD uint8, FW (writes seen), RC (encodes) int32 [rows, H] a layer: 9 B a head, 6,912 B a row, scratch of this diagnostic, not charged; ring and TB are FILL's
on()      fill300 / exact300 with a third rule: gate table X.ar beside X.ae / X.af; a 'roll' row counts as a fill row for every torch reader of the stores. finish(): encodes = writes - 8 a text, every layer and head, or the run fails"""
import os as _os, hashlib as _hl, tempfile as _tf, types as _ty
import numpy as np, torch
import kern300 as F3

_t = F3._F1
for _a, _b, _n in (('FN, PUSH, PH, TB,', 'FN, PUSH, PH, TB, FD, FW, ONE,', 3),
    ('            for i in range(0, M):      # oldest first: the write i + 1 .. M back\n', '            for i in range(0, n - M + 1):      # the oldest alone\n', 1),
    ('            X = a * (X - (beta * k)[:, None] * t[None, :]) + (beta * k)[:, None] * vc_[None, :]\n',
     '            a1 = tl.load(ONE); b1 = tl.load(ONE + 1)\n            X = a1 * (X - (b1 * k)[:, None] * t[None, :]) + (b1 * k)[:, None] * vc_[None, :]\n', 1),
    ('tl.store(FN + pid, tl.where(fold, 0, n + 1).to(tl.uint8));', 'tl.store(FN + pid, tl.where(fold, M, n + 1).to(tl.uint8)); tl.store(FD + pid, tl.where(fold, 0, 1).to(tl.uint8)); tl.store(FW + pid, tl.load(FW + pid) + 1);', 1)):
    assert _t.count(_a) == _n, ('kern300.py has changed', _t.count(_a), _a); _t = _t.replace(_a, _b)
SRC = F3.SRC[:F3.SRC.index(F3._F1)] + _t
_p = _os.path.join(_os.environ.get('KERN405_DIR') or _os.path.join(_tf.gettempdir(), f'kern405_{_os.getuid()}'), _hl.sha256(SRC.encode()).hexdigest()[:16] + '.py')
if not _os.path.exists(_p):
    _os.makedirs(_os.path.dirname(_p), exist_ok=True); open(f'{_p}.{_os.getpid()}', 'w').write(SRC); _os.replace(f'{_p}.{_os.getpid()}', _p)
exec(compile(SRC, _p, 'exec'), globals())


def launches(L, d, inp, o, S, Y, mode, at, *z):
    """kern300.launches (F is the third argument from the end) for the rows of rule 'roll'; at = X.ar of the layer"""
    F = z[-3]; r = []
    for f, g, a, k in F3.launches(L, d, inp, o, S, Y, mode, at, *z[:-3], dict(F, fc=F['rc']), *z[-2:]):
        if f is F3._f1: f, a = _f1, (*a, F['fd'], F['fw'], F['one'])
        elif f is F3._k2: a = tuple(F['fd'] if x is F['fn'] else x for x in a)
        r.append((f, g, a, k))
    return r


def patch():
    """fill300 and fuse300 in memory; before fill300.on / init"""
    import fill300 as B, fuse300 as Z
    init0, take0, gates0, conv0 = B.init, B.take, B.gates, B.convert_fill

    def init(n, nl, dev):
        init0(n, nl, dev); X = B.S.X; X.roll = [False] * n; X.visits = [0] * n
        if not X.any_fill: return
        z = lambda t: torch.zeros(n, 32, dtype=t, device=dev); one = torch.tensor([1., 0.], device=dev); X.ar = [torch.full_like(a, -1) for a in X.at[:nl]]
        for f in X.F: f.update(fd=z(torch.uint8), fw=z(torch.int32), rc=z(torch.int32), one=one)

    def take(r, rule):
        X = B.S.X; X.roll[r] = rule == 'roll'; X.visits[r] += X.roll[r]; take0(r, 'fill' if X.roll[r] else rule)

    def gates(j, r):
        gates0(j, r); X = B.S.X; X.ar[j][r] = X.af[j][r] if X.roll[r] else -1
        if X.roll[r]: X.af[j][r] = -1

    def convert_fill(eng, sl, r, *a, **k):
        assert not B.S.X.roll[r], "rule 'roll' has no width step"; return conv0(eng, sl, r, *a, **k)

    def both(*a):
        j, X = int(a[10]), B.S.X; return F3.launches(*a) + (launches(*a[:7], X.ar[j], *a[8:]) if X.any_roll else [])
    B.init, B.take, B.gates, B.convert_fill = init, take, gates, convert_fill; Z._F3 = _ty.SimpleNamespace(launches=both)


def counts():
    """(writes, encodes, 8 a text) [layers, rows, H] of rule 'roll' by the kernels' own counters"""
    import fill300 as B; X = B.S.X
    return torch.stack([f['fw'] for f in X.F]).cpu(), torch.stack([f['rc'] for f in X.F]).cpu(), 8 * torch.tensor(X.visits)[None, :, None]


def on(on0, state, rows):
    """on0 = exact300.on"""
    wr = [x['meta'].get('wr', 'each') for x in rows]; R = [i for i, w in enumerate(wr) if w == 'roll']; X = state.X
    patch(); X.any_roll = bool(R); on0(state, [dict(x, meta=dict(x['meta'], wr='fill')) if w == 'roll' else x for x, w in zip(rows, wr)])
    fin0 = state.finish

    def finish(out, p, la, want, path, kwant):
        bad = fin0(out, p, la, want, path, kwant)
        if not R: return bad
        w, e, k = counts(); n = sum(int(la[r] - p[r]) for r in R); s = w.sum(1); ok = torch.equal(e, w - k) and sum(X.visits) == len(R) and int(s.min()) == int(s.max()) >= n
        np.savez(out + '.r405.npz', rids=[rows[r]['rid'] for r in R], writes=w.numpy(), encodes=e.numpy(), visits=np.array(X.visits), tokens=n)
        print(f"[r405] roll rows {len(R)}: {n} tokens of the texts; writes a head {int(s.min())} (slots run on after a text's end), encodes a head {int(e.sum(1).min())} = writes - 8 a text, all layers, heads and slots: {ok}", flush=True)
        if not ok: bad.append(('encodes of roll rows are not one a token', int(s.min()), int(s.max()), n, X.visits))
        return bad
    state.finish = finish
    print(f'[r405] write rules of this run {sorted(set(wr))}: roll = the oldest of 8 raw writes folded and the matrix rounded at every token, {len(R)} of {len(rows)} rows', flush=True)
