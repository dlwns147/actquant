"""E-0126 p4: batched KV flush. engine98f.EngineF._pack_rows packs, per row and attention layer, the finished ring tokens with ~25 small kernels
(per head x ~8 more for per-head layers): ~15,000 launches per decode step at 512 rows (JK128L16: host-bound, 150 ms/step wall vs 78 ms GPU).
Here: one pass over the rows (stage changes exactly as before, per row), then per (layer, widths, T, n tokens) group ONE ring gather, ONE
qpack (leading dims only: group max / min along the last dim -> bitwise equal to the per-row call) and ONE index_put per tensor
(codes / mx / mn) into the whole arena. Env E126_PACK=1 (default 0; set by arms126.add()). Import after engine98y / kvh126."""
import os
import torch
import packed98 as P
import engine98f as EF
import score98 as S8
import engine98i as EI                                           # noqa: F401

ON = os.environ.get('E126_PACK', '1') == '1'
FL = os.environ.get('E126_FL', '1') == '1'          # p8: fused flush kernel (fl126.py)
if FL: import fl126 as FLK
STATS = dict(rows=0, groups=0)
Q = P.Q
_AR = {}


def _ar(n, dev):
    k = (n, str(dev))
    if k not in _AR: _AR[k] = torch.arange(n, device=dev)
    return _AR[k]


def _dst(a, off, w, T, role, nkv, D):
    """whole-arena (all rows) views of one role at byte offset off: (codes, mx, mn) = [MF, nkv, D, TC] / [MF, nkv, T, DC] (K / V), or (bf16, None, None)."""
    G = P.G; MF = a.shape[0]
    if w == 16:
        n = nkv * D * T * 2
        return a[:, off:off + n].view(torch.bfloat16).view(MF, nkv, *((D, T) if role == 'K' else (T, D))), None, None
    n1 = nkv * D * T * w // 8; n2 = nkv * D * (T // G) * 2
    shc = (MF, nkv, D, T * w // 32) if role == 'K' else (MF, nkv, T, D * w // 32)
    shs = (MF, nkv, D, T // G) if role == 'K' else (MF, nkv, T, D // G)
    return (a[:, off:off + n1].view(torch.int32).view(shc), a[:, off + n1:off + n1 + n2].view(torch.bfloat16).view(shs),
            a[:, off + n1 + n2:off + n1 + 2 * n2].view(torch.bfloat16).view(shs))


def _store(a, off, role, w, T, qc, qx, qn, rows, d0, nkv, D, n):
    """write quantised (codes, mx, mn) of [B, nkv, ...] into the arena block at byte offset off (same indices as the per-row put)."""
    G = P.G; dev = qc.device
    ri = rows[:, None, None, None]; hi = _ar(nkv, dev)[None, :, None, None]
    c, mx, mn = _dst(a, off, w, T, role, nkv, D)
    if role == 'K':
        di = _ar(D, dev)[None, None, :, None]
        cc = (d0 * w // 32)[:, None] + _ar(n * w // 32, dev)[None, :]; sc = (d0 // G)[:, None] + _ar(n // G, dev)[None, :]
        c[ri, hi, di, cc[:, None, None, :]] = qc; mx[ri, hi, di, sc[:, None, None, :]] = qx; mn[ri, hi, di, sc[:, None, None, :]] = qn
    else:
        tok = d0[:, None] + _ar(n, dev)[None, :]; ti = tok[:, None, :, None]
        c[ri, hi, ti, _ar(D * w // 32, dev)[None, None, None, :]] = qc
        mx[ri, hi, ti, _ar(D // G, dev)[None, None, None, :]] = qx; mn[ri, hi, ti, _ar(D // G, dev)[None, None, None, :]] = qn


def _put_batch(a, off, role, w, T, X, rows, d0, nkv, D):
    """X [B, nkv, n, D] rotated bf16 (ring order already resolved) -> positions [d0_b, d0_b + n) of rows; same bytes as ArenaLayer.put per row."""
    dev = X.device; B, _, n, _ = X.shape
    if w == 16:
        c, _, _ = _dst(a, off, w, T, role, nkv, D)
        ri = rows[:, None, None, None]; hi = _ar(nkv, dev)[None, :, None, None]; tok = d0[:, None] + _ar(n, dev)[None, :]
        if role == 'K': c[ri, hi, _ar(D, dev)[None, None, :, None], tok[:, None, None, :]] = X.transpose(2, 3)
        else: c[ri, hi, tok[:, None, :, None], _ar(D, dev)[None, None, None, :]] = X
        return
    if role == 'K': X = X.transpose(2, 3)
    qc, qx, qn = Q.qpack(X.contiguous(), w)
    _store(a, off, role, w, T, qc, qx, qn, rows, d0, nkv, D, n)


def _put_heads(a, offs, role, ws, T, X, rows, d0, D):
    """per-head layer: heads of equal width share ONE qpack (leading dims only -> bitwise equal to one call per head), stores per head."""
    n = X.shape[2]; by = {}
    for h, w in enumerate(ws): by.setdefault(w, []).append(h)
    for w, hs in by.items():
        if w == 16 or len(hs) == 1:
            for h in hs: _put_batch(a, offs[h], role, w, T, X[:, h:h + 1], rows, d0, 1, D)
            continue
        Xs = X[:, hs]
        if role == 'K': Xs = Xs.transpose(2, 3)
        qc, qx, qn = Q.qpack(Xs.contiguous(), w)
        for j, h in enumerate(hs): _store(a, offs[h], role, w, T, qc[:, j:j + 1], qx[:, j:j + 1], qn[:, j:j + 1], rows, d0, 1, D, n)


def _flush(s, sl, groups):
    W, dev = EF.W, s.dev
    for (i, wk, wv, T, n), lst in groups.items():
        Ly = sl.cache.layers[i]; nkv, D = Ly.nkv, Ly.D
        rd = torch.tensor([[r for r, _ in lst], [d for _, d in lst]], dtype=torch.long).pin_memory().to(dev, non_blocking=True)   # no host sync: the CPU runs ahead of the decode graph
        rows, d0 = rd[0], rd[1]
        if FL:
            FLK.flush(Ly, 'K', wk, T, rows, d0, n); FLK.flush(Ly, 'V', wv, T, rows, d0, n); STATS['groups'] += 1; continue
        pos = (d0[:, None] + _ar(n, dev)[None, :]) % W                          # [B, n]
        Xk = Ly.wk[rows[:, None], :, pos].permute(0, 2, 1, 3); Xv = Ly.wv[rows[:, None], :, pos].permute(0, 2, 1, 3)   # [B, nkv, n, D]
        ph = getattr(Ly, 'ph', None)
        for role, w, X, a in (('K', wk, Xk, Ly.ak), ('V', wv, Xv, Ly.av)):
            if isinstance(w, tuple):
                offs = Ly.ok_ if role == 'K' else Ly.ov_
                _put_heads(a, offs, role, w, T, X, rows, d0, D)
            else: _put_batch(a, 0, role, w, T, X, rows, d0, nkv, D)
        STATS['groups'] += 1


def _pack_rows(s, sl):
    groups = {}
    for r in range(EF.MF):
        if sl.items[r] is None: continue
        n = int(sl.lens[r]); t = s._target(n); d0 = sl.done.get(r, 0)
        if t <= d0: continue
        ch = False
        for i in s.att:
            Ly = sl.cache.layers[i]; stages, until, cur = sl.rows[r][i]; new = S8.stage_of(n, until)
            if new > cur:
                wk, wv, T = stages[cur]
                K = Ly.get(r, 'K', wk, T, d0); V = Ly.get(r, 'V', wv, T, d0)
                for x in range(cur + 1, new + 1):
                    w = stages[x][0]
                    if w < 16 and d0: K = S8._fqK(K, w); V = S8._fqV(V, w)
                wk, wv, T = stages[new]; Ly.clear(r)
                if d0: Ly.put_all(r, 'K', wk, T, K); Ly.put_all(r, 'V', wv, T, V)
                sl.rows[r][i][2] = new; ch = True
            wk, wv, T = stages[sl.rows[r][i][2]]
            groups.setdefault((i, wk, wv, T, t - d0), []).append((r, d0))
        sl.done[r] = t; STATS['rows'] += 1
        if ch: sl.set_meta(r)
    _flush(s, sl, groups)


if ON: EF.EngineF._pack_rows = _pack_rows
