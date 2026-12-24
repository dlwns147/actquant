"""test70tg.py: CPU test of mix70t.py's driver part, on the stand-in of test70g.py (its setup is read from that file; same rows: 0 codec | 1 both layers freed at token 2 | 2 only layer 1 | 3 as 1, ends after step 6). The stand-in feeds
the same inputs whatever comes out, so in EVERY mode the twin must be the codec that was never left, every byte of codes, aux and queue.   E194_SHADOW=1 always.
E194_S = 1: outputs too | 0: outputs == mix68 | rand [E194_BLOCK = L]: signs, statistics | E194_SMAP=mixed: by head.   usage: E194_S=.. | E194_SMAP=mixed  [E194_BLOCK=..]  test70tg.py"""
import os
os.environ['E194_SHADOW'] = '1'; f = os.path.dirname(os.path.abspath(__file__)) + '/test70g.py'; s = open(f).read(); s = s[:s.index('ap0 = B9._apply')]
for a, b in (('import mix70 as X', 'import mix70t as X'), ("'mix70k'", "'mix70tk'"), ('X.K7 = ms.mix70k;', 'X.K8 = ms.mix70tk;'), ('X._more', 'X.X._more'), ('X.row_keys', 'X.X.row_keys'), ('X.step70', 'X.step70t')): assert a in s, a; s = s.replace(a, b)
exec(compile(s, f, 'exec')); ck = T1.check; X.K9 = ms.cmp191k
ap0 = B9._apply; ref, _ = go(CP.step_cmp, RSR, X.X.i0); new, S = go(step_mix, SCH, X.install); LN.ST.clear(); LN.s0 = CP.step_cmp; B9._apply = ap0; law, _ = go(LN.step_lin, SCH, X.X.i0)
fr = {(1, 0), (1, 1), (2, 1), (3, 0), (3, 1)}; ok = lambda n, r: not (r == 3 and n > 5); W = [(n, r, j) for n in range(T_) for r in range(MF) for j in range(NL) if ok(n, r)]; q = {k: sum(int((T1.raw(ref[n]['S'][j, k])[r] != T1.raw(new[n]['S'][j, k])[r]).sum()) for n, r, j in W) for k in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')}
ck(not any(q.values()), f'h1 the twin in every row and mode == the codec that was never left, {T_} steps: differing values {q}'); n1 = n0 = nr = b1 = b0 = 0; same = 0
for n, r, j in W:
    for h in range(H):
        k = int(X.SG[j][h]) if (r, j) in fr and n > 0 else 1; o = lambda l: l[n]['o'][j][r].view(H, V)[h]; e = o(new)
        if k == 1: n1 += 1; b1 += int((o(ref) != e).sum())
        if k == 0: n0 += 1; b0 += int((o(law) != e).sum())
        if k == 2: nr += 1; same += int(torch.equal(o(ref), e))
ck(b1 == b0 == 0, f'h2 outputs: {n1} head-writes with e = 1 or not freed against the codec, {b1} values differ; {n0} with e = 0 against mix68, {b0} differ; {nr} random ones, {same} equal to the codec')
t = X.DIFF[1].sum(0).tolist(); ck(t[0] == 0 and float(X.DIFF[0].max()) < 1e-5, f'h3 shadows: non-zero values of D in e = 1 heads {t[0]} of {t[1]} head-writes; e = 0 state against mix68 {float(X.DIFF[0].max()):.1e}')
st = torch.stack([X.FREE[j]['ST'] for j in range(NL)]); w = st[..., 0].amax(-1); i = X.K8.NAMES.index; ck(w.tolist() == [[0, T_ - 1, 0, 5], [0, T_ - 1, T_ - 1, 5]] and bool((st[..., i('lag1_pairs')] == (st[..., 0] - 1).clamp_min(0)).all()) and bool(torch.isfinite(st).all()), f'h4 statistics only for freed pairs while the row lives; sum of e, row 1 {st[:, 1, :, i("sum_e")].tolist()}')
print('ALL PASS' if not T1.fails else f'FAILED {T1.fails}'); sys.exit(bool(T1.fails))
