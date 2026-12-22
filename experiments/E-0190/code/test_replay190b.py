"""Tests of replay190b / score190b (container env187; TEST_DEV=cpu default). Synthetic record of test_replay190.
N1 HX arm == replay190's HX arm; eps_B = infinity: BDR, BDR-R == HX and BDR-N == HXN, bit for bit   N2 zero phase == plain nearest at 2 bit
N3 Eq. 9 against a literal per-element loop over the enumerated legal levels, all widths   N4 Lemma 1 of the paper on the switched elements (widths >= 3)
N5 closed loop of single heads with the literal rule == run_chunk; matrix + queue part == rread   N6 scorer, planted answers (eps_B = 0 overflowed to NaN)"""
import os, sys, tempfile
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
exec(open(HERE + '/test_replay190.py').read().split("\nfor n, f in (('a'")[0])      # its helpers only (importing it would run its tests): make_rec, bases_of, sample, check, heads, ...
import replay190b as RB, score190b as SB
cod = RB.CodecB(DEV); INF = float('inf'); R = make_rec(20); B, _, _ = bases_of([R, make_rec(20, 'h1_R0', 1)], 6)


def literal(s, d, L, thr, i0):
    """Eq. 9 for one element: L = decoded legal levels in ascending order, i0 = index of Q(s+d), thr = eps_B Delta"""
    dt = L[i0] - s; j = i0
    if dt * d < 0 and abs(d) > thr: j = i0 + (1 if d > 0 else -1)
    return L[j] if 0 <= j < len(L) else L[i0]


def levels_of(sp, b, ph): return [sp * max(-3., min(3., z - 2 * ph)) for z in (-3., -1., 1., 3.)] if b == 2 else [sp * z for z in range(-(2 ** (b - 1) - 1), 2 ** (b - 1))]


o9, _ = R9.run_chunk(R, heads, cod, DEV, B, list(range(8)), (8.0,)); o, arms = RB.run_chunk(R, heads, cod, DEV, (INF, 0.2), track=('HX', 'HXN', 'BDR', 'BDR-R', 'BDR-N')); ix = {a: n for n, a in enumerate(arms)}
df = max(float(np.abs(o[k][:, 0] / np.where(o9[k][:, 0] == 0, 1, o9[k][:, 0]) - (o9[k][:, 0] != 0)).max()) for k in ('rread', 'rread_late', 'ferr', 'e2', 'clip', 'flip', 'acc', 'ind')); check(df <= (0 if DEV.type == 'cpu' else 1e-6), f'N1 HX arm == replay190 HX arm, largest relative difference {df}')
df = {L: max(float(np.abs(o[k][:, ix[(L, INF)]] - o[k][:, ix[(r, INF)]]).max()) for k in RB.STATS + RB.TSTATS if k != 'rev') for L, r in (('BDR', 'HX'), ('BDR-R', 'HX'), ('BDR-N', 'HXN'))}; check(max(df.values()) == 0, f'N1 eps_B = infinity == no BDR in every statistic, largest difference {df}')
w0 = np.array([BITS[j][h] for j, h in heads]); fs = o['flip'][:, ix[('BDR', 0.2)]] / 20; hn = o['rread'][:, ix[('HXN', INF)]] == o['rread'][:, 0]; check(fs.min() > 0 and np.array_equal(hn, w0 > 2), f'N1 eps_B = 0.2 switches {fs.min():.4f} to {fs.max():.4f} of the elements; HXN differs from HX at width 2 only')
x, bits, w, t, psi = sample(2); n = len(bits); z1 = torch.ones_like(t); p0 = torch.full_like(psi, RB.PSI0); check(float(RP.quad(z1, p0).abs().max()) == 0 and float((cod.q(x, bits, w, z1, p0)[0] != cod.fitn(x, bits, w)[3]).double().mean()) <= (0 if DEV.type == 'cpu' else 1e-5), 'N2 phase is exactly 0 and the encode equals the codec\'s plain nearest at every width')
g = torch.Generator().manual_seed(5); tot, bad, mv, lem, nl = 0, 0, {}, 0, 0
for nm, t_, p_ in (('quad', t, psi), ('nearest', z1, p0)):
    d = torch.randn(n, K, V, generator=g).to(DEV) * x.abs().mean((1, 2), keepdim=True) * 2.0 / (2.0 ** bits)[:, None, None]; s = x - d; dec, alt, ok, clip = R9.candidates(cod, x, bits, w, t_, p_); step = RD.levels(bits)[1] * cod.sp.abs(); ph = RP.quad(t_, p_)
    for eps in (0.0, 0.1, 0.3):
        fl, rev = RB.bdr(dec, alt, ok, step, s, d, eps); on = torch.where(fl, alt, dec)
        for i in range(n):
            b = int(bits[i]); S_, D_, SP, DE, ON, PH = (y[i, :, :6].double().cpu().numpy() for y in (s, d, cod.sp, dec, on, ph))
            for j in range(K):
                for v in range(6):
                    L = levels_of(SP[j, v], b, PH[j, v]); i0 = int(np.argmin(np.abs(np.array(L) - DE[j, v]))); r = literal(S_[j, v], D_[j, v], L, eps * (2 if b == 2 else 1) * SP[j, v], i0); tot += 1; bad += abs(r - ON[j, v]) > 1e-5 * abs(SP[j, v])
            mv[(nm, b, eps)] = round(float(fl[i].double().mean()), 4)
        h = fl & (bits > 2)[:, None, None]; dn, dd, st_ = (alt - s)[h], d[h], step[h]; nl += int(h.sum()); lem += int(((dn * dd <= 0) | (dd.abs() >= 0.5001 * st_) | (dn.abs() > 1.0001 * st_) | (dn.abs() * eps > 1.0001 * dd.abs())).sum())
check(bad == 0, f'N3 rule == literal Eq. 9 on {tot} elements ({bad} differ; widths 2-8, quad and plain nearest, eps_B 0, 0.1, 0.3); switched shares at eps_B 0.1 {({k[:2]: v for k, v in mv.items() if k[2] == 0.1})}')
check(lem == 0 and nl > 0, f'N4 Lemma 1 on {nl} switched elements: the new effective update has the sign of d, |d| < Delta / 2, |d~\'| < Delta and < |d| / eps_B ({lem} violations)')
T0 = 4; R4 = dict(R, T=T0, inputs={k: v[:T0] for k, v in R['inputs'].items()}); o4, ar = RB.run_chunk(R4, heads, cod, DEV, (0.1,), torch.float64, track=RB.LAYS); mx = 0.0
for (j, h) in ((0, 0), (0, 1)):
    for L in RB.LAYS:
        X = {k: v[:, 0].double().cpu() for k, v in RP.prep(R4['inputs'], [(j, h)], Hk, H, DEV, True, torch.float64).items()}; I_ = R['init'][j]; dq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).double(); O, P, Q = I_['O0'][h].double(), dq(I_['qp'][:, h], I_['qps'][:, h]), dq(I_['qv'][:, h], I_['qvs'][:, h])
        Sx = O + P.T @ Q; b = BITS[j][h]; bt = torch.tensor([b], device=DEV); ps = cod.psi([(j, h)], DEV); acc = 0.0
        for i in range(T0):
            q, k, v, a, be = (X[z][i] for z in 'qkvab'); A = a * (torch.eye(K, dtype=torch.float64) - be * torch.outer(k, k)); Sx = A @ Sx + be * torch.outer(k, v); R8 = RP.fp8_rows((P @ A.T).to(DEV)).cpu(); x_ = A @ O + torch.outer(R8[0], Q[0]); s = A @ O if L == 'BDR-R' else a * O; d = x_ - s
            tt, pp = (torch.ones(1, dtype=torch.long, device=DEV), torch.full_like(ps, RB.PSI0)) if L == 'BDR-N' else (torch.tensor([37 + i], device=DEV), ps); acc += float((q @ (x_ + R8[1:].T @ Q[1:] + be * torch.outer(k, v) - Sx)).pow(2).sum())
            _, z, rf, c = cod.q(x_.float()[None].to(DEV), bt, R['layers'][j]['w'][h][None].to(DEV), tt, pp); z, sp, ph, s_, d_ = (y.double().cpu().numpy() for y in (z[0], (rf * c)[0], RP.quad(tt, pp)[0], s, d)); out = np.zeros((K, V))
            for r in range(K):
                for m in range(V): out[r, m] = literal(s_[r, m], d_[r, m], levels_of(sp[r, m], b, ph[r, m]), 0.1 * (2 if b == 2 else 1) * sp[r, m], int((z[r, m] + 3) / 2) if b == 2 else int(z[r, m] + 2 ** (b - 1) - 1))
            O = torch.tensor(out); P = torch.cat([R8[1:], RP.fp8_rows((be * k)[None].to(DEV)).cpu()]); Q = torch.cat([Q[1:], RP.fp8_rows(v[None].to(DEV)).cpu()])
        mx = max(mx, abs(acc / o4['rread'][heads.index((j, h)), ar.index((L, 0.1))] - 1))
check(mx < 1e-4, f'N5 {T0} closed-loop writes, 2 heads x 3 layouts, literal rule == run_chunk (fp64): largest relative difference of rread {mx:.1e}'); sm = float(np.nanmax(np.abs(o4['rdec'] / o4['rread'] - 1))); check(sm < 1e-9, f'N5 matrix + queue part == rread ({sm:.1e})')
with tempfile.TemporaryDirectory() as td:
    rid = [f'h{i:02d}_R0' for i in range(12)]; Fo = CW.folds(rid); os.makedirs(td + '/a'); os.makedirs(td + '/b'); rg = np.random.default_rng(1); w_ = np.array([2, 3, 4, 6, 8] * 6 + [2, 3]); hd = np.array([(0, h) for h in range(32)])
    aa = [('HX', '-', 0.), ('DIAG', '-', 0.)] + [(L, f, l) for f in 'AB' for L in (*R9.RSRL, 'FLIP') for l in R9.LAMS]; ab = RB.arms_of(); best = dict(A=.3, B=.1)
    for r in rid:
        own, ot = ('A', 'B') if r in Fo['A'] else ('B', 'A'); e = rg.uniform(1, 2, 32)[:, None]; fa = np.array([1. if L in ('HX', 'DIAG') else .6 if l == 32 else .8 for L, f, l in aa]); fb = np.array([1. if L == 'HX' else 1.1 if L == 'HXN' else .9 if y == best[own] else .95 if y == best[ot] else np.nan if y == 0 else 1.2 for L, y in ab])
        np.savez(f'{td}/a/{r}.npz', **{k: e * fa * (.5 if k.startswith('ind') else 1) for k in SC.KEYS}, heads=hd, w0=w_, arm_layout=[a[0] for a in aa], arm_fold=[a[1] for a in aa], arm_lam=[a[2] for a in aa], T=20, n_open=3, rid=r, fit_A=Fo['A'], fit_B=Fo['B'])
        np.savez(f'{td}/b/{r}.npz', **{k: e * fb * (.5 if k.startswith('ind') else 1) for k in RB.STATS + RB.TSTATS}, heads=hd, w0=w_, arm_layout=[a[0] for a in ab], arm_eps=[a[1] for a in ab], T=20, rid=r)
    ld = lambda: SC.load([f'{td}/a/{r}.npz' for r in rid]); D = ld(); df = SB.merge(D, [f'{td}/b/{r}.npz' for r in rid[::-1]]); r = SB.score(D); SB.show(dict(r, grid={}, HXN={}, layouts={}, split={})); t = r['layouts']['total']; sp = r['split']['BDR']['total']
    check(df == 0 and r['eps']['BDR'] == best and abs(t['BDR']['rread']['m'] - .95) < 1e-9 and abs(t['RSR-W']['rread']['m'] - .6) < 1e-9 and abs(r['RSR-W over']['total']['BDR']['m'] - .6 / .95) < 1e-9 and abs(r['BDR-N/HXN']['total']['m'] - .95 / 1.1) < 1e-9 and abs(sp['d_acc']['m'] + .05) < 1e-9 and abs(sp['d_ind']['m'] + .025) < 1e-9,
          f'N6 eps_B picked on one fold {r["eps"]["BDR"]}, reported on the other: BDR {t["BDR"]["rread"]["m"]:.3f}, RSR-W / BDR {r["RSR-W over"]["total"]["BDR"]["m"]:.3f}, paired by record id')
    try: SB.merge(ld(), [f'{td}/b/{r}.npz' for r in rid[1:]]); ref = False
    except AssertionError: ref = True
    check(ref, 'N6 refuses different sets of histories')
print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'); sys.exit(1 if fails else 0)
