"""Tests of calw190 / replay190 / score190 on tiny synthetic records (container env187; TEST_DEV=cpu default, cuda = the engine's own codec fit).
usage: test_replay190.py [a|b|c|d|all]
a  A1 lam = 0 arms and the HX arm == replay187d's HX, bit for bit   A2 every chosen value is a legal decode, only the two levels around x, no choice outside the range; clip count
   A3 vectorised rule == literal per-element loop of plan.md's rule   A4 DIAG: same choice for any lam and diagonal weight
b  B1 greedy against nearest and the exhaustive optimum, small K     B2 energy inside U and inflation on random data with the real codec, by width and lam
d  D1 FLIP with D = I == RSR-W   D2 diag(D W D) == diag(W), same eigenvalues, other sign relations   D3 M and C recursions == brute-force sums over propagated single-write errors   D4 matrix + queue part == rread's error
c  C1 W == brute-force sum of g g^T   C2 tr(E^T W E) == propagated read error of one injected E   C3 basis of a fold does not depend on the other fold; overlap refused   C4 scorer, known answers"""
import os, sys, tempfile, itertools
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calw190 as CW, replay190 as R9, score190 as SC
import replay187 as RP, replay187d as RD
K = V = 128; NL, H, Hk, M = 2, 4, 2, 8; BITS = [[2, 3, 4, 8], [6, 2, 3, 4]]; DEV = torch.device(os.environ.get('TEST_DEV', 'cpu')); part = sys.argv[1] if len(sys.argv) > 1 else 'all'
torch.manual_seed(0); cod = RD.CodecD(DEV); fails = []; heads = [(j, h) for j in range(NL) for h in range(H)]


def check(c, m): print(('ok   ' if c else 'FAIL ') + m, flush=True); (None if c else fails.append(m))


def make_rec(T, rid='h0_R0', seed=0):
    """replay187 record format; queries and keys with a decaying spectrum in a fixed random rotation, so the read directions are concentrated and shared by histories"""
    g = torch.Generator().manual_seed(100 + seed); rn = lambda *s: torch.randn(*s, generator=g); Q = torch.linalg.qr(torch.randn(K, K, generator=torch.Generator().manual_seed(9)))[0] * (torch.arange(1, K + 1) ** -0.7)
    inp = dict(q=(rn(T, NL, Hk, K) @ Q.T).bfloat16(), k=(rn(T, NL, Hk, K) @ Q.T).bfloat16(), v=(rn(T, NL, H, V) * 0.5).bfloat16(), g=torch.log(0.95 + 0.049 * torch.rand(T, NL, H, generator=g)), b=(0.1 + 0.8 * torch.rand(T, NL, H, generator=g)).bfloat16())
    f8 = lambda x: ((x / (x.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), x.abs().amax(-1) / 448); init, layers = {}, {}
    for j in range(NL):
        w = torch.rand(H, K, generator=g) + 0.5; bt = torch.tensor(BITS[j]); O = cod.q((rn(H, K, V) * 0.05).to(DEV), bt.to(DEV), w.to(DEV), torch.full((H,), 36, device=DEV), cod.psi([(j, h) for h in range(H)], DEV))[0].cpu()
        (cp, sp), (cv, sv) = f8(rn(M, H, K) * 0.05), f8(rn(M, H, V) * 0.5); init[j] = dict(O0=O, qp=cp, qps=sp, qv=cv, qvs=sv, TT0=37); layers[j] = dict(bits=bt.int(), w=w, l2=True)
    return dict(rid=rid, kind='R', t0=0, T=T, NL=NL, H=H, Hk=Hk, inputs=inp, init=init, layers=layers, snap={}, snap_heads=torch.zeros(0, 2, dtype=torch.long))


def bases_of(rs, hor=8):
    st = {r['rid']: CW.hist_stats(r, heads, DEV, hor, 1) for r in rs}; F = CW.folds(st); return {n: CW.fit(st, F[n]) for n in 'AB'}, F, st


def sample(n_per=2, scale=0.05):
    """random pre-encode states at every width: x, bits, w, t, psi"""
    n = 5 * n_per; bits = torch.tensor(RP.WIDTHS, device=DEV).repeat(n_per); return torch.randn(n, K, V, device=DEV) * scale * (0.3 + torch.rand(n, K, 1, device=DEV)), bits, torch.rand(n, K, device=DEV) + 0.5, torch.arange(n, device=DEV) + 37, cod.psi([(0, i % H) for i in range(n)], DEV)


def part_a():
    R = make_rec(12); B, _, _ = bases_of([R, make_rec(12, 'h1_R0', 1)], 6); o, arms = R9.run_chunk(R, heads, cod, DEV, B, list(range(len(heads))), (0.0, 8.0), rand=True); d = RD.run_chunk(R, heads, cod, DEV, ['HX'], attr=False); ow = [RP.WIDTHS.index(BITS[j][h]) for j, h in heads]; ih = np.arange(len(heads))
    df = {k: float(np.abs(o[k][:, 0] / d[k2][ih, 0, ow] - 1).max()) for k, k2 in (('rread', 'rread'), ('ferr', 'ferr'), ('e2', 'e2c'))}; check(max(df.values()) <= (0 if DEV.type == 'cpu' else 1e-6), f'A1 HX arm == replay187d HX at own width, largest relative difference {df}')
    z = [n for n, a in enumerate(arms) if a[2] == 0 and a[0] not in ('HX', 'DIAG')]; dz = max(float(np.abs(o[k][:, z] - o[k][:, :1]).max()) for k in ('rread', 'rread_late', 'ferr', 'e2', 'e2_s', 'e2clip', 'clip', 'flip')); check(dz == 0 and len(z) == 9, f'A1 {len(z)} arms with lam = 0 == HX arm in every statistic (largest difference {dz})')
    nz = [n for n, a in enumerate(arms) if a[2] > 0]; check(float(o['flip'][:, nz].min()) > 0, f'A1 arms with lam = 8 do change codes (flip share {o["flip"][:, nz].min() / 12:.3f} to {o["flip"][:, nz].max() / 12:.3f})')
    ri = [n for n, a in enumerate(arms) if a[2] > 0]; r_ = 1 - o['e2U_s'][:, ri] / o['e2U_HX_s'][:, ri]; check(bool((r_ > 0).all()) and np.allclose(o['e2U_s'][:, z], o['e2U_HX_s'][:, z], rtol=1e-6), f'A1 same-input statistics: lam = 0 removes nothing inside U, lam = 8 removes {r_.min():.2f} to {r_.max():.2f} in every head and arm')
    x, bits, w, t, psi = sample(); dec, alt, ok, clip = R9.candidates(cod, x, bits, w, t, psi); n = len(bits); U = R9.rand_basis([(0, i) for i in range(n)]).to(DEV); fl = R9.rsr(dec - x, alt - x, ok, U, torch.full((n,), 8.0, device=DEV)); on = torch.where(fl, alt, dec); bad, nc, slack = 0, 0, {}
    _, z0, rf, c = cod.q(x, bits, w, t, psi); sp = rf * c
    for i in range(n):
        b = int(bits[i]); lv = torch.tensor([-3., -1., 1., 3.], device=DEV) if b == 2 else torch.arange(-(2 ** (b - 1) - 1), 2 ** (b - 1), device=DEV).float()
        L = torch.stack([cod.D.dec_mode(1, sp[i], torch.full_like(sp[i], float(l)), RP.quad(t[i:i + 1], psi[i:i + 1])[0]) if b == 2 else sp[i] * l for l in lv], -1); lo, hi = L.amin(-1), L.amax(-1)
        below = torch.where(L <= x[i][..., None], L, torch.full_like(L, -1e9)).amax(-1); above = torch.where(L >= x[i][..., None], L, torch.full_like(L, 1e9)).amin(-1); out = (x[i] < lo) | (x[i] > hi)
        bad += int(((on[i] != below) & (on[i] != above)).sum()); bad += int((fl[i] & out).sum()); nc += int((out != clip[i]).sum()); slack[b] = round(float((ok[i] & ((alt - x)[i].abs() < (dec - x)[i].abs())).double().mean()), 5)
    check(bad == 0, f'A2 chosen values are one of the two legal levels around x, none chosen outside the range: {bad} violations of {n * K * V}'); check(nc == 0, f'A2 clip flag == x outside the decodable range ({nc} mismatches); clip share by width {dict(zip(bits.tolist()[:5], [round(float(v), 4) for v in clip.double().mean((1, 2))[:5]]))}')
    print('   share of elements where the other level is nearer than HX\'s (codec thresholds before the decode clamp), by width:', slack)
    dd, aa = (dec - x).double(), (alt - x).double(); mm = 0
    for i, v in itertools.product(range(n), range(3)):
        z_ = torch.zeros(8, dtype=torch.float64, device=DEV)
        for j in range(K):
            u = U[i, j].double(); e0, e1 = dd[i, j, v], aa[i, j, v]; J = lambda e: float(e * e + 8.0 * (z_ + e * u).pow(2).sum()); f = bool(ok[i, j, v]) and J(e1) + max(0.0, float(e0 * e0 - e1 * e1)) < J(e0); mm += f != bool(fl[i, j, v]); z_ = z_ + (e1 if bool(fl[i, j, v]) else e0) * u
    check(mm <= 1, f'A3 vectorised rule == literal loop of e^2 + lam |z + e u|^2 in fp64 (D < 0 counted as 0): {mm} of {n * 3 * K} choices differ (at most 1: fp32 tie)')
    D = (alt - x) ** 2 - (dec - x) ** 2; ref = ok & (D < 0); df = sum(int((ref != (ok & (D * (1 + l * torch.rand(n, K, 1, device=DEV) * 8) < 0))).sum()) for l in (2., 8., 32.)); check(df == 0, f'A4 DIAG choice is the same for lam 2, 8, 32 and random diagonal weights ({df} differences); switched share {float(ref.double().mean()):.5f}')


def part_b():
    g = torch.Generator().manual_seed(3); Ks, Vs, r = 12, 200, 3
    for nm, step in (('equal steps', torch.ones(1, Ks, 1)), ('unequal steps', 0.3 + 1.7 * torch.rand(1, Ks, 1, generator=g))):
        x = torch.randn(1, Ks, Vs, generator=g) * 1.2; y = x / step; z = torch.round(y).clamp(-3, 3); e0 = z * step - x; za = z + torch.where(e0 < 0, 1., -1.); e1 = za * step - x; ok = za.abs() <= 3; Ut = torch.linalg.qr(torch.randn(Ks, r, generator=g))[0][None]
        for lam in (2., 8., 32.):
            J = lambda e: (e * e).sum(-2) + lam * torch.einsum('...kv,kr->...vr', e, Ut[0]).pow(2).sum(-1); fl = R9.rsr(e0, e1, ok, Ut, torch.tensor([lam])); jn, jg = J(e0)[0], J(torch.where(fl, e1, e0))[0]
            al = torch.tensor(list(itertools.product((False, True), repeat=Ks)))[:, :, None]; valid = (~al | ok).all(1); best = torch.where(valid, J(torch.where(al, e1, e0)), torch.full((1, 1), 1e9)).amin(0); gap = float((jn.sum() - jg.sum()) / (jn.sum() - best.sum()))
            check(float(jg.mean()) <= float(jn.mean()) and bool((best <= jg + 1e-4).all()), f'B1 {nm}, K {Ks}, r {r}, lam {lam:g}: objective / nearest: greedy {float(jg.sum() / jn.sum()):.3f}, optimum {float(best.sum() / jn.sum()):.3f} (greedy gets {gap:.0%} of the possible gain); greedy worse than nearest in {float((jg > jn + 1e-5).double().mean()):.1%} of columns')
    x, bits, w, t, psi = sample(2); n = len(bits); dec, alt, ok, _ = R9.candidates(cod, x, bits, w, t, psi); e0, e1 = dec - x, alt - x; al = lambda E, U: torch.einsum('nkv,nkr->nvr', E, U).pow(2).sum((1, 2))
    for r in (8, 16):
        U = R9.rand_basis([(1, i) for i in range(n)], r).to(DEV)
        for lam in (2., 8., 32.):
            fl = R9.rsr(e0, e1, ok, U, torch.full((n,), lam, device=DEV)); E = torch.where(fl, e1, e0); f = lambda v: [round(float(q), 2) for q in v.view(2, 5).mean(0)]; rho, m = 1 - al(E, U) / al(e0, U), E.pow(2).sum((1, 2)) / e0.pow(2).sum((1, 2)); J = lambda e: float((e.pow(2).sum((1, 2)) + lam * al(e, U)).sum())
            check(bool((rho > 0).all()) and J(E) < J(e0), f'B2 r {r} lam {lam:g}: removed inside U (widths 2, 3, 4, 6, 8) {f(rho)}, inflation m {f(m)}, objective / nearest {J(E) / J(e0):.3f}')


def part_c():
    T, hor = 24, 8; R = make_rec(T); W, Q, _ = CW.hist_stats(R, heads, DEV, hor, 3); X = {k: v.double().cpu() for k, v in RP.prep(R['inputs'], heads, Hk, H, DEV, True).items()}; I = torch.eye(K, dtype=torch.float64); A = lambda t, n: X['a'][t, n] * (I - X['b'][t, n] * torch.outer(X['k'][t, n], X['k'][t, n])); rel = []
    for n in range(len(heads)):
        S = torch.zeros(K, K, dtype=torch.float64)
        for t in range(0, T - hor, 3):
            Pm = I
            for s in range(1, hor + 1): Pm = Pm @ A(t + s, n); g = Pm @ X['q'][t + s, n]; S += torch.outer(g, g)
        rel.append(float((S - W[n]).abs().max() / S.abs().max()))
    check(max(rel) < 1e-5, f'C1 W == sum over writes and reads of g g^T with g = A_(t+1) .. A_(t+s) q_(t+s): largest relative difference {max(rel):.1e}; E[qq^T] {float((Q - torch.einsum("tnk,tnl->nkl", X["q"], X["q"])).abs().max() / Q.abs().max()):.1e}')
    T1 = hor + 1; R1 = dict(R, T=T1, inputs={k: v[:T1] for k, v in R['inputs'].items()}); W1 = CW.hist_stats(R1, heads, DEV, hor, 1)[0]; E0 = torch.randn(len(heads), K, V, dtype=torch.float64) * 0.01; Sx = torch.randn(len(heads), K, V, dtype=torch.float64); S = Sx + E0; rd = torch.zeros(len(heads), dtype=torch.float64)
    for t in range(1, T1): S, _ = RP.gdn(S, *(X[k][t] for k in 'kvab')); Sx, _ = RP.gdn(Sx, *(X[k][t] for k in 'kvab')); rd += torch.einsum('nk,nkv->nv', X['q'][t], S - Sx).pow(2).sum(-1)
    q = torch.einsum('nkv,nkl,nlv->n', E0, W1, E0); check(float((q / rd - 1).abs().max()) < 1e-5, f'C2 tr(E^T W E) == summed squared read error of E injected at write 0 and carried by exact writes over {hor} reads: largest relative difference {float((q / rd - 1).abs().max()):.1e}')
    rs = [make_rec(12, f'h{i}_R0', i) for i in range(4)]; B, F, st = bases_of(rs, 6); st2 = {r: (tuple(x * 0 + torch.rand(x.shape, dtype=torch.float64) for x in v) if r in F['B'] else v) for r, v in st.items()}; B2 = CW.fit(st2, F['A']); same = all(np.array_equal(B['A'][k], B2[k]) for k in B2)
    st3 = {r: v for r, v in st.items() if r in F['A']}; B3 = CW.fit(st3, F['A']); same &= all(np.array_equal(B['A'][k], B3[k]) for k in B3); dif = not np.array_equal(CW.fit(st2, F['B'])['U_W'], B['B']['U_W'])
    check(same and dif and not set(F['A']) & set(F['B']) and CW.folds(list(st)[::-1]) == F, f'C3 basis A unchanged when fold B is replaced by noise or absent, basis B does change; folds disjoint and independent of the file order {F}')
    s0 = CW.stat0a(st, F, B); W0 = CW.norm(st[F['A'][0]][0]); U = torch.tensor(B['B']['U_W'][..., :8]).double(); i = list(s0['rids']).index(F['A'][0]); check(np.allclose(s0['dir_W'][i], torch.einsum('nkr,nkl,nlr->n', U, W0, U)) and np.all(s0['dir_W'] <= s0['dir_own'] + 1e-9) and np.all(s0['raw_W'] <= s0['raw_own'] + 1e-9), f'C3 0a uses the other fold\'s basis; synthetic shares raw {s0["raw_W"].mean():.3f} dir {s0["dir_W"].mean():.3f} own-history ceilings {s0["raw_own"].mean():.3f} {s0["dir_own"].mean():.3f}')
    with tempfile.TemporaryDirectory() as td:
        def save(a, b):
            for n, f, e in (('A', a, b), ('B', b, a)): np.savez(f'{td}/basis_{n}.npz', **B[n], heads=np.array(heads), fit_rids=np.array(f), eval_rids=np.array(e))
        save(F['A'], F['B']); R9.load_bases(td); save(F['A'], F['B'] + F['A'][:1])
        try: R9.load_bases(td); ref = False
        except AssertionError: ref = True
        check(ref, 'C3 replay190 refuses bases whose folds share a history')
        # C4: 32 heads, 12 histories; fold A likes lam 8, fold B likes lam 2; the out-of-fold ratios are planted
        for f in os.listdir(td): os.remove(f'{td}/{f}')
        rid = [f'h{i:02d}_R0' for i in range(12)]; Fo = CW.folds(rid); arms = [('HX', '-', 0.), ('DIAG', '-', 0.)] + [(L, f, l) for f in 'AB' for L in (*R9.RSRL, 'FLIP') for l in R9.LAMS]; rg = np.random.default_rng(1); w0 = np.array([2, 3, 4, 6, 8] * 6 + [2, 3]); hd = np.array([(0, h) for h in range(32)])
        def wr(sc, rnd, ai=(.7, .7)):
            for r in rid:
                own = 'A' if r in Fo['A'] else 'B'; e = rg.uniform(1, 2, 32); e[5] = 500.0; S = np.zeros((32, len(arms)))
                for n, (L, f, l) in enumerate(arms): S[:, n] = e * (1 if L in ('HX', 'DIAG') else rnd if L == 'FLIP' else ((0.3 if l == dict(A=8., B=2.)[f] else 0.4) if f == own else sc if l == dict(A=8., B=2.)[f] else 0.01))
                np.savez(f'{td}/{r}.npz', **{k: (S * 0.5 if k in ('e2U', 'e2U_s') else np.repeat(S[:, :1], len(arms), 1) if k in ('e2U_HX', 'e2U_HX_s') else plant(k, S, arms, ai)) for k in SC.KEYS}, heads=hd, w0=w0, arm_layout=[a[0] for a in arms], arm_fold=[a[1] for a in arms], arm_lam=[a[2] for a in arms], T=20, n_open=3, rid=r, fit_A=Fo['A'], fit_B=Fo['B'])
            return SC.score(SC.load(sorted(f'{td}/{r}.npz' for r in rid)))
        p, u, f1, f2 = wr(.7, .9), wr(.9, .97), wr(.97, 1.2), wr(.7, .7); x = p['layouts']['total']['RSR-W']
        check([y['verdict'] for y in (p, u, f1, f2)] == ['PASS', 'UNRESOLVED', 'FAIL', 'FAIL'] and p['lam']['RSR-W'] == dict(A=8., B=2.), f'C4 verdicts PASS / UNRESOLVED / FAIL (ratio) / FAIL (not better than FLIP); lam picked on the fitting fold {p["lam"]["RSR-W"]} although another lam is best out of fold')
        check(abs(x['rread']['m'] - .7) < 1e-9 and abs(x['m']['m'] - .7) < 1e-9 and abs(x['rho_same']['m'] - (1 - .5 * .7)) < 1e-9 and abs(x['m_same']['m'] - .7) < 1e-9 and abs(x['rho']['m'] - (1 - .5 * .7)) < 1e-9 and abs(p['RSR-W/FLIP']['total']['m'] - .7 / .9) < 1e-9, 'C4 ratios of sums, m, rho, RSR-W / FLIP')
        rr = [wr(.7, .9, a_)['reading']['RSR-W'].split(':')[0] for a_ in ((.7, .8), (1.3, .8), (1.3, 1.1), (.7, 1.1))]; check('both reduced' in rr[0] and 'accumulated NOT' in rr[1] and 'NOT reduced' in rr[2] and 'although' in rr[3] and abs(p['writes']['RSR-W']['total']['acc/HX']['m'] - .7) < 1e-9, f'C4 readings {rr}')
        t10 = p['top10']; check(t10['heads'][0]['head'] == [0, 5] and t10['share_HX']['m'] > .9 and 'total_without_top10' in p['layouts'] and abs(p['layouts']['total_without_top10']['RSR-W']['rread']['m'] - .7) < 1e-9, f'C4 top-10 share {t10["share_HX"]["m"]:.3f}, planted head first, ratio recomputed without them')
        for r in Fo['B']: os.remove(f'{td}/{r}.npz')
        check(SC.score(SC.load([f'{td}/{r}.npz' for r in Fo['A']]))['verdict'].startswith('NONE'), 'C4 one fold only: no verdict')


def plant(k, S, arms, ai):
    """tracked quantities for the scorer test: HX 1, RSR-W ai = (accumulated, independent) x HX, NaN elsewhere"""
    b = k.split('_')[0]
    if b not in ('acc', 'ind', 'rdec', 'que'): return S
    r = np.array([1.0 if a[0] == 'HX' else (ai[0] if b == 'acc' else ai[1]) if a[0] == 'RSR-W' else np.nan for a in arms]); return S if b == 'rdec' else S[:, :1] * r


def part_d():
    R = make_rec(20); B, _, _ = bases_of([R, make_rec(20, 'h1_R0', 1)], 6); sel = list(range(len(heads))); fs = R9.flip_sign
    R9.flip_sign = lambda h, seed=0: torch.ones(len(h), K); o, arms = R9.run_chunk(R, heads, cod, DEV, B, sel, (2.0, 32.0), track=('HX', 'RSR-W', 'FLIP')); R9.flip_sign = fs; ix = {a[:3]: n for n, a in enumerate(arms)}
    pr = [(n, ix[('RSR-W',) + a[1:]]) for a, n in ix.items() if a[0] == 'FLIP']; df = max(float(np.abs(o[k][:, i] - o[k][:, j]).max()) for i, j in pr for k in R9.STATS + R9.TSTATS); check(df == 0 and len(pr) == 4, f'D1 FLIP with D = I == RSR-W in every statistic ({len(pr)} arm pairs, largest difference {df})')
    o, arms = R9.run_chunk(R, heads, cod, DEV, B, sel, (8.0,)); i, j = ([a[0] for a in arms].index(x) for x in ('FLIP', 'RSR-W')); check(float(np.abs(o['rread'][:, i] / o['rread'][:, j] - 1).min()) > 1e-3 and not any(a[0] == 'RAND' for a in arms) and len(arms) == 10, f'D1 with the real D the arms differ in every head: mean read error FLIP / RSR-W {float((o["rread"][:, i] / o["rread"][:, j]).mean()):.2f}; RAND is off by default')
    arms, U, sw = R9.build_arms(B, sel, heads, (8.0,)); G = [torch.einsum('nkr,nlr->nkl', x, x) for x in ((U[:, a[3]] * sw[:, a[3], None]).double() for a in arms if a[0] in ('RSR-W', 'FLIP') and a[1] == 'A')]; dg = lambda M_: M_.diagonal(dim1=1, dim2=2); D = R9.flip_sign(heads).double()
    ev = [torch.linalg.eigvalsh(x)[:, -8:] for x in G]; check(float((dg(G[0]) - dg(G[1])).abs().max()) < 1e-12 and float((ev[0] - ev[1]).abs().max()) < 1e-6 and float((D[:, :, None] * G[0] * D[:, None] - G[1]).abs().max()) < 1e-12 and float((G[0] - G[1]).abs().max()) > 1e-3 and bool((D.abs() == 1).all()), f'D2 D W D: same diagonal (max diff {float((dg(G[0]) - dg(G[1])).abs().max()):.0e}) and eigenvalues ({float((ev[0] - ev[1]).abs().max()):.0e}); share of rows with sign -1 {float((D < 0).double().mean()):.2f}')
    check(torch.equal(R9.flip_sign(heads), R9.flip_sign(heads[::-1]).flip(0)), 'D2 D depends on (layer, head) only')
    X = {k_: v_.double().cpu() for k_, v_ in RP.prep(R['inputs'], heads, Hk, H, DEV, True).items()}; I = torch.eye(K, dtype=torch.float64)
    for nm, dt, tol in (('fp32', torch.float32, 1e-3), ('fp64', torch.float64, 1e-9)):
        db = {}; o, arms = R9.run_chunk(R, heads, cod, DEV, B, sel, (8.0,), dt, dbg=db); ta = [n for n, a in enumerate(arms) if a[0] in R9.TRACK]; E = torch.stack(db['E']).view(20, len(heads), len(ta), K, V); bad = dict(acc=0., ind=0., late=0.)
        for h in range(len(heads)) if dt == torch.float64 else ():
            for t_ in range(len(ta)):
                S = dict(acc=0., ind=0., acc_late=0., ind_late=0.)
                for s in range(20):
                    g, tot, one = X['q'][s, h], torch.zeros(V, dtype=torch.float64), 0.          # g = A_(w+1) .. A_s q_s, going back over the writes w < s
                    for w in range(s - 1, -1, -1):
                        A = X['a'][w + 1, h] * (I - X['b'][w + 1, h] * torch.outer(X['k'][w + 1, h], X['k'][w + 1, h])); g = A @ g; r = g @ E[w, h, t_]; tot = tot + r; one += float(r @ r)
                    for k_, v_ in (('acc', float(tot @ tot)), ('ind', one)): S[k_] += v_; S[k_ + '_late'] += v_ if s >= 16 else 0.
                for k_, v_ in S.items(): z_ = 'late' if 'late' in k_ else k_; bad[z_] = max(bad[z_], abs(o[k_][h, ta[t_]] / v_ - 1))
        if dt == torch.float64: check(max(bad.values()) < 1e-6, f'D3 C and M recursions == brute-force sums over single-write errors carried to each read, all heads and tracked arms: largest relative difference {bad}'); ai = o['acc'][:, ta] / o['ind'][:, ta]; print(f'   accumulated / independent on this synthetic record: {ai.min():.2f} to {ai.max():.2f}')
        rel = np.abs(o['rdec'][:, ta] / o['rread'][:, ta] - 1); check(rel.max() < tol, f'D4 {nm}: ||(matrix part + queue part)^T q||^2 == rread, largest relative difference {rel.max():.1e} (limit {tol:g}); queue alone / rread up to {(o["que"][:, ta] / o["rread"][:, ta]).max():.2f}')


for n, f in (('a', part_a), ('b', part_b), ('c', part_c), ('d', part_d)):
    if part in (n, 'all'): f()
print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'); sys.exit(1 if fails else 0)
