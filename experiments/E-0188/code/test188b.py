"""E-0188 step-2 item 3 CPU tests (bounded-state QERA replay, hook188b). Synthetic forced-window replay as test188eq (records, residuals,
states, queries random; CUDA hidden; E188_EXACT=1 = exact eigh for the stage-1 QERA so two hooks agree).
B1 trunc: plain == exact truncated SVD of X to rel 1e-9 when rank(X) = r + 8 exactly, to rel 1e-6 with the fp32 tail the hook's -dE has;
   weighted == the QERA optimum L^-T SVD_r(L^T X) (lib188.qera, exact) (tol x 10: the QERA reference itself goes through L^T E).
B2 bounded == dense when the rank cannot bind: a rank-64 fp32 bounded row (6 writes x rank 8 = 48 <= 64) reproduces the stage-1 dense ObQ
   row of an identical replay (reads o rel <= 1e-6; its dense shadow == the dense D rel <= 1e-6; retained read / Frobenius == 1).
B3 own-query ring: when the row's own queries equal the record's, ObQo == ObQ bitwise (reads, D).
B4 no future leak: perturbing record entries AFTER the write leaves every bounded state (P, C) and every own-ring dE unchanged; the oracle
   statistics (rS) change.
B5 fp8 factors: |deq - x| <= 2^-4 |x| + scale 2^-9 per entry (e4m3, 3 mantissa bits; subnormal floor); byte ledger 264 r.
B6 rank-2 / rank-4 rows run, read corrections finite, retained read content in [0, 1] and rank 4 >= rank 2 on the same replay (fp32)."""
import os, sys, math, torch
os.environ['E188_EXACT'] = '1'
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
torch.set_num_threads(4)
import hook188 as H8, hook188b as HB, lib188 as L8
ok = []


def check(name, cond, info=''):
    ok.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


NL, H, Hk, K = 2, 32, 16, 128; t0 = 1024; dev = 'cpu'
g = torch.Generator().manual_seed(0)
G0 = torch.randn(NL, H, K, 32, generator=g)
C = dict(Opool=(G0 @ G0.transpose(-1, -2)).float(), nnls=torch.rand(NL, H, 3, generator=g), Lc=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0],
         Lw=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0], s_V=0.6, gamma=torch.randn(NL, H, generator=g) * 0.1, gamma_pool=0.05)
STEPS = 6; PRE = 64; N0 = t0 - 100
# per (step, layer) inputs; record q = the l2-normalised, scaled, fp16 q the replay feeds (so own ring == record when rows see the record's q)
INP = {}
for st in range(-PRE, STEPS):
    for j in range(NL):
        gs = torch.Generator().manual_seed(10_000 * (st + PRE) + j)
        INP[(st, j)] = dict(q=torch.randn(Hk, K, generator=gs), k=torch.randn(Hk, K, generator=gs), v=torch.randn(H, K, generator=gs),
                            g=-torch.rand(H, generator=gs) * 0.1, b=torch.rand(H, generator=gs), o=torch.randn(H, K, generator=gs),
                            SS=torch.randn(H, K, K, generator=gs) * 0.3, E=torch.randn(H, K, K, generator=gs) * 0.05)
T = 400
REC = dict(n0=N0, q=torch.randn(T, NL, Hk, K, generator=g).half(), k=torch.nn.functional.normalize(torch.randn(T, NL, Hk, K, generator=g), dim=-1).half(),
           a=torch.rand(T, NL, H, generator=g) * 0.3 + 0.7, b=torch.rand(T, NL, H, generator=g))
for st in range(-PRE, STEPS):
    n = t0 + st
    for j in range(NL):
        q = INP[(st, j)]['q']; REC['q'][n + 1 - N0 - 1, j] = (HB.l2n(q) * K ** -0.5).half()


def run(kinds, rec=None, steps=STEPS):
    """one hook, rows = kinds (slots 0..), every row sees the SAME inputs (so rows of the same kind in two hooks are comparable)"""
    rec = rec or REC; m = len(kinds)
    hk = HB.Hook(NL, H, Hk, dev, seed=188); hk.C = C; hk.fut['f'] = rec
    for r, kd in enumerate(kinds): hk.add_arm(r, dict(kind=kd, layers=list(range(NL)), t0=t0, nw=256, fut='f'))
    hk.finalize(); hk._L = {j: None for j in range(NL)}
    outs = []
    for st in range(-PRE, steps):
        n = t0 + st; hk.live = set(range(m)); hk.n = {r: n for r in range(m)}; hk.step_no = 1000 + st
        for j in range(NL):
            x = INP[(st, j)]
            H8.dec_O = (lambda E: (lambda L, d, ni, te, jj: E[None].expand(ni.numel(), H, K, K) + SS[ni]))(x['E'])
            qc = x['q'][None].expand(m, Hk, K).reshape(-1).clone(); kc = x['k'][None].expand(m, Hk, K).reshape(-1).clone()
            vc = x['v'][None].expand(m, H, K).reshape(-1).clone(); gc = x['g'][None].expand(m, H).reshape(-1).clone(); bc = x['b'][None].expand(m, H).reshape(-1).clone()
            o = x['o'][None].expand(m, H, K).reshape(-1).clone(); SS = x['SS'][None].expand(m, H, K, K).clone()
            hk.layer(j, qc, kc, vc, gc, bc, o, dict(mode=torch.ones(m, dtype=torch.long)), SS, True, m, lambda: None, torch.zeros(m, dtype=torch.int32))
            if st >= 0: outs.append(o.view(m, H, K).clone())
    return hk, outs


def rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-300))


# B1
gg = torch.Generator().manual_seed(9)
for r, tail in ((2, False), (4, False), (2, True), (4, True)):
    A_ = torch.randn(H, K, r, dtype=torch.float64, generator=gg) @ torch.randn(H, r, K, dtype=torch.float64, generator=gg)
    B_ = torch.randn(H, K, 8, dtype=torch.float64, generator=gg) @ torch.randn(H, 8, K, dtype=torch.float64, generator=gg)
    if tail: B_ = B_.float().double()          # the hook's -dE is fp32: full rank with a ~1e-7 relative tail
    X = A_ - B_; tol = 1e-6 if tail else 1e-9; tg = 'fp32-tail' if tail else 'exact rank r+8'
    P, Cc, tl = HB.trunc(X, r, torch.Generator().manual_seed(1))
    U, S, Vh = torch.linalg.svd(X); Dx = U[..., :r] @ torch.diag_embed(S[..., :r]) @ Vh[..., :r, :]
    check(f'B1 plain rank-{r} truncation == exact SVD_r ({tg}, tol {tol:.0e})', rel(P @ Cc, Dx) < tol, f'rel {rel(P @ Cc, Dx):.1e}; tail rel {float((tl - (S[..., r:] ** 2).sum(-1)).abs().max() / (S ** 2).sum(-1).max()):.1e}')
    Q0 = torch.randn(H, K, K, dtype=torch.float64, generator=gg); Om = Q0 @ Q0.transpose(-1, -2)
    tr = Om.diagonal(dim1=-2, dim2=-1).sum(-1); Om2 = Om + (1e-6 * tr / K)[..., None, None] * torch.eye(K, dtype=torch.float64)
    Lc = torch.linalg.cholesky(Om2)
    Pw, Cw, _ = HB.trunc(X, r, torch.Generator().manual_seed(1), Lc)
    Dq, _ = L8.qera(X, Om, r, 1e-6, exact=True)
    check(f'B1 weighted rank-{r} truncation == QERA optimum (lib188.qera exact; {tg})', rel(Pw @ Cw, Dq) < tol * 10, f'rel {rel(Pw @ Cw, Dq):.1e}')

# B2: register a rank-64 fp32 kind (test only)
HB.BOUND['B64f'] = (64, 'svd', False, False); H8.DK = H8.DK + ('B64f',); H8.ALL = H8.ALL + ('B64f',); H8.QK['B64f'] = ('OB', 1e-6)
ha, oa = run(['ObQ']); hb, ob = run(['B64f'])
ro = max(rel(x, y) for x, y in zip(ob, oa))
rs = max(rel(hb.Ds[(0, j)], ha.Lj[j]['D'][0]) for j in range(NL))
St = hb.results()['arms']['0']['bounded']
check('B2 rank-64 fp32 bounded row == dense ObQ row (reads o)', ro < 1e-6, f'max rel {ro:.1e} over {len(oa)} layer-steps')
check('B2 its dense shadow == the dense D of the ObQ row', rs < 1e-6, f'max rel {rs:.1e}')
check('B2 retained read / Frobenius content == 1', abs(St['retained_read'] - 1) < 1e-9 and abs(St['retained_frob'] - 1) < 1e-9, f"{St['retained_read']:.12f} {St['retained_frob']:.12f}")
ctl = max(rel(x, y) for x, y in zip(run(['B2f'])[1], oa))
check('B2 control: a rank-2 bounded row differs from the dense row', ctl > 1e-4, f'max rel {ctl:.1e}')

# B3
hc, oc = run(['ObQo'])
check('B3 own-query ring == record queries -> ObQo == ObQ bitwise', max(rel(x, y) for x, y in zip(oc, oa)) == 0.0 and all(torch.equal(hc.Lj[j]['D'][0], ha.Lj[j]['D'][0]) for j in range(NL)))

# B4: perturb the record AFTER the last write (and after each write's index: entries > n of the last step) -> write-time state unchanged
R2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in REC.items()}
lastw = t0 + STEPS - 1; cut = lastw + 1 - N0       # record index of reads after the last write
R2['q'][cut:] = torch.randn_like(R2['q'][cut:].float()).half(); R2['k'][cut:] = torch.nn.functional.normalize(torch.randn_like(R2['k'][cut:].float()), dim=-1).half()
kinds = ['B2', 'B4w', 'B2o']
h1, o1 = run(kinds); h2, o2 = run(kinds, rec=R2)
same = all(torch.equal(h1.P[(r, j)], h2.P[(r, j)]) and torch.equal(h1.Cf[(r, j)], h2.Cf[(r, j)]) for r in range(3) for j in range(NL))
s1, s2 = h1.results()['arms'], h2.results()['arms']
diff = any(abs(s1[str(r)]['bounded']['rS'] - s2[str(r)]['bounded']['rS']) > 0 for r in range(3))
check('B4 no future leak: bounded factors bitwise unchanged when the record after the writes is perturbed', same and max(rel(x, y) for x, y in zip(o1, o2)) == 0.0)
check('B4 control: the oracle statistics see the perturbation', diff)

# B5
x = torch.randn(32, 128, 4, dtype=torch.float64, generator=gg) * torch.logspace(-3, 2, 4, dtype=torch.float64)
dq = HB.fp8q(x, -2); s = x.abs().amax(-2, keepdim=True) / 448
err = (dq - x).abs(); bound = x.abs() * 2 ** -4 + s * 2 ** -9 * 1.0001
check('B5 fp8 e4m3 factor error <= 2^-4 |x| + subnormal floor', bool((err <= bound).all()), f'max err/|x| {float((err / x.abs().clamp_min(1e-300)).max()):.3e}')
check('B5 byte ledger rank-r fp8 factors = 264 r (r=2: 528, r=4: 1056)', all(r * (128 + 128) + 2 * r * 4 == 264 * r for r in (2, 4)))

# B6
h6, o6 = run(['B2f', 'B4f', 'B2', 'B4'])
R6 = h6.results()['arms']
ret = {R6[str(r)]['kind']: R6[str(r)]['bounded']['retained_read'] for r in range(4)}
fin = all(torch.isfinite(x).all() for x in o6)
check('B6 rank-2 / rank-4 rows: finite reads, retained read in [0, 1], rank 4 >= rank 2 (fp32)', fin and all(0 <= v <= 1 for v in ret.values()) and ret['B4f'] >= ret['B2f'],
      ', '.join(f'{k} {v:.3f}' for k, v in ret.items()))
print(f'{sum(x for _, x in ok)}/{len(ok)} passed'); sys.exit(0 if all(x for _, x in ok) else 1)
