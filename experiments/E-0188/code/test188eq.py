"""E-0188 v2 speed-fix equivalence (CPU, synthetic replay; CUDA hidden; PYTHONPATH = code + code/v1, E188_EXACT=0 = the GPU path:
batched subspace iteration). The v1 hook (code/v1/hook188_v1.py + lib188_v1.py, byte copies of the prereg-frozen code apart from the
lib188 import name) and the v2 hook run the SAME multi-layer, multi-step forced-window replay (shared synthetic history records, codec
residuals, states, queries, constants): every arm's read corrections (o), D-channel states, sidecar states, per-arm statistics (removed
energy, e2, read errors rE / rdE / rRem -> true read-error reduction, shared targets, shortfall) and CAL accumulators (s_V and gamma
inputs) must agree to rel 1e-4 (pass), and are reported as max relative differences.
E1 stage-1 job: one history, all 31 arms.  E2 CAL job: 4 histories, CAL rows.  E3 (why fp64 stays): the same top-8 subspace iteration in
fp32 on a realistic past-query covariance (64 fp16 queries, rank <= 64) vs fp64: Cholesky-QR breakdown / subspace error."""
import os, sys, torch
os.environ['E188_EXACT'] = '0'
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, 'v1')]
torch.set_num_threads(8)
import hook188 as N, hook188_v1 as O, lib188 as L8
NL, H, Hk, K = 3, 32, 16, 128; t0 = 1024; dev = 'cpu'
ok = []


def check(name, cond, info=''):
    ok.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


g = torch.Generator().manual_seed(0)
def rec(n0=900, T=480):
    return dict(n0=n0, q=torch.randn(T, NL, Hk, K, generator=g).half(), k=torch.nn.functional.normalize(torch.randn(T, NL, Hk, K, generator=g), dim=-1).half(),
                a=torch.rand(T, NL, H, generator=g) * 0.3 + 0.7, b=torch.rand(T, NL, H, generator=g))
G0 = torch.randn(NL, H, K, 32, generator=g)
C = dict(Opool=(G0 @ G0.transpose(-1, -2)).float(), nnls=torch.rand(NL, H, 3, generator=g), Lc=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0],
         Lw=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0], s_V=0.6, gamma=torch.randn(NL, H, generator=g) * 0.1, gamma_pool=0.05)
LOR = torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0]
KINDS = ['F', 'Xn', 'Rn', 'Vn', 'Vs', 'OBn', 'CpQ', 'ObQ', 'ES', 'XQ', 'CR', 'mX', 'mR', 'mV', 'mOB', 'mES', 'mObQ', 'Lor', 'Lc', 'Lw', 'Lrand',
         'SCor', 'SCc', 'SCw', 'SC8or', 'SC8c', 'SC8w', 'H3g', 'H3par', 'H3perp', 'H3pool']


def build(mod, mode, recs, seed=188):
    hk = mod.Hook(NL, H, Hk, dev, seed=seed)
    if mode == 'stage1':
        hk.C = C; hk.fut['f'] = recs[0]; hk.lor['lp'] = LOR
        rows = [(2 + i, dict(kind=kd, layers=list(range(NL)), t0=t0, nw=256, fut='f', **({'lor': 'lp'} if kd in ('Lor', 'SCor', 'SC8or', 'Lc', 'Lw', 'Lrand') else {})))
                for i, kd in enumerate(KINDS)]
    else:
        rows = [(r, dict(kind='CAL', layers=list(range(NL)), t0=t0, nw=256, fut=f'f{r}')) for r in range(len(recs))]
        for r in range(len(recs)): hk.fut[f'f{r}'] = recs[r]
    for r, c in rows: hk.add_arm(r, c)
    hk.finalize()
    m = max(r for r, _ in rows) + 1
    for Lj in hk.Lj.values():          # sidecars initialised (eff_state needs the engine): same M0 in both hooks
        Lj['Mon'][:] = True; Lj['M'].copy_(torch.randn(Lj['M'].shape, generator=torch.Generator().manual_seed(5), dtype=torch.float64))
        hk._L = {j: None for j in range(NL)}
    return hk, m


def replay(mod, mode, recs, steps, seed=188):
    hk, m = build(mod, mode, recs, seed); outs = []
    for st, n in enumerate(range(t0 - 1, t0 - 1 + steps)):
        hk.live = set(range(m)); hk.n = {r: n for r in range(m)}; hk.step_no = 1000 + st
        for j in range(NL):
            gs = torch.Generator().manual_seed(10_000 * st + j)
            mod.dec_O = (lambda gg: (lambda L, d, ni, te, jj: torch.randn(ni.numel(), H, K, K, generator=gg) * 0.05 + SS[ni]))(torch.Generator().manual_seed(77 + 10_000 * st + j))
            qc = torch.randn(m * Hk * K, generator=gs); kc = torch.randn(m * Hk * K, generator=gs); vc = torch.randn(m * H * K, generator=gs)
            gc = -torch.rand(m * H, generator=gs) * 0.1; bc = torch.rand(m * H, generator=gs)
            o = torch.randn(m * H * K, generator=gs); SS = torch.randn(m, H, K, K, generator=gs)
            hk.layer(j, qc, kc, vc, gc, bc, o, dict(mode=torch.ones(m, dtype=torch.long)), SS, True, m, lambda: None, torch.zeros(m, dtype=torch.int32))
            outs.append(o.clone())
    return hk, outs


def rel(a, b):
    a = torch.as_tensor(a, dtype=torch.float64); b = torch.as_tensor(b, dtype=torch.float64)
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def compare(tag, mode, recs, steps):
    h1, o1 = replay(O, mode, recs, steps); h2, o2 = replay(N, mode, recs, steps)
    r1, r2 = h1.results(), h2.results()
    ro = max(rel(x, y) for x, y in zip(o2, o1))
    rD = max(rel(h2.Lj[j][kk], h1.Lj[j][kk]) for j in range(NL) for kk in ('D', 'DF', 'M') if h1.Lj[j][kk].numel())
    rs = {}; red = {}
    for r, St in r1['arms'].items():
        S2 = r2['arms'][r]
        for kk, v in St.items():
            if kk == 'kind': continue
            rs[(St['kind'], kk)] = rel(S2[kk], v) if (torch.as_tensor(v).abs().max() > 0) else rel(torch.as_tensor(S2[kk]) + 1, torch.as_tensor(v) + 1)
        if St.get('rE'): red[St['kind']] = (1 - St['rRem'] / St['rE'], 1 - S2['rRem'] / S2['rE'], St['rem'] / max(St['e2'], 1e-300), S2['rem'] / max(S2['e2'], 1e-300))
    rc = max([rel(r2['cal'][r][kk], v) for r, d in r1.get('cal', {}).items() for kk, v in d.items()] or [0.0])
    worst = max(rs.items(), key=lambda z: z[1]) if rs else (None, 0.0)
    dred = max([abs(a - b) for a, b, _, _ in red.values()] or [0.0]); drem = max([abs(c - d) / max(abs(c), 1e-300) for _, _, c, d in red.values()] or [0.0])
    check(f'{tag} read outputs o (all rows, {steps} steps x {NL} layers)', ro < 1e-4, f'max rel {ro:.2e}')
    check(f'{tag} D / D^F / sidecar M states', rD < 1e-4, f'max rel {rD:.2e}')
    check(f'{tag} per-arm statistics', worst[1] < 1e-4, f'max rel {worst[1]:.2e} at {worst[0]}')
    if red: check(f'{tag} true read-error reduction / removed share per arm', dred < 1e-4 and drem < 1e-4, f'max abs diff reduction {dred:.2e}, removed share rel {drem:.2e}; v2 values: ' +
                  ', '.join(f'{k} {v[1]:.3f}/{v[3]:.3f}' for k, v in list(red.items())[:6]))
    if mode == 'cal': check(f'{tag} CAL accumulators (s_V, gamma inputs)', rc < 1e-4, f'max rel {rc:.2e}')
    return ro, rD, worst[1], rc


R1 = [rec()]
compare('E1 stage-1 (31 arms)', 'stage1', R1, 6)
ha, oa = replay(O, 'stage1', R1, 4); hb, ob = replay(N, 'stage1', R1, 4, seed=189)
dctl = min(max(rel(x, y) for x, y in zip(ob, oa)), max(rel(hb.Lj[j]['D'], ha.Lj[j]['D']) for j in range(NL)))
check('E0 control: the harness sees a change (v2 with another generator seed differs from v1)', dctl > 1e-4, f'max rel {dctl:.2e}')
compare('E2 CAL (4 histories)', 'cal', [rec() for _ in range(4)], 5)

# E3: fp32 subspace iteration on a realistic Cp
Qp = torch.randn(H, 64, K, generator=g).half().double(); Cp = Qp.transpose(-1, -2) @ Qp
U64 = L8.topk_eig(Cp, 8, gen=torch.Generator().manual_seed(1))
lam, W = torch.linalg.eigh(Cp); Uex = W.flip(-1)[..., :8]
err = lambda U: float((U @ U.transpose(-1, -2) - Uex @ Uex.transpose(-1, -2)).norm(dim=(-2, -1)).max())
M = Cp.float(); mu = 1e-6 * M.diagonal(dim1=-2, dim2=-1).sum(-1) / K; M = M + mu[:, None, None] * torch.eye(K)
Y = torch.randn(H, K, 16, generator=torch.Generator().manual_seed(1)); fails = 0
for _ in range(20):
    Y = M @ Y
    for p_ in range(2):
        G = Y.transpose(-1, -2) @ Y; Lf, info = torch.linalg.cholesky_ex(G); fails += int((info != 0).sum())
        Y = torch.linalg.solve_triangular(Lf, Y.transpose(-1, -2), upper=False).transpose(-1, -2)
T = Y.transpose(-1, -2) @ M @ Y; ev, Wt = torch.linalg.eigh((T + T.transpose(-1, -2)) / 2); U32 = (Y @ Wt.flip(-1))[..., :8].double()
e32 = err(U32) if torch.isfinite(U32).all() else float('inf')
d3 = float((U32 @ U32.transpose(-1, -2) - U64 @ U64.transpose(-1, -2)).norm(dim=(-2, -1)).max())
print(f'INFO E3 top-8 projector error vs exact eigh: fp64 subspace {err(U64):.2e}, fp32 subspace {e32:.2e} (fp32 Cholesky failures {fails} of {20 * 2 * H})', flush=True)
check('E3 fp32 subspace iteration would NOT reproduce the frozen fp64 bases within 1e-4 (so the per-write linear algebra stays fp64)', d3 > 1e-4, f'||P32 - P64||_F max over heads {d3:.2e}')
print(f'{sum(x for _, x in ok)}/{len(ok)} passed')
sys.exit(0 if all(x for _, x in ok) else 1)
