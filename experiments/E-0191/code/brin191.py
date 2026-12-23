"""brin191.py: step 4b = brt191.py (per-token recorder) + error components added to EXACT rows (mode 0) after every write from token 1 on. Row arm: G gamma_h U; B beta_h (O - U)_perp; M the plan's mean error matrix; A all three (U = exact update just made, O = state before it, perp to U; coefficients out/coef/PLAN.npz, measured on OTHER texts). EX / P rows untouched. spec key coef = plan. env as br190.py"""
import sys, json
import br190 as BN, torch, numpy as np
arg = lambda n: sys.argv[sys.argv.index(n) + 1]; spec = json.load(open(arg('--spec'))); rows = spec['rows']; Z = np.load(f"/SSD/actquant_rloop/E-0191/out/coef/{spec['plan']}.npz"); inst = BN.install; I = [r for r, x in enumerate(rows) if x['meta']['arm'] in 'GBMA']; assert I and not set(Z['texts'].tolist()) & {x['meta']['text'] for x in rows} or spec.get('smoke')
ST = dict(n=0, d=0., u=0.)
def install():
    inst(); b0 = BN.EI.build
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step; dev = eng.dev; on = lambda c: torch.tensor([float(rows[r]['meta']['arm'] in c) for r in I], device=dev)[:, None, None, None]
        g, b, m = (torch.tensor(Z[q].astype(np.float32), device=dev) for q in ('gamma', 'beta', 'mean')); G, B, M = on('GA'), on('BA'), on('MA'); ix = torch.tensor(I, device=dev)
        def step(sl, toks, mm=None):
            A = sl.state['S']; O = {j: d['f32'][ix].clone() for j, d in A.items()}; lg = st0(sl, toks, mm)
            for z, (j, d) in enumerate(A.items()):
                assert ST['n'] or bool((d['mode'][ix] == 0).all()); U = d['f32'][ix]; D = O[j] - U; s = lambda x, y: (x * y).sum((-1, -2), keepdim=True); Dp = D - s(D, U) / s(U, U).clamp_min(1e-20) * U
                E = G * g[z][None, :, None, None] * U + B * b[z][None, :, None, None] * Dp + M * m[z][None]; d['f32'][ix] = U + E
                if ST['n'] % 256 == 0: ST['d'] += float((E * E).sum()); ST['u'] += float((U * U).sum())
            ST['n'] += 1; return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install
import brt191   # recorder wraps outside and runs main
print(f"[brin191] injected rows {len(I)}, steps {ST['n']}, |E|^2/|U|^2 {ST['d'] / max(ST['u'], 1e-30):.3g}", flush=True)
