"""brrs191.py: step 4c = brt191.py (recorder) + the REST of the plan's write error, in the exact state. Rows per text, in this order: P (plan + RSR), T (twin: at EVERY step the exact update U of P's stored state with P's own layer inputs, so e = stored after - U), then exact rows: EX nothing; F the whole e; R e minus its systematic part gamma U + beta (O - U)_perp + mean (coefficients out/coef/PLAN.npz from OTHER texts); X as R, but the rest comes from the NEXT text's P row, rescaled per head to this row's |U| (same kind of noise, not tied to the content). Added after every write. env as br190.py; E191_BAD = 'layer.head,..' heads whose coefficients are set to 0"""
import sys, json, os
import br190 as BN, torch, numpy as np
B_ = BN.BR.B; arg = lambda n: sys.argv[sys.argv.index(n) + 1]; spec = json.load(open(arg('--spec'))); rows = spec['rows']; Z = np.load(f"/SSD/actquant_rloop/E-0191/out/coef/{spec['plan']}.npz"); inst = BN.install; AR = ['P', 'T', 'EX', 'F', 'R', 'X']; N, K = len(rows), len(rows) // 6
assert N == 6 * K and all(rows[i]['meta']['arm'] == AR[i % 6] and rows[i]['meta']['text'] == rows[i - i % 6]['meta']['text'] for i in range(N)) and (spec.get('smoke') or not set(Z['texts'].tolist()) & {x['meta']['text'] for x in rows})
g, b, m = (np.nan_to_num(Z[q].astype(np.float32), posinf=0, neginf=0) for q in ('gamma', 'beta', 'mean'))
for q in filter(None, os.environ.get('E191_BAD', '').split(',')): l, h = map(int, q.split('.')); g[l, h] = b[l, h] = 0; m[l, h] = 0; print('[brrs191] coefficients off', l, h, flush=True)
ST = dict(n=0, e=0., r=0., u=0., chk=0.)
def install():
    inst(); b0 = BN.EI.build; s0 = BN.ls126.step_ls
    def step_local(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, mm, *a):
        assert mm == N
        for x in (qc, kc, vc, gc, bc): assert x.is_contiguous(); y = x.view(N, -1); y[1::6].copy_(y[0::6])
        return s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, mm, *a)
    BN.ls126.step_ls = step_local
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step; dev = eng.dev; G, B, M = (torch.tensor(q, device=dev) for q in (g, b, m)); PR = list(range(0, N, 6)); C = {}; s = lambda x, y: (x * y).sum((-1, -2), keepdim=True)
        def step(sl, toks, mm=None):
            A = sl.state['S']; ss = eng.state_store
            for j, d in A.items():
                if j not in C: C[j] = B_.eff_state(ss, d, j, PR).clone()
                elif ST['n'] in (3, 50): ST['chk'] = max(ST['chk'], float((C[j] - B_.eff_state(ss, d, j, PR)).abs().max()))
                assert ST['n'] or [int(d['mode'][i]) for i in range(6)] == [2, 0, 0, 0, 0, 0]; d['f32'][1::6] = C[j]
            lg = st0(sl, toks, mm)
            for z, (j, d) in enumerate(A.items()):
                F = d['f32']; U = F[1::6].clone(); S = B_.eff_state(ss, d, j, PR).clone(); e = S - U; D = C[j] - U; Dp = D - s(D, U) / s(U, U).clamp_min(1e-20) * U; r = e - G[z][None, :, None, None] * U - B[z][None, :, None, None] * Dp - M[z][None]
                F[3::6] += e; F[4::6] += r; Ux = F[5::6]; rx = r.roll(-1, 0); F[5::6] += rx * (s(Ux, Ux) / s(U, U).roll(-1, 0).clamp_min(1e-20)).sqrt(); C[j] = S
                if ST['n'] % 256 == 0: ST['e'] += float(s(e, e).sum()); ST['r'] += float(s(r, r).sum()); ST['u'] += float(s(U, U).sum())
            ST['n'] += 1; return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install
import brt191   # recorder wraps outside and runs main
print(f"[brrs191] steps {ST['n']}, |e|^2/|U|^2 {ST['e'] / ST['u']:.3g}, |rest|^2/|e|^2 {ST['r'] / ST['e']:.4f}, stored state reread max diff {ST['chk']}", flush=True)
