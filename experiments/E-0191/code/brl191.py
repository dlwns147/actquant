"""brl191.py: step 7 (partner p7): how long does OLD content live in the deployed state, against the one-write shrink? Rows per text: P (plan + RSR), X1, X0 (exact arithmetic, P's own layer inputs at every step). At every reset t0 (every 512 tokens from 512) X1 <- P's stored state S0, X0 <- 0. Later X0 = exact content written after t0 (W), X1 - X0 = exact propagated old content (F = Phi S0). At lags 1..256: S_P ~ c_old F + c_new W per text, layer, head. Saves sums [reset, lag, text, layer, head, 6] = <P,F> <P,W> <F,F> <W,W> <F,W> <P,P>, and |S0|^2. OUT.life.npz. env as br190.py"""
import os, sys, json
import br190 as BN, torch, numpy as np
B = BN.BR.B; arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; N = len(rows); EV = int(os.environ.get('E191_RESET', 512)); LG = [1, 2, 4, 8, 16, 32, 64, 128, 256]; NT = rows[0]['n_end']; O = {}; S0 = {}; inst = BN.install; G = dict(t0=None)
assert N % 3 == 0 and all(rows[i]['meta']['arm'] == ('P', 'X1', 'X0')[i % 3] and rows[i]['hist'] == rows[i - i % 3]['hist'] and rows[i]['n_end'] == NT for i in range(N)); PR = list(range(0, N, 3))
def install():
    inst(); b0 = BN.EI.build; s0 = BN.ls126.step_ls
    def step_local(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
        assert m == N
        for x in (qc, kc, vc, gc, bc): assert x.is_contiguous(); y = x.view(N, -1); y[1::3].copy_(y[0::3]); y[2::3].copy_(y[0::3])
        return s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    BN.ls126.step_ls = step_local
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step
        def step(sl, toks, m=None):
            n = len(sl.items[0]['_gen']) if sl.items[0] else -1; A = sl.state['S']; ss = eng.state_store; q = lambda x, y: (x.double() * y.double()).sum((-1, -2)).float()
            if n >= EV and n % EV == 0 and n + 256 < NT:
                G['t0'] = n; z0 = []
                for j, d in A.items(): S = B.eff_state(ss, d, j, PR); d['f32'][1::3] = S; d['f32'][2::3] = 0; assert int(d['mode'][0]) == 2 and int(d['mode'][1]) == 0 and int(d['mode'][2]) == 0; z0.append(q(S, S))
                S0[n] = torch.stack(z0, 1).cpu().numpy()
            lg = st0(sl, toks, m)
            if G['t0'] is not None and n - G['t0'] + 1 in LG:
                r = []
                for j, d in A.items(): P = B.eff_state(ss, d, j, PR); W = d['f32'][2::3]; F = d['f32'][1::3] - W; r.append(torch.stack([q(P, F), q(P, W), q(F, F), q(W, W), q(F, W), q(P, P)], -1))
                O[G['t0'], n - G['t0'] + 1] = torch.stack(r, 1).cpu().numpy()
            return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install; BN.main(); T0 = sorted(S0)
np.savez_compressed(arg('--out') + '.life.npz', s=np.stack([np.stack([O[t, l] for l in LG]) for t in T0]), s0=np.stack([S0[t] for t in T0]), t0=np.array(T0), lag=np.array(LG), text=np.array([rows[i]['meta']['text'] for i in PR]))
print('[brl191] resets', T0, flush=True)
