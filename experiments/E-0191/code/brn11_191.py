"""brn11_191.py = brn9_191.py with the encoder's own target (step 10b): scratch X copied after every layer (captured op), k / gate / beta too. gram [pairs, layers, heads, 4, 4] of (M0, D, E, em); ct = <em,XT> <T,XT> <XT,XT> <em,T-XT> |T-XT|^2, XT = X - (U - T); qe = <eq,U> <e,U> <U,U> <eq,eq> <e,e> <em,T> <T,T>; rk = |E - r0 v0|^2 / |T|^2.
brn9_191.py = brg191c.py (step 9) with a third row X per text, exact since the start on P's layer inputs: XM = X - queue, saved con [pairs, layers, heads, 9] = <e,om> <om,om> <e,XM> <om,XM> <XM,XM> <e,e> <e,U-X> |U-X|^2 <e,XM of the next text>.
brg191c.py = brg191b.py + the gain of the MATRIX part alone: om = U - queue after the write (what the matrix re-encode was asked to store), saved mat [pairs, layers, heads, 3] = <e,om> <om,om> <om,U>.
brg191b.py = brg191.py + LOCAL reference (partner p5): in every layer the twin reads the q / k / v / decay / gate of its P row (copied before the state kernel, every step; a no-op where T == P), so e holds only this layer's own write error, not changes carried from earlier layers in the same token.
step 4a, error of ONE write of the deployed state (plan P + RSR, KV 3 bit), forced text. Row pairs (P, twin T): T is byte-equal to P except in the sampled steps, where before the step T holds P's stored state in FP32 (mode 0) and so makes the exact update U of it on the same token, KV and conv inputs; then e = stored state of P after the step - U. After the sample T is set back to P's bytes (state, conv, kv).
Per (pair, layer, head), summed over samples in 4 time blocks: <e,U> <U,U> <e,e> <e,O> <O,O> <U,O> <e,O-U> |O-U|^2 (O = stored state before). Mean error matrix from odd and even samples: |Ebar|^2 estimated by <Ebar_odd, Ebar_even>.
Checks: T == P in log-probs of every unsampled step (max |diff| reported, must be 0); the exact update is a real update (|U - O| > 0). env as br190.py; E191_EVERY (16), E191_FROM (64)"""
import os, sys, json
import br190 as BN, brr190 as BR_, torch, numpy as np
B = BN.BR.B; arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; EV, FR = int(os.environ.get('E191_EVERY', 16)), int(os.environ.get('E191_FROM', 64)); NT = rows[0]['n_end']; N = len(rows)
assert N % 3 == 0 and all(rows[i]['meta']['arm'] == ('P', 'T', 'X')[i % 3] and rows[i]['hist'] == rows[i - i % 3]['hist'] and rows[i]['n_end'] == NT for i in range(N)); PR, TR, XR = list(range(0, N, 3)), list(range(1, N, 3)), list(range(2, N, 3)); G = dict(acc=None, n=0, dmax=0., smax=0.); inst = BN.install; CAP = {}
def install():
    inst(); b0 = BN.EI.build; s0 = BN.ls126.step_ls
    def step_local(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
        assert m == N, (m, N)
        for x in (qc, kc, vc, gc, bc):
            assert x.is_contiguous(); y = x.view(N, -1); y[1::3].copy_(y[0::3]); y[2::3].copy_(y[0::3])
        rr = s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a); H = L.H
        if j not in CAP: assert a[0] == H and all(b < 16 for b, *_ in L.heads); CAP[j] = dict(T=torch.zeros(len(PR), H, 128, 128, device=SS.device), k=torch.zeros(len(PR), kc.numel() // N, device=SS.device), g=torch.zeros(len(PR), H, device=SS.device), b=torch.zeros(len(PR), H, device=SS.device), l2=bool(l2))
        c = CAP[j]; c['T'].copy_(SS.reshape(-1)[:N * H * 128 * 128].view(N, H, 128, 128)[0::3]); c['k'].copy_(kc.view(N, -1)[0::3]); c['g'].copy_(gc.view(N, -1)[0::3]); c['b'].copy_(bc.view(N, -1)[0::3]); return rr
    BN.ls126.step_ls = step_local
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step
        def step(sl, toks, m=None):
            n = len(sl.items[0]['_gen']) if sl.items[0] else -1; go = n >= FR and (n - FR) % EV == 0; ss = eng.state_store; A = sl.state['S']
            if go:
                O = {j: B.eff_state(ss, d, j, PR).clone() for j, d in A.items()}
                pt = torch.as_tensor(PR, device=eng.dev); it = lambda d, i: B.SF.fp8_vals(d['qp'][pt, i], d['qps'][pt, i])[..., :, None] * B.SF.fp8_vals(d['qv'][pt, i], d['qvs'][pt, i])[..., None, :]
                M0 = {j: O[j] - sum(it(d, i) for i in range(B.SF.M_PW)) for j, d in A.items()}; W0 = {j: it(d, 0) for j, d in A.items()}
                for j, d in A.items():
                    for i, t in enumerate(TR):
                        d['f32'][t].copy_(O[j][i]); [d[q][t].zero_() for q in BR_.QN]; d['mode'][t] = 0
            lg = st0(sl, toks, m); L = torch.log_softmax(lg.float().reshape(-1, lg.shape[-1])[:N], -1); df = float((L[PR] - L[TR]).abs().max())
            if not go: G['dmax'] = max(G['dmax'], df if n > 1 else 0.); return lg
            G['smax'] = max(G['smax'], df); nl = len(A); H = ss.lay[0].H
            if G['acc'] is None: nz = lambda *k: torch.zeros(len(PR), nl, H, *k, dtype=torch.float64, device=eng.dev); G['gram'], G['ct'], G['qe'], G['rk'] = nz(4, 4), nz(5), nz(7), nz(1); G['con'] = torch.zeros(len(PR), nl, H, 9, dtype=torch.float64, device=eng.dev); G['mat'] = torch.zeros(len(PR), nl, H, 3, dtype=torch.float64, device=eng.dev); G['acc'] = torch.zeros(len(PR), nl, H, 4, 8, dtype=torch.float64, device=eng.dev); G['sum'] = torch.zeros(2, len(PR), nl, H, *next(iter(O.values())).shape[-2:], device=eng.dev)
            b = min(3, 4 * n // NT)
            for z, (j, d) in enumerate(A.items()):
                U = torch.stack([d['f32'][t] for t in TR]).clone(); e = B.eff_state(ss, d, j, PR) - U; o = O[j]; q = lambda x, y: (x.double() * y.double()).sum((-1, -2)); D = o - U; ia = torch.as_tensor(PR, device=eng.dev); Q = sum(B.SF.fp8_vals(d['qp'][ia, i], d['qps'][ia, i])[..., :, None] * B.SF.fp8_vals(d['qv'][ia, i], d['qvs'][ia, i])[..., None, :] for i in range(B.SF.M_PW)); om = U - Q; G['mat'][:, z] += torch.stack([q(e, om), q(om, om), q(om, U)], -1); c = CAP[j]; kk = c['k'].view(len(PR), -1, 128); kk = kk / (kk.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if c['l2'] else kk; kk = kk.repeat_interleave(H // kk.shape[1], 1); ga, be = c['g'].exp()[..., None, None], c['b'][..., None, None]; hou = lambda Y: ga * (Y - be * kk[..., :, None] * (kk[..., None, :] @ Y)); T = c['T']; m0 = M0[j]; AA = hou(m0); Dd, E = AA - m0, T - AA; em = B.eff_state(ss, d, j, PR) - Q - T; eq = e - em; V4 = [m0, Dd, E, em]
                for x in range(4):
                    for y in range(4): G['gram'][:, z, :, x, y] += q(V4[x], V4[y])
                XT = d['f32'][torch.as_tensor(XR, device=eng.dev)] - (U - T); G['ct'][:, z] += torch.stack([q(em, XT), q(T, XT), q(XT, XT), q(em, T - XT), q(T - XT, T - XT)], -1); G['qe'][:, z] += torch.stack([q(eq, U), q(e, U), q(U, U), q(eq, eq), q(e, e), q(em, T), q(T, T)], -1); rs = E - hou(W0[j]); G['rk'][:, z, :, 0] = torch.maximum(G['rk'][:, z, :, 0], q(rs, rs) / q(T, T).clamp_min(1e-30)); assert all(int(d['mode'][t]) == 0 for t in XR); X = d['f32'][torch.as_tensor(XR, device=eng.dev)]; XM = X - Q; nn = U - X; G['con'][:, z] += torch.stack([q(e, om), q(om, om), q(e, XM), q(om, XM), q(XM, XM), q(e, e), q(e, nn), q(nn, nn), q(e, XM.roll(1, 0))], -1)
                G['acc'][:, z, :, b] += torch.stack([q(e, U), q(U, U), q(e, e), q(e, o), q(o, o), q(U, o), q(e, D), q(D, D)], -1); G['sum'][G['n'] % 2][:, z] += e
            for p, t in zip(PR, TR):
                BR_.copy_part(sl, t, p, ('state', 'conv', 'kv'))
                for d in A.values(): d['mode'][t] = d['mode'][p]
            G['n'] += 1; return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install; BN.main(); n = G['n']; s = G['sum']; eb = (s[0].double() * s[1].double()).sum((-1, -2)) / (n - n // 2) / (n // 2)
print(f"[brn11] samples {n}; twin max |log p diff| unsampled {G['dmax']}, in sampled steps {G['smax']:.3g}; min |O-U|^2/|O|^2 {float((G['acc'][..., 7].sum(-1) / G['acc'][..., 4].sum(-1).clamp_min(1e-30)).min()):.3g}", flush=True)
np.savez_compressed(arg('--out') + '.gain.npz', acc=G['acc'].cpu().numpy(), mat=G['mat'].cpu().numpy(), con=G['con'].cpu().numpy(), gram=G['gram'].cpu().numpy(), ct=G['ct'].cpu().numpy(), qe=G['qe'].cpu().numpy(), rk=G['rk'].cpu().numpy(), ebar2=eb.cpu().numpy(), n=n, plan=os.environ['E168_PLAN'], text=np.array([rows[p]['meta']['text'] for p in PR]), src=np.array([rows[p]['meta']['src'] for p in PR]), dmax=G['dmax'])
