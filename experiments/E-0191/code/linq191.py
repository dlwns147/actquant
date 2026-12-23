"""linq191.py = lin191.py with the law inside the exact-state kernel (gdnlin.py, one pass). "gtest" = GPU check of that kernel against lin191.law and the deployed exact kernel, 40 steps, 64 rows, and its time.
lin191.py: step 11. The LINEAR LAW of one write put into exact (mode 0) rows. The state is matrix M + queue of the last 8 writes, both exact FP32; after every token
  M' = T + a M0 + b (A - M0) + c E,  T = A + E,  A = g (M0 - B k k'M0),  E = the write leaving the queue, propagated;  the queue itself is not changed.
Only S = M + queue is stored (d['f32']); M0 = S_before - P'V from an exact side queue. a, b, c per head from step 10b (out/coef/PLAN_lin.npz), measured on other prompts.
S' = S_kernel + s S_before + L R',  s = a - b + b g,  10 columns. Env E191_LIN=PLAN. Run as a script = br190.py with this patch. "test" = CPU check against an explicit M"""
import os, sys, torch, numpy as np
M_ = 8
def law(Sb, Sn, P, V, k, g, be, v, a, b, c, on):
    """in place on Sn [n,K,V] (state after the kernel), P [n,8,K], V [n,8,V]; Sb state before (destroyed); k [n,K] unit, v [n,V]; g, be, a, b, c [n]; on [n] 0 / 1"""
    x = lambda z: z[:, None]; kP = (P @ k[..., None])[..., 0]; t = (k[:, None] @ Sb)[:, 0] - (kP[:, None] @ V)[:, 0]; s = (a - b + b * g) * on
    Ph = g[:, None, None] * (P - be[:, None, None] * kP[..., None] * k[:, None]); L = torch.cat([-s[:, None, None] * P, (-b * g * be * on)[:, None, None] * k[:, None], (c * on)[:, None, None] * Ph[:, :1]], 1); R = torch.cat([V, t[:, None], V[:, :1]], 1)
    Sn.add_(Sb.mul_(s[:, None, None])); Sn.baddbmm_(L.transpose(1, 2), R)
    o = on[:, None, None]; P.copy_(torch.cat([Ph[:, 1:], (x(be) * k)[:, None]], 1) * o); V.copy_(torch.cat([V[:, 1:], v[:, None]], 1) * o)
def test():
    torch.manual_seed(0); torch.set_default_dtype(torch.float64); n, K = 6, 16; rn = torch.randn; M = rn(n, K, K); q = []; P = torch.zeros(n, M_, K); V = torch.zeros(n, M_, K); S = M.clone(); a = -.05 * torch.rand(n); b = -.5 * torch.rand(n); c = -.5 * torch.rand(n); on = torch.ones(n); on[-1] = 0; mx = 0
    for i in range(60):
        k = rn(n, K); k = k / k.norm(dim=1, keepdim=True); v = rn(n, K); g = .8 + .2 * torch.rand(n); be = torch.rand(n); H = lambda Y: g[:, None, None] * (Y - be[:, None, None] * k[..., None] * (k[:, None] @ Y))
        A = H(M); q = [H(z) for z in q]; E = q.pop(0) if len(q) == M_ else torch.zeros_like(M); o = on[:, None, None]; f = lambda z: (z * on)[:, None, None]
        M = A + E + f(a) * M + f(b) * (A - M) + f(c) * E; q.append(be[:, None, None] * k[..., None] * v[:, None])
        Sb = S.clone(); S = H(S) + q[-1]; law(Sb, S, P, V, k, g, be, v, a, b, c, on); mx = max(mx, float((S - M - sum(q)).abs().max() / S.abs().max()))
    print('[linq191] test: max relative difference to the explicit matrix + queue', mx); assert mx < 1e-9
if len(sys.argv) > 1 and sys.argv[1] == 'test': test(); sys.exit()
import gdnlin as GL
def gtest():
    import time, gdn126s as GS; D = 'cuda'; torch.manual_seed(0); n, H, HK = 64, 32, int(os.environ.get('HKT', 32)); rn = lambda *z: torch.randn(*z, device=D); F = rn(n, H, 128, 128) * .1; F2 = F.clone(); F3 = F.clone(); Z = lambda: torch.zeros(n * H, 8, 128, device=D); P, V, P2, V2 = Z(), Z(), Z(), Z(); a, b, c = [-x * torch.rand(H, device=D) for x in (.05, .5, .5)]; mode = torch.zeros(n, dtype=torch.int32, device=D); mode[-3] = 1; on = (mode == 0).float().repeat_interleave(H); bf = torch.bfloat16; mx = mo = 0; tm = 0; o = torch.zeros(n * H, 128, dtype=bf, device=D)
    for i in range(40):
        q, k, v = rn(n * HK, 128).to(bf), rn(n * HK, 128).to(bf), rn(n * H, 128).to(bf); g = (-.1 * torch.rand(n * H, device=D)).to(bf); be = torch.rand(n * H, device=D).to(bf); torch.cuda.synchronize(); t0 = time.time()
        GL.step(q, k, v, g, be, o, F, P, V, a, b, c, mode, 1, H, HK); torch.cuda.synchronize(); tm += (time.time() - t0) * (i > 4)
        kk = k.float().view(n, HK, 128); kk = kk / (kk.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt(); kk = kk.repeat_interleave(H // HK, 1).view(n * H, 128); qq = q.float().view(n, HK, 128); qq = qq / (qq.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() * 128 ** -.5; qq = qq.repeat_interleave(H // HK, 1).view(n * H, 128); S = F2.view(n * H, 128, 128); Sb = S.clone(); ga = g.float().exp()[:, None, None]; bb = be.float()[:, None]
        N = ga * S; N = N + (bb * kk)[..., None] * (v.float() - (kk[:, None] @ N)[:, 0])[:, None]; oo = (qq[:, None] @ N)[:, 0]; keep = (on > 0); S.copy_(torch.where(keep[:, None, None], N, S)); law(Sb, S, P2, V2, kk, g.float().exp(), be.float(), v.float(), a.repeat(n), b.repeat(n), c.repeat(n), on)
        mx = max(mx, float((F - F2).abs().max() / F2.abs().max())); mo = max(mo, float((o.float() - oo)[keep].abs().max() / oo.abs().max()))
    print(f'[linq191] gtest HK {HK}: state rel diff {mx:.2e}, output rel diff {mo:.2e} (bf16 rounding 4e-3), queue {float((P - P2).abs().max()):.1e} {float((V - V2).abs().max()):.1e}, off row unchanged {bool(torch.equal(F[-3], F3[-3]))}, {tm / 35 * 1e3:.2f} ms per layer-step of {n} rows', flush=True); assert mx < 1e-4 and mo < 1e-2 and torch.equal(F[-3], F3[-3])
if len(sys.argv) > 1 and sys.argv[1] == 'gtest': gtest(); sys.exit()
import br190 as BN, d170
PLAN = os.environ['E191_LIN']; z = np.load(f'/SSD/actquant_rloop/E-0191/out/coef/{PLAN}_lin.npz'); CO = {n: z[n].astype(np.float32) for n in 'abc'}; ST = {}; b0 = BN.EI.build; assert all(np.isfinite(x).all() and x.shape == (24, 32) for x in CO.values())
s0 = BN.ls126.step_ls; ORD = {}; W = {}
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m; dev = f.device
    if j not in ST: z_ = len(ST); ST[j] = dict(P=torch.zeros(n * H, M_, 128, device=dev), V=torch.zeros(n * H, M_, 128, device=dev), **{x: torch.tensor(CO[x][ORD[j]], device=dev).repeat(n) for x in 'abc'})
    q = ST[j]; mode = d['mode']; Hh, Hk, DK, DV, MM, NW, NWC, PER = a; assert Hh == H
    if 'ah' not in q: q.update({x + 'h': q[x][:H].contiguous() for x in 'abc'})
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, *a[:5], NW=NW, nw=NWC, per=PER, mode=mode, msel=1, **d170.kw(j, d))
    GL.step(qc, kc, vc, gc, bc, o, f, q['P'], q['V'], q['ah'], q['bh'], q['ch'], mode, l2, Hh, Hk, DK, DV); d170.after(j); return None
def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step; C = dict(n=0)
    def step(sl, toks, m=None):
        A = sl.state['S']
        if not ORD: ORD.update({j: i for i, j in enumerate(A)}); assert len(ORD) == 24
        lg = st0(sl, toks, m); C['n'] += 1
        if C['n'] in (200, 1000, 2000, 4000, 8000, 16000): nm = torch.stack([d['f32'].flatten(2).norm(dim=2).median(0).values for d in A.values()]); print(f"[linq191] step {C['n']}: median head norm {float(nm.median()):.3g}, largest {float(nm.max()):.3g}", flush=True)
        return lg
    eng.step = step; return eng, ctx
if __name__ == '__main__':
    inst = BN.install
    if os.environ.get('E191_RSR') == '1':
        def install(): global s0; inst(); s0 = BN.ls126.step_ls; BN.ls126.step_ls = step_lin
        BN.install = install
    else: BN.ls126.step_ls = step_lin
    BN.EI.build = build; BN.main(); print(f'[linq191] {PLAN} layers {len(ST)}', flush=True)
