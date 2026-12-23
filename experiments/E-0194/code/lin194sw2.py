"""lin191.py: step 11. The LINEAR LAW of one write put into exact (mode 0) rows. The state is matrix M + queue of the last 8 writes, both exact FP32; after every token
  M' = T + a M0 + b (A - M0) + c E,  T = A + E,  A = g (M0 - B k k'M0),  E = the write leaving the queue, propagated;  the queue itself is not changed.
Only S = M + queue is stored (d['f32']); M0 = S_before - P'V from an exact side queue. a, b, c per head from step 10b (out/coef/PLAN_lin.npz), measured on other prompts.
S' = S_kernel + s S_before + L R',  s = a - b + b g,  10 columns. Env E191_LIN=PLAN. Run as a script = br190.py with this patch. "test" = CPU check against an explicit M"""
import os, sys, torch, numpy as np
SW = os.environ["E194_SW"]; assert SW in ("pre", "post"); MK = {}   # one tensor written in place: the CUDA graph replays the address it saw first (partner p6); acc counts, inside the graph, the writes that really got the law
# step 13b (E-0194): the law acts only on writes up to the cut t_b (pre) or only after it (post); the side queue runs all the time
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
    print('[lin191] test: max relative difference to the explicit matrix + queue', mx); assert mx < 1e-9
if len(sys.argv) > 1 and sys.argv[1] == 'test': test(); sys.exit()
import br190 as BN
PLAN = os.environ['E191_LIN']; z = np.load(f'/SSD/actquant_rloop/E-0191/out/coef/{PLAN}_lin.npz'); CO = {n: z[n].astype(np.float32) for n in 'abc'}; ST = {}; b0 = BN.EI.build; assert all(np.isfinite(x).all() and x.shape == (24, 32) for x in CO.values())
s0 = BN.ls126.step_ls; ORD = {}; W = {}
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m; dev = f.device
    if j not in ST: z_ = len(ST); ST[j] = dict(P=torch.zeros(n * H, M_, 128, device=dev), V=torch.zeros(n * H, M_, 128, device=dev), **{x: torch.tensor(CO[x][ORD[j]], device=dev).repeat(n) for x in 'abc'})
    MK['acc'][ORD[j]].add_(MK['m']); q = ST[j]; Sb = f.reshape(n * H, 128, 128).clone(); r = s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; k = k.repeat_interleave(H // k.shape[1], 1).reshape(n * H, 128)
    law(Sb, f.view(n * H, 128, 128), q['P'], q['V'], k, gc.reshape(-1).float().exp(), bc.reshape(-1).float(), vc.reshape(n * H, 128).float(), *(q[x] * MK['m'].repeat_interleave(H) for x in 'abc'), (d['mode'] == 0).float().repeat_interleave(H)); return r
def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step; C = dict(n=0)
    def step(sl, toks, m=None):
        A = sl.state['S']
        if not ORD: ORD.update({j: i for i, j in enumerate(A)}); assert len(ORD) == 24
        p = [it is not None and len(it['_gen']) <= it['x']['t_b'] for it in (sl.items[r] for r in range(m))]; v_ = torch.tensor([float(z == (SW == 'pre')) for z in p]); dv = next(iter(A.values()))['f32'].device
        if 'm' not in MK: MK['m'] = torch.zeros(m, device=dv); MK['acc'] = torch.zeros(24, m, device=dv); MK['want'] = torch.zeros(m); MK['live'] = torch.zeros(m)
        lv = torch.tensor([float(sl.items[r] is not None) for r in range(m)]); MK['m'].copy_((v_ * lv).to(dv)); MK['want'] += v_ * lv; MK['live'] += lv
        lg = st0(sl, toks, m); C['n'] += 1
        if C['n'] in (200, 1000, 2000, 4000, 8000, 16000): nm = torch.stack([d['f32'].flatten(2).norm(dim=2).median(0).values for d in A.values()]); print(f"[lin191] step {C['n']}: median head norm {float(nm.median()):.3g}, largest {float(nm.max()):.3g}, law on in {int(MK['m'].sum())} of {m} rows", flush=True)
        return lg
    eng.step = step; return eng, ctx
if __name__ == '__main__':
    inst = BN.install
    if os.environ.get('E191_RSR') == '1':
        def install(): global s0; inst(); s0 = BN.ls126.step_ls; BN.ls126.step_ls = step_lin
        BN.install = install
    else: BN.ls126.step_ls = step_lin
    BN.EI.build = build; BN.main(); w = MK['want']; d_ = (MK['acc'].cpu() - w).abs().max(0).values; print(f"[lin194sw] {PLAN} {SW} layers {len(ST)}; writes under the law per row, wanted: min {int(w.min())} max {int(w.max())}, of live steps {int(MK['live'].min())} to {int(MK['live'].max())}; largest difference to what the graph applied: {float(d_.max()):.0f}", flush=True); assert float(d_.max()) <= 4
