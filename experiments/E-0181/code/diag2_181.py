"""E-0181: model of the t = sum_k(k*x) reduction tree vs the two builds (probe kernels): CHK 6 stores k*x, CHK 3 stores t. usage: diag2_181.py LAYER"""
import os, sys, json, torch, importlib.util
N = 32; os.environ['E93_MF'] = str(N)
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
A = load('gs_a', os.environ['EQ_OLD']); B = load('gs_b', os.environ['EQ_NEW'])
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PA = A.per_from(auto); PB = B.per_from(auto)
g = torch.Generator(device=dev).manual_seed(7); j = int(sys.argv[1])
bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
d0 = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
          qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
          qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
           gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev))
TT = torch.full((N,), 100, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
def run(mod, per, chk):
    d = {k: v.clone() for k, v in d0.items()}; X = torch.zeros(N, Hh, K, V, device=dev); o = inp['o'].clone()
    mod.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], o, L, d, X, [(c, hl) for c, hl in L.xcls if c == 2], 1, N, Hh, Hk, K, V, M, NW=4, per=per, chk=chk, dm=1, tt=TT.clone(), sb=SB, ly=j)
    return X
def tree(P, order):
    """P [..., 128 rows, V]: rows r*64 + w*32 + l. model: u = P[r=0] + P[r=1]; lane butterfly bits 16,8,4,2,1 (balanced tree); then warps w0 + w1."""
    Q = P.reshape(*P.shape[:-2], 2, 2, 32, P.shape[-1])      # r, w, l, col
    u = Q[..., 0, :, :, :] + Q[..., 1, :, :, :]                # [.., w, l, col]
    for b in order:
        idx = torch.arange(32, device=P.device) ^ b
        u = u + u[..., idx, :]
    return u[..., 0, 0, :] + u[..., 1, 0, :]
def f32(t): return t.to(torch.float32)
for nm, mod, per in (('A', A, PA), ('B', B, PB)):
    Xd = run(mod, per, 2); Kb = run(mod, per, 5)[:, :, :, 0]; T = run(mod, per, 3)[:, :, 0, :]
    nz = (Xd != 0).any(0).any(-1).any(-1); Xd = Xd[:, nz].double(); Kb = Kb[:, nz].double(); T = T[:, nz]          # Xd [N,h,128k,128c], Kb [N,h,128k]
    Pm = (Kb[..., None] * Xd)                         # exact products (f64)
    def lanetree(u):                                  # u [N,h,w,l32,c] f32 -> balanced butterfly over 16,8,4,2,1 then warps
        for b in (16, 8, 4, 2, 1):
            u = u + u[:, :, :, torch.arange(32, device=u.device) ^ b, :]
        return u[:, :, 0, 0, :] + u[:, :, 1, 0, :]
    Q = Pm.reshape(*Pm.shape[:2], 2, 2, 32, 128)      # k = r*64 + w*32 + l
    p = f32(Q)                                        # rounded products
    Tl = {}
    for lab_, u in (('plain', p[:, :, 0] + p[:, :, 1]), ('fmaR0', f32(Q[:, :, 0] + p[:, :, 1].double())), ('fmaR1', f32(Q[:, :, 1] + p[:, :, 0].double()))):
        Tl[lab_] = lanetree(u.contiguous())
    tv = T.view(torch.int32)
    mp = (Tl['plain'].view(torch.int32) == tv); mf = (Tl['fmaR0'].view(torch.int32) == tv); mg = (Tl['fmaR1'].view(torch.int32) == tv)
    print(nm, 'per column j (0..127): [match plain, match fmaR0] fraction; neither count', int((~mp & ~mf).sum()))
    fr = []
    for jj in range(128):
        fr.append((round(float(mp[..., jj].float().mean()), 2), round(float(mf[..., jj].float().mean()), 2)))
    print(nm, fr[:64], flush=True)
    print(nm, 'only plain/only fma/both/neither(any model)', int((mp & ~mf).sum()), int((mf & ~mp).sum()), int((mp & mf).sum()), int((~mp & ~mf & ~mg).sum()), flush=True)
