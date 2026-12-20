"""E-0181: where do the O' elements differ between two kernel modules? column-structure analysis (CHK X tensor), layer LY, first step. usage: diag181.py LAYER"""
import os, sys, json, torch, importlib.util
N = 64; os.environ['E93_MF'] = str(N)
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
res = []
for mod, per in ((A, PA), (B, PB)):
    d = {k: v.clone() for k, v in d0.items()}; X = torch.zeros(N, Hh, K, V, device=dev); o = inp['o'].clone()
    mod.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], o, L, d, X, [(c, hl) for c, hl in L.xcls if c == 2], 1, N, Hh, Hk, K, V, M, NW=4, per=per, chk=int(os.environ.get("DCHK", "1")), dm=1, tt=TT.clone(), sb=SB, ly=j)
    res.append(X)
m = res[0].view(torch.int32) != res[1].view(torch.int32)      # [N, H, K, V]
print('differing elements', int(m.sum()), 'of', m.numel())
perj = m.sum(2)           # [N, H, V]: number of k differing per column
print('columns with any diff', int((perj > 0).sum()), 'columns with all 128 k differ', int((perj == 128).sum()), 'hist of count (nonzero):', torch.bincount(perj[perj > 0].flatten(), minlength=129).nonzero().flatten().tolist()[:20])
perk = m.sum(3); print('rows k with any diff per (n,h): mean', float((perk > 0).float().mean()), ' k-with-all-V-differ', int((perk == 128).sum()))
print('heads with diff', torch.nonzero(m.flatten(0, 0).sum((0, 2, 3)) > 0).flatten().tolist())
# decode-only test: is the difference per column j a pure shift of the t term? check ulp distance
a = res[0]; b = res[1]; ui = (a.view(torch.int32) - b.view(torch.int32)).abs()[m]
print('ulp distance hist', torch.bincount(ui.clamp(max=8)).tolist())
