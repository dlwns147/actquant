"""E-0171: run-to-run determinism of ONE kernel build: same inputs / state, REP launches, compare every output byte to the first run. usage: det171.py MODULE_PATH [REP=20] [N=256] [DM=1] [LAYERS=all]"""
import os, sys, json, torch, importlib.util
path = sys.argv[1]; REP = int(sys.argv[2]) if len(sys.argv) > 2 else 20; N = int(sys.argv[3]) if len(sys.argv) > 3 else 256; DM = int(sys.argv[4]) if len(sys.argv) > 4 else 1
LY = sys.argv[5] if len(sys.argv) > 5 else 'all'
os.environ['E93_MF'] = str(N)
sp = importlib.util.spec_from_file_location('gs_x', path); GS = importlib.util.module_from_spec(sp); sys.modules['gs_x'] = GS; sp.loader.exec_module(GS)
import gdn126 as G0, state98f as SF
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto)
g = torch.Generator(device=dev).manual_seed(11); bad = 0; tot = 0
for j in (range(24) if LY == 'all' else [int(x) for x in LY.split(',')]):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
    d0 = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
              qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
              qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
    inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
               gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g))
    TT = torch.full((24, N), 100, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev); ref = None
    for rep in range(REP):
        d = {k: v.clone() for k, v in d0.items()}; o = torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev); SS = torch.zeros(N, Hh, K, V, device=dev)
        kw = dict(dm=DM, tt=TT[j].clone(), sb=SB, ly=j) if DM else {}
        GS.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], o, L, d, SS, L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=PER, **kw)
        cur = [o.view(torch.uint8)] + [d[n].view(torch.uint8) for n in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')]
        if ref is None: ref = [c.clone() for c in cur]
        else:
            for a, b in zip(ref, cur): tot += 1; bad += int(not torch.equal(a, b))
print('layers', LY, 'DM', DM, 'REP', REP, 'compared', tot, 'run-to-run differ', bad, flush=True)
