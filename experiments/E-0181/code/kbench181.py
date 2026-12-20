"""E-0181 kernel timing: modules given by path (name=path ...), 24 layers of plan DB7, N=256 rows, synthetic state as kbench170, CUDA events, median of R of the 24-layer pass,
DM 0 (rtn) and DM 1 (quad) per module, interleaved passes. GPU alone. usage: kbench181.py out.json N R PASSES name=path ..."""
import os, sys, json, torch, importlib.util
out = sys.argv[1]; N = int(sys.argv[2]); R = int(sys.argv[3]); PASSES = int(sys.argv[4]); specs = [a.split('=', 1) for a in sys.argv[5:]]
os.environ['E93_MF'] = str(N)
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
mods = {n: load('gsb_' + n, p) for n, p in specs}
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]
PERS = {n: m.per_from(auto) for n, m in mods.items()}
g = torch.Generator(device=dev).manual_seed(5); layers = []
for j in range(24):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
    d = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
             qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
             qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
    inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
               gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), SS=torch.zeros(N, Hh, K, V, device=dev))
    layers.append((j, L, d, inp, Hh, Hk))
TT = torch.full((24, N), 300, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev); res = {}
for ps in range(PASSES):
    for n, mod in mods.items():
        for DM in ((0, 1) if n in os.environ.get('KB_DM0', 'final').split(',') else (1,)):
            ts = []
            for rep in range(R + 3):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
                for j, L, d, inp, Hh, Hk in layers:
                    kw = dict(dm=DM, tt=TT[j], sb=SB, ly=j) if DM else {}
                    mod.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=PERS[n], **kw)
                e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
            ts = sorted(ts[3:]); res.setdefault(f'{n}_dm{DM}', []).append(ts[len(ts) // 2])
    print(ps, {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
print(json.dumps({k: [round(x, 2) for x in v] for k, v in res.items()}), flush=True)
json.dump(dict(N=N, R=R, ms=res), open(out, 'w'), indent=1)
