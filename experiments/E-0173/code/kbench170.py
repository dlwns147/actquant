"""E-0170 step 3: kernel-only cost of the dither modes. One decode step of the engine's state kernel (gdn126s.step, auto159 auto_max switches) for ALL 24 layers of plan DB7 at N rows (default 256, as the throughput runs),
synthetic inputs and states (random codes / scales / queue), CUDA events, median of R repeats of the 24-layer pass.  Run on a GPU alone.  usage: kbench170.py out.json [N=256] [R=20]"""
import os, sys, json, time, torch
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256; R = int(sys.argv[3]) if len(sys.argv) > 3 else 20
os.environ['E93_MF'] = str(N)
import gdn126s as GS, gdn126 as G0, state98f as SF, packed98 as P
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto)
g = torch.Generator(device=dev).manual_seed(5)
layers = []
for j in range(24):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
    d = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
             qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
             qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
    inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
               gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), SS=torch.zeros(N, Hh, K, V, device=dev))
    layers.append((j, L, d, inp, Hh, Hk))
TT = torch.full((24, N), 300, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev); res = {}
for DM in (0, 1, 2, 0, 1, 2):
    ts = []
    for rep in range(R + 3):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
        for j, L, d, inp, Hh, Hk in layers:
            kw = dict(dm=DM, tt=TT[j], sb=SB, ly=j) if DM else {}
            GS.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=PER, **kw)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts = sorted(ts[3:]); res.setdefault(str(DM), []).append(dict(median_ms=ts[len(ts) // 2], min_ms=ts[0], max_ms=ts[-1]))
    print(DM, res[str(DM)][-1], flush=True)
json.dump(dict(N=N, R=R, layers=24, ms_per_24layer_pass=res), open(out, 'w'), indent=1)
