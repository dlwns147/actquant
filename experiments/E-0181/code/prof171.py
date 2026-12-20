"""E-0171 step 1a: per-bit-class state-kernel time (24 layers, 256 rows, synthetic state as kbench170), registers / spills / shared memory of every compiled _sts specialisation,
bytes moved per class and achieved bandwidth, plus a device copy bandwidth reference.  usage: prof171.py out.json [N=256] [R=20] [DMS=0,1]"""
import os, sys, json, torch
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256; R = int(sys.argv[3]) if len(sys.argv) > 3 else 20
DMS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '0,1').split(',')]
os.environ['E93_MF'] = str(N)
import gdn126s as GS, gdn126 as G0, state98f as SF, packed98 as P
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto)
print('PER', PER, flush=True)
META = {}
class Prox:
    def __init__(s, k): s.k = k
    def __getitem__(s, grid):
        f = s.k[grid]
        def call(*a, **kw):
            r = f(*a, **kw); key = (kw['BC'], kw.get('DM', 0), kw.get('FQ'), kw.get('WP'), kw.get('RC'), kw.get('SP'), kw.get('num_warps'))
            if key not in META and hasattr(r, 'n_regs'):
                META[key] = dict(n_regs=r.n_regs, n_spills=r.n_spills, shared=r.metadata.shared, num_warps=kw.get('num_warps'), num_stages=getattr(r.metadata, 'num_stages', None))
            return r
        return call
GS._sts = Prox(GS._sts)
g = torch.Generator(device=dev).manual_seed(5)
layers = []; cnt = {}; byt = {}
for j in range(24):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
    for b in bits.tolist(): cnt[b] = cnt.get(b, 0) + 1
    d = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
             qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
             qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
    inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
               gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), SS=torch.zeros(N, Hh, K, V, device=dev))
    layers.append((j, L, d, inp, Hh, Hk))
    for c, hl in L.xcls:
        nh = hl.numel(); st = K * V * (c if c < 16 else 16) / 8
        if c == 2: ax = K * V // 32 * 2 + V * 2
        else: ax = K * 2 + V * 2
        qb = M * (K + V) + M * 8
        byt[c] = byt.get(c, 0) + N * nh * ((2 * st if c < 16 else 0) + (2 * ax if c < 16 else 2 * st) + 2 * qb + qb)
print('head counts per width', cnt, flush=True)
TT = torch.full((24, N), 300, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
classes = sorted({c for _, L, _, _, _, _ in layers for c, _ in L.xcls})
def run(DM, only):
    ts = []
    for rep in range(R + 3):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
        for j, L, d, inp, Hh, Hk in layers:
            kw = dict(dm=DM, tt=TT[j], sb=SB, ly=j) if DM else {}
            GS.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=PER, only=only, **kw)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts = sorted(ts[3:]); return ts[len(ts) // 2]
res = dict(N=N, R=R, head_counts=cnt, bytes_per_class_MB={c: byt[c] / 1e6 for c in byt}, classes={})
for DM in DMS:
    for only in [None] + classes:
        ms = run(DM, only); res['classes'].setdefault(str(DM), {})[str(only)] = ms
        print('DM', DM, 'class', only, f'{ms:.3f} ms', flush=True)
for rep in range(2):
    for DM in DMS:
        res.setdefault('all_pass', {}).setdefault(str(DM), []).append(run(DM, None))
print('all_pass', res['all_pass'], flush=True)
# achieved bandwidth per class (rtn)
res['bw_GBs'] = {str(c): byt[c] / 1e9 / (res['classes']['0'][str(c)] / 1e3) for c in classes if res['classes'].get('0', {}).get(str(c))}
x = torch.empty(1 << 30, dtype=torch.uint8, device=dev); y = torch.empty_like(x)
for _ in range(3): y.copy_(x)
e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
for _ in range(10): y.copy_(x)
e1.record(); torch.cuda.synchronize(); res['copy_GBs'] = 10 * 2 * (1 << 30) / 1e9 / (e0.elapsed_time(e1) / 1e3)
res['meta'] = {str(k): v for k, v in META.items()}
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res['bw_GBs']), res['copy_GBs'], flush=True)
for k, v in META.items(): print(k, v)
