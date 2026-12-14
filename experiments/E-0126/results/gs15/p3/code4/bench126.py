"""E-0126 p1 kernel bench: gdn126._stx (fused, one launch per class) vs gdn98x cls1 (_p1x + _p2x ONE = engine98x), one GDN layer.
Parts:
  eq    : exec_15 dump (x15/ab/first.pt, S5 layer 0) tiled to 512 rows, 3 chained steps; bytes differing per stored tensor and o values
          differing, fused (NW 2 / 4 / 8) vs cls1 (NW 4, accepted kernel of engine98x).
  ms    : ms per layer call on the dump at rows 128 / 416 / 512: cls1 vs fused NW 2 / 4 / 8.
  plans : codec ms per decode STEP (sum of the 24 GDN layers) at 512 rows for whole state plans (random codes, zero queue, dump q / k / v
          inputs of layer 0 for every layer): fused NW 4 for every plan, cls1 too when the plan has no width-32 head.
usage: python bench126.py <first.pt> <out.json> <label=plan.pt,...> [rows=128,416,512]"""
import sys, json
import torch
import gdn98k as GK, gdn98x as GX
import gdn126 as G

f, out = sys.argv[1], sys.argv[2]
PLANS = [x.split('=', 1) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else []
ROWS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '128,416,512').split(',')]
D = torch.load(f, map_location='cuda')
l2 = D['l2']
res = dict(rows=ROWS, gpu=torch.cuda.get_device_name(), eq={}, ms={}, plans={})


def inputs(R):
    m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    til = lambda t: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous()
    q, k, v, g, beta = (til(D[n]) for n in ('q', 'k', 'v', 'g', 'beta'))
    _, _, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    return dict(R=R, Hk=Hk, DK=DK, Hh=Hh, DV=DV, qc=q.reshape(R * Hk, DK).contiguous(), kc=k.reshape(R * Hk, DK).contiguous(),
                vc=v.reshape(R * Hh, DV).contiguous(), gc=g.reshape(-1).contiguous(), bc=beta.reshape(-1).contiguous(), dt=v.dtype)


def bufs(E, M):
    R, Hh, DK, DV = E['R'], E['Hh'], E['DK'], E['DV']
    E['X'] = torch.empty(R * Hh, DK, DV, device='cuda'); E['ps'] = torch.zeros(R * Hh, DV // 32, DK, device='cuda')
    E['qn'] = torch.zeros(R * Hh, M, DK, dtype=torch.uint8, device='cuda'); E['qns'] = torch.zeros(R * Hh, M, device='cuda')
    E['o'] = torch.empty(R * Hh, DV, dtype=E['dt'], device='cuda')


def run_cls1(E, L, d, NW=4):
    R, Hh, Hk, DK, DV = E['R'], E['Hh'], E['Hk'], E['DK'], E['DV']; M = d['qp'].shape[1]; o = E['o']; qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    for c, hl in L.xcls:
        nc = hl.numel()
        GX._p1x[(R * nc, DV // 32)](E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], o, L.meta, d['codes'], d['aux'], L.NB, L.NA, *qa, E['X'], E['ps'], E['qn'], E['qns'], o, hl, DK ** -0.5,
                                    H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, NC=nc, BC=c, HOIST=False, DEC=1, QAP=1, QLOOP=1, PWT=1, WX=1, W=L.w,
                                    ONE=(c == 2), num_warps=NW, enable_fp_fusion=False)
    for c, hl in L.xcls:
        nc = hl.numel()
        GX._p2x[(R * nc, DV // 32)](E['kc'], E['vc'], E['bc'], L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, E['X'], E['ps'], E['qn'], E['qns'], hl,
                                    H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, NC=nc, BC=c, ENC=2 if c == 2 else 1, QSH=1, num_warps=NW, enable_fp_fusion=False)
    return o


def run_fused(E, L, d, NW=4):
    M = d['qp'].shape[1]
    return G.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], L, d, E['X'], L.xcls, l2, E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], M, NW=NW)


def timeit(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(3):
        e0.record()
        for _ in range(n): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / n)
    return round(min(ts), 4)


def dump_state(R):
    sb = D['store_before']; m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    return {n: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous() for n, t in sb.items()}


Ld = G.Lay(D['meta'][:, 0].cpu(), D['w'], 'cuda'); assert Ld.NB == D['NB'] and Ld.NA == D['NA'] and torch.equal(Ld.meta, D['meta'].int()), 'layout'
res['dump_bits'] = Ld.bits
# ---- eq
R = max(ROWS); E = inputs(R); st0 = dump_state(R); bufs(E, st0['qp'].shape[1])
ref = {n: t.clone() for n, t in st0.items()}; oref = [run_cls1(E, Ld, ref).clone() for _ in range(3)]
for nw in (4, 2, 8):
    d = {n: t.clone() for n, t in st0.items()}; dif = {}
    for s in range(3):
        o = run_fused(E, Ld, d, nw).clone(); dif[f'o{s + 1}'] = int((o.view(torch.int16) != oref[s].view(torch.int16)).sum())
    dif.update({n: int((d[n].view(torch.uint8) != ref[n].view(torch.uint8)).sum()) for n in d})
    res['eq'][f'fused_nw{nw}'] = dif; print('eq', nw, dif, flush=True)
res['eq_bytes'] = {n: t.numel() * t.element_size() for n, t in ref.items()}
del ref, d
# ---- ms on the dump layer
for R in ROWS:
    E = inputs(R); d = dump_state(R); bufs(E, d['qp'].shape[1])
    r = dict(cls1=timeit(lambda: run_cls1(E, Ld, d)))
    for nw in (2, 4, 8): r[f'fused_nw{nw}'] = timeit(lambda: run_fused(E, Ld, d, nw))
    for c, _ in Ld.xcls:
        r[f'cls{c}_cls1'] = timeit(lambda: run_cls1(E, type('L', (), dict(xcls=[x for x in Ld.xcls if x[0] == c], meta=Ld.meta, NB=Ld.NB, NA=Ld.NA, w=Ld.w))(), d))
        r[f'cls{c}_fused'] = timeit(lambda: G.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], Ld, d, E['X'], Ld.xcls, l2, E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], d['qp'].shape[1], only=c))
    res['ms'][R] = r; print('ms', R, r, flush=True)
# ---- whole plans: codec ms per step (24 layers) at 512 rows
R = 512; E = inputs(R); M = 8; bufs(E, M)
for lab, pf in PLANS:
    P = torch.load(pf, map_location='cpu', weights_only=False)['plan']; ks = sorted(P); tot = dict(fused=0.0, cls1=0.0); hist = {}
    has32 = any(int(b) == 32 for k in ks for b in P[k][0].tolist())
    for k in ks:
        bits, w = P[k]; L = G.Lay(bits, w, 'cuda'); H = L.H; assert H == E['Hh'], (H, E['Hh'])
        for b in L.bits: hist[b] = hist.get(b, 0) + 1
        torch.manual_seed(0)
        d = dict(codes=torch.randint(0, 256, (R, L.NB), dtype=torch.uint8, device='cuda'), aux=(torch.rand(R, L.NA, device='cuda') * 0.02 + 0.005).half(),
                 qp=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qps=torch.zeros(R, M, H, device='cuda'),
                 qv=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qvs=torch.zeros(R, M, H, device='cuda'))
        for b, co, ao, nb, na in L.heads:
            if b == 32: d['aux'][:, ao:ao + na] = (torch.rand(R, na // 2, device='cuda') * 0.02).view(torch.float16)
        tot['fused'] += timeit(lambda: run_fused(E, L, d), n=10)
        if not has32: tot['cls1'] += timeit(lambda: run_cls1(E, L, d), n=10)
    res['plans'][lab] = dict(file=pf, hist={str(b): n for b, n in sorted(hist.items())}, ms_step={k: round(v, 3) for k, v in tot.items() if v})
    print('plan', lab, res['plans'][lab], flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('done', out)
