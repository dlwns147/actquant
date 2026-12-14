"""E-0130 step 3a: state-update kernel microbench of the E-0126 packed engine at decode batch R in {32,64,128,256} for three whole-model plans:
 J = E-0121 plan_S20 (head-mixed, fp32 heads included) | R32 = every head width 32 (fp32 in the aux row, no codec) | R16 = every head width 16 (plan_ALL16 widths).
Production fast path = gdn126s.step(per=AUTO) with the E-0126 p3 'auto_max' table (RTX PRO 6000, bench126s_rtx.json) = the engine's `_sts` launches.
Per plan and R: ms per decode step (24 GDN layers, 1 launch set per layer, back-to-back; CUDA events), bytes moved (state read+write: 2 x (NB + 2 NA) per head-row, + decay-queue read
M=8 x 256 B per quantized head-row for heads with a queue; q/k/v/o ignored), roofline ms = bytes / 1.8e12, ratio = roofline / measured.
usage: python bench130.py <first.pt> <bench126s_rtx.json> <planS20.pt> <planALL16.pt> <out.json>   (run with E-0126 code on PYTHONPATH, like bench126s.py)"""
import sys, json, os, torch
import gdn126 as G0
import gdn126s as G
first, autof, pS20, pA16, out = sys.argv[1:6]
BW = 1.8e12
D = torch.load(first, map_location='cuda'); l2 = D['l2']
auto = json.load(open(autof))['auto_max']; per = G.per_from(auto)
S20 = torch.load(pS20, map_location='cpu', weights_only=False)['plan']; A16 = torch.load(pA16, map_location='cpu', weights_only=False)['plan']
PL = {'J': S20, 'R16': {k: (torch.full_like(torch.as_tensor(b), 16), w) for k, (b, w) in A16.items()},
      'R32': {k: (torch.full_like(torch.as_tensor(b), 32), w) for k, (b, w) in A16.items()}}
def inputs(R):
    m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    til = lambda t: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous()
    q, k, v, g, beta = (til(D[n]) for n in ('q', 'k', 'v', 'g', 'beta')); _, _, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    return dict(R=R, Hk=Hk, DK=DK, Hh=Hh, DV=DV, qc=q.reshape(R * Hk, DK).contiguous(), kc=k.reshape(R * Hk, DK).contiguous(), vc=v.reshape(R * Hh, DV).contiguous(),
                gc=g.reshape(-1).contiguous(), bc=beta.reshape(-1).contiguous(), X=torch.empty(R * Hh, DK, DV, device='cuda'), o=torch.empty(R * Hh, DV, dtype=v.dtype, device='cuda'))
def timeit(fn, n=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(3):
        e0.record()
        for _ in range(n): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / n)
    return min(ts)
M = 8; res = dict(gpu=torch.cuda.get_device_name(), BW=BW, auto_file=autof, rows={}); torch.manual_seed(0)
for R in (32, 64, 128, 256):
    E = inputs(R)
    for lab, Pl in PL.items():
        ms = 0.0; by = 0.0; widths = {}
        for k in sorted(Pl):
            bits, w = Pl[k]; L = G0.Lay(bits, w, 'cuda'); H = L.H; perL = {c: z for c, z in per.items() if c in L.bits}   # classes present only (wp asserts on code-less plans)
            d = dict(codes=torch.randint(0, 256, (R, L.NB), dtype=torch.uint8, device='cuda'), aux=(torch.rand(R, L.NA, device='cuda') * 0.02 + 0.005).half(),
                     qp=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qps=torch.zeros(R, M, H, device='cuda'),
                     qv=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qvs=torch.zeros(R, M, H, device='cuda'))
            for b, co, ao, nb, na in L.heads:
                if b == 32: d['aux'][:, ao:ao + na] = (torch.rand(R, na // 2, device='cuda') * 0.02).view(torch.float16)
                widths[b] = widths.get(b, 0) + 1
            ms += timeit(lambda: G.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], L, d, E['X'], L.xcls, l2, R, E['Hh'], E['Hk'], E['DK'], E['DV'], M, NW=4, per=perL))
            by += R * sum(2 * (nb + 2 * na) + (M * 256 if b < 32 else 0) for b, co, ao, nb, na in L.heads)
        roof = by / BW * 1e3
        res['rows'][f'{lab}@{R}'] = dict(plan=lab, R=R, ms_step=round(ms, 3), bytes=by, roofline_ms=round(roof, 3), roofline_over_measured=round(roof / ms, 3), widths_per_all_layers=widths)
        print(lab, R, res['rows'][f'{lab}@{R}'], flush=True)
json.dump(res, open(out, 'w'), indent=1); print('done', out)
