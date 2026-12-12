"""E-0098 exec_21 bench of the fused GDN + GGA+PW codec step (one GDN layer) on exec_15's real dump (x15/ab/first.pt, S5 layer 0),
rows tiled to R. Parts:
  eq     : gdn98x variants vs gdn98k v4 (accepted), 3 chained steps, bitwise on o, codes, aux, qp, qps, qv, qvs (R = 512).
  ms     : ms per layer call for v4 (NW 2 / 4) and each variant at R in ROWS.
  abl    : decomposition (v4-equivalent BC = 0 kernel with one part switched off at a time; per-class launches).
  uni4   : the same layout with every head 4-bit (no pivots): v4 and the class kernel.
usage: python bench21.py <first.pt> <out.json> [rows=128,416,512]"""
import sys, json
import torch
import gdn98k as GK, gdn98x as GX

f, out = sys.argv[1], sys.argv[2]
ROWS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '128,416,512').split(',')]
D = torch.load(f, map_location='cuda')
meta0, w, NB0, NA0, l2 = D['meta'], D['w'], D['NB'], D['NA'], D['l2']
bits0 = [int(x) for x in meta0[:, 0].tolist()]
res = dict(rows=ROWS, bits=bits0, eq={}, ms={}, abl={}, uni4={}, cls={})


def setup(R, meta=None, NB=None, NA=None, uni=False):
    sb = D['store_before']; m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    til = lambda t: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous()
    q, k, v, g, beta = (til(D[n]) for n in ('q', 'k', 'v', 'g', 'beta'))
    st = {n: til(t) for n, t in sb.items()}
    if uni:
        torch.manual_seed(0)
        st['codes'] = torch.randint(0, 256, (R, NB), dtype=torch.uint8, device='cuda')
        st['aux'] = (torch.rand(R, NA, device='cuda') * 0.02 + 0.005).half()
    _, _, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]; M = sb['qp'].shape[1]
    E = dict(R=R, Hk=Hk, DK=DK, Hh=Hh, DV=DV, M=M, meta=meta if meta is not None else meta0, NB=NB or NB0, NA=NA or NA0,
             qc=q.reshape(R * Hk, DK).contiguous(), kc=k.reshape(R * Hk, DK).contiguous(), vc=v.reshape(R * Hh, DV).contiguous(),
             gc=g.reshape(-1).contiguous(), bc=beta.reshape(-1).contiguous(), nbk=DV // 32)
    E['X'] = torch.empty(R * Hh, DK, DV, device='cuda'); E['ps'] = torch.zeros(R * Hh, E['nbk'], DK, device='cuda')
    E['qn'] = torch.zeros(R * Hh, M, DK, dtype=torch.uint8, device='cuda'); E['qns'] = torch.zeros(R * Hh, M, device='cuda')
    E['cj'] = torch.zeros(R * Hh, M, device='cuda'); E['o'] = torch.empty(R * Hh, DV, dtype=v.dtype, device='cuda')
    bl = [int(x) for x in E['meta'][:, 0].tolist()]
    E['cls'] = {c: torch.tensor([h for h in range(Hh) if bl[h] == c], dtype=torch.int32, device='cuda') for c in sorted(set(bl))}
    return E, st


def run_v4(E, d, NW=4):
    R, Hh, Hk, DK, DV, M = E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], E['M']; o = E['o']; qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    GK._p1[(R * Hh, E['nbk'])](E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], o, E['meta'], d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'], o, o, o, DK ** -0.5,
                               H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CHECK=False, CB=32, num_warps=NW, enable_fp_fusion=False)
    GK._p2[(R * Hh, E['nbk'])](E['kc'], E['vc'], E['bc'], E['meta'], w, d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'],
                               H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, num_warps=NW, enable_fp_fusion=False)
    return o


def run_x(E, d, NW=4, NW2=None, cls=False, hoist=False, only=None, p1=True, p2=True, one=False, **sw):
    """gdn98x step. cls: one launch per bit class (BC constexpr); hoist: _p0x first; only: run just this class (timing per class);
    sw: ablation switches DEC QAP QLOOP PWT WX ENC QSH (default 1)."""
    R, Hh, Hk, DK, DV, M = E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], E['M']; o = E['o']; qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    s1 = dict(DEC=sw.get('DEC', 1), QAP=sw.get('QAP', 1), QLOOP=sw.get('QLOOP', 1), PWT=sw.get('PWT', 1), WX=sw.get('WX', 1))
    s2 = dict(ENC=sw.get('ENC', 1), QSH=sw.get('QSH', 1)); NW2 = NW2 or NW
    groups = [(c, hl) for c, hl in E['cls'].items() if only is None or c == only] if cls else [(0, E['cls'][bits0[0]])]
    if hoist and p1:
        GX._p0x[(R * Hh,)](E['qc'], E['kc'], E['gc'], E['bc'], E['meta'], d['qp'], d['qps'], E['qn'], E['qns'], E['cj'], E['cls'][bits0[0]], DK ** -0.5,
                           H=Hh, HK=Hk, REP=Hh // Hk, K=DK, M=M, L2=l2, NC=1, BC=0, num_warps=4, enable_fp_fusion=False)
    if p1:
        for c, hl in groups:
            nc = Hh if c == 0 else hl.numel()
            GX._p1x[(R * nc, E['nbk'])](E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], o, E['meta'], d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'], E['cj'], hl, DK ** -0.5,
                                        H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, NC=nc, BC=c, HOIST=hoist, **s1, W=w, ONE=(one and c == 2), num_warps=NW, enable_fp_fusion=False)
    if p2:
        for c, hl in groups:
            nc = Hh if c == 0 else hl.numel()
            GX._p2x[(R * nc, E['nbk'])](E['kc'], E['vc'], E['bc'], E['meta'], w, d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'], hl,
                                        H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, NC=nc, BC=c, **dict(s2, ENC=2 if (one and c == 2) else s2['ENC']), num_warps=NW2, enable_fp_fusion=False)
    return o


def timeit(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        e0.record()
        for _ in range(n): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / n)
    return round(min(ts), 4)


def cmp(a, b):
    return {n: int((a[n].view(torch.uint8) != b[n].view(torch.uint8)).sum()) for n in a}


VAR = {   # name -> (runner kwargs); all value-preserving by construction, checked by 'eq'
    'v4nw2': dict(v4=True, NW=2),
    'x0': dict(),                                   # gdn98x BC = 0 (= v4 path through the new module)
    'cls': dict(cls=True),
    'cls_nw2': dict(cls=True, NW=2),
    'cls_hoist': dict(cls=True, hoist=True),
    'cls_hoist_nw2': dict(cls=True, hoist=True, NW=2),
    'cls_hoist_nw2_4': dict(cls=True, hoist=True, NW=2, NW2=4),
}


def go(E, d, kw):
    kw = dict(kw)
    if kw.pop('v4', False): return run_v4(E, d, kw.get('NW', 4))
    return run_x(E, d, **kw)


# ---- eq (R = 512, 3 chained steps)
E, st0 = setup(max(ROWS))
ref = {n: t.clone() for n, t in st0.items()}; oref = []
for _ in range(3): oref.append(run_v4(E, ref).clone())
for name, kw in VAR.items():
    d = {n: t.clone() for n, t in st0.items()}; dif = {}
    for s in range(3):
        o = go(E, d, kw).clone()
        dif[f'o{s + 1}'] = int((o.view(torch.int16) != oref[s].view(torch.int16)).sum())
    dif.update(cmp(d, ref)); res['eq'][name] = dif
    print('eq', name, dif, flush=True)
res['values'] = {n: t.numel() for n, t in ref.items()}
del ref, d

# ---- ms per layer
for R in ROWS:
    E, st0 = setup(R); d = {n: t.clone() for n, t in st0.items()}
    r = {'v4': timeit(lambda: run_v4(E, d))}
    for name, kw in VAR.items(): r[name] = timeit(lambda: go(E, d, kw))
    # memory floor: read + write every stored byte once (codes, aux, queue)
    tot = sum(t.numel() * t.element_size() for t in d.values())
    r['bytes_per_row'] = tot // R
    buf = torch.empty(tot, dtype=torch.uint8, device='cuda'); src = torch.cat([t.view(torch.uint8).reshape(-1) for t in d.values()])
    r['copy_floor'] = timeit(lambda: buf.copy_(src))
    res['ms'][R] = r; print('ms', R, r, flush=True)
    if R == max(ROWS):
        # ---- decomposition on v4-equivalent BC = 0 kernel and on the class kernel
        A = {}
        for tag, base in (('x0', dict()), ('cls', dict(cls=True))):
            A[tag + ':full'] = timeit(lambda: run_x(E, d, **base))
            A[tag + ':p1'] = timeit(lambda: run_x(E, d, p2=False, **base))
            A[tag + ':p2'] = timeit(lambda: run_x(E, d, p1=False, **base))
            for sw in ('DEC', 'QAP', 'QLOOP', 'PWT', 'WX'):
                A[f'{tag}:p1-no{sw}'] = timeit(lambda: run_x(E, d, p2=False, **base, **{sw: 0}))
            A[f'{tag}:p1-bare'] = timeit(lambda: run_x(E, d, p2=False, **base, DEC=0, QAP=0, QLOOP=0, PWT=0, WX=0))
            for sw in ('ENC', 'QSH'):
                A[f'{tag}:p2-no{sw}'] = timeit(lambda: run_x(E, d, p1=False, **base, **{sw: 0}))
            A[f'{tag}:p2-bare'] = timeit(lambda: run_x(E, d, p1=False, **base, ENC=0, QSH=0))
            print('abl', tag, {k: v for k, v in A.items() if k.startswith(tag)}, flush=True)
        A['hoist:p0'] = timeit(lambda: GX._p0x[(R * E['Hh'],)](E['qc'], E['kc'], E['gc'], E['bc'], E['meta'], d['qp'], d['qps'], E['qn'], E['qns'], E['cj'], E['cls'][bits0[0]], E['DK'] ** -0.5,
                                                               H=E['Hh'], HK=E['Hk'], REP=E['Hh'] // E['Hk'], K=E['DK'], M=E['M'], L2=l2, NC=1, BC=0, num_warps=4, enable_fp_fusion=False))
        res['abl'] = A
        C = {}
        for c, hl in E['cls'].items():
            C[c] = dict(heads=hl.numel(), p1=timeit(lambda: run_x(E, d, cls=True, only=c, p2=False)), p2=timeit(lambda: run_x(E, d, cls=True, only=c, p1=False)),
                        p1_hoist_nw2=timeit(lambda: run_x(E, d, cls=True, hoist=False, only=c, p2=False, NW=2)))
            C[c]['ms_per_head'] = round((C[c]['p1'] + C[c]['p2']) / hl.numel(), 4)
        res['cls'] = C; print('cls', C, flush=True)
    del E, st0, d
    torch.cuda.empty_cache()

# ---- uniform 4-bit plan, same layout rules (no pivot heads)
R = max(ROWS); Hh = D['v'].shape[2]; K = D['k'].shape[3]
m4 = torch.tensor([[4, h * K * K // 2, h * 2 * K, -1] for h in range(Hh)], dtype=torch.int32, device='cuda')
E, st0 = setup(R, meta=m4, NB=Hh * K * K // 2, NA=Hh * 2 * K, uni=True); d = {n: t.clone() for n, t in st0.items()}
bits0_save = bits0; bits0 = [4] * Hh
res['uni4'] = dict(v4=timeit(lambda: run_v4(E, d)), v4nw2=timeit(lambda: run_v4(E, d, 2)), cls=timeit(lambda: run_x(E, d, cls=True)),
                   cls_hoist_nw2=timeit(lambda: run_x(E, d, cls=True, hoist=True, NW=2)))
print('uni4', res['uni4'], flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('DONE', flush=True)
