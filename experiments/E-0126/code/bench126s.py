"""E-0126 p2 kernel bench s: gdn126s speed variants vs gdn126._stx base (NW 4; = engine98x cls1 bitwise, p1 bench126 eq).
Parts (helpers from bench126b's logic, copied so this file runs alone):
  eq    : exec_15 dump (S5 layer 0) tiled to 512 rows, 3 chained steps per variant: bytes differing per stored tensor, o values differing,
          and for codes: codes differing / of, max |code step| (packed98.unpack_codes per quantized head), aux values differing.
  cls   : ms per class launch at 512 rows (dump S5 layer 0 heads) for every variant x NW in {2, 4, 8}.
  ms    : ms per layer call (all classes) at 128 / 512 rows.
  plans : codec ms per decode step (24 GDN layers) at 512 rows for whole plans (random codes, zero queue; as bench126b).
usage: python bench126s.py <first.pt> <out.json> <label=plan.pt,...> [variants]"""
import sys, json, os
import torch
import gdn126 as G0
import gdn126s as G
import packed98 as P

f, out = sys.argv[1], sys.argv[2]
PLANS = [x.split('=', 1) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else []
VAR = dict(G.VARS)
if len(sys.argv) > 4: VAR = {k: VAR[k] for k in sys.argv[4].split(',')}
D = torch.load(f, map_location='cuda')
l2 = D['l2']
res = dict(gpu=torch.cuda.get_device_name(), eq={}, cls={}, ms={}, plans={})


def inputs(R):
    m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    til = lambda t: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous()
    q, k, v, g, beta = (til(D[n]) for n in ('q', 'k', 'v', 'g', 'beta'))
    _, _, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    return dict(R=R, Hk=Hk, DK=DK, Hh=Hh, DV=DV, qc=q.reshape(R * Hk, DK).contiguous(), kc=k.reshape(R * Hk, DK).contiguous(),
                vc=v.reshape(R * Hh, DV).contiguous(), gc=g.reshape(-1).contiguous(), bc=beta.reshape(-1).contiguous(), dt=v.dtype,
                X=torch.empty(R * Hh, DK, DV, device='cuda'), o=torch.empty(R * Hh, DV, dtype=v.dtype, device='cuda'))


def dump_state(R):
    sb = D['store_before']; m0 = D['k'].shape[0]; rep = (R + m0 - 1) // m0
    return {n: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous() for n, t in sb.items()}


def run(E, L, d, v, NW=4, only=None, nw=None, per=None):
    M = d['qp'].shape[1]
    if v is None:
        return G0.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], L, d, E['X'], L.xcls, l2, E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], M, NW=NW, only=only)
    return G.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], L, d, E['X'], L.xcls, l2, E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], M, NW=NW,
                  only=only, nw=nw, per=per, **v)


def timeit(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(3):
        e0.record()
        for _ in range(n): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / n)
    return round(min(ts), 4)


def code_diff(L, a, b):
    """codes differing / of, max |code step| over quantized heads; aux fp16 values differing."""
    nd = tot = 0; mx = 0
    for b_, co, ao, nb, na in L.heads:
        if b_ >= 16: continue
        ca = P.unpack_codes(a['codes'][:, co:co + nb], b_); cb = P.unpack_codes(b['codes'][:, co:co + nb], b_)
        dd = (ca - cb).abs(); nd += int((dd > 0).sum()); tot += dd.numel(); mx = max(mx, int(dd.max()))
    ax = int((a['aux'].view(torch.int16) != b['aux'].view(torch.int16)).sum())
    return dict(codes_differ=nd, codes_of=tot, code_step_max=mx, aux_values_differ=ax, aux_of=a['aux'].numel())


Ld = G0.Lay(D['meta'][:, 0].cpu(), D['w'], 'cuda')
R = 512; E = inputs(R); st0 = dump_state(R)
ref = {n: t.clone() for n, t in st0.items()}; oref = [run(E, Ld, ref, None).clone() for _ in range(3)]
for name, v in VAR.items():
    d = {n: t.clone() for n, t in st0.items()}; dif = {}
    for s in range(3):
        o = run(E, Ld, d, v).clone(); dif[f'o{s + 1}'] = int((o.view(torch.int16) != oref[s].view(torch.int16)).sum())
        dif[f'o{s + 1}_maxabs'] = float((o.float() - oref[s].float()).abs().max())
    dif.update({n: int((d[n].view(torch.uint8) != ref[n].view(torch.uint8)).sum()) for n in d})
    dif.update(code_diff(Ld, d, ref))
    res['eq'][name] = dif; print('eq', name, dif, flush=True)
res['eq_bytes'] = {n: t.numel() * t.element_size() for n, t in ref.items()}; res['o_values'] = oref[0].numel()
del ref
d = dump_state(R)
res['cls']['base_stx'] = {c: timeit(lambda: run(E, Ld, d, None, 4, c)) for c, _ in Ld.xcls}
for name, v in VAR.items():
    for nw in (2, 4, 8):
        res['cls'][f'{name}_nw{nw}'] = {c: timeit(lambda: run(E, Ld, d, v, nw, c)) for c, _ in Ld.xcls}
    print('cls', name, {k: res['cls'][k] for k in res['cls'] if k.startswith(name + '_')}, flush=True)
# best NW per class for each variant
best = {name: {c: min((2, 4, 8), key=lambda nw: res['cls'][f'{name}_nw{nw}'][c]) for c, _ in Ld.xcls} for name in VAR}
res['best_nw'] = best
# class-specialised configs: per class the fastest (variant, NW) -- auto_max over every variant; auto_be over the variants that were
# bytes-equal to base in 'eq' above at NW 4 (NW 2 / 8 changed bytes in p1); auto_nc over variants that left codes / aux / queue bytes equal (o may differ)
okbe = [n for n in VAR if all(res['eq'][n][k] == 0 for k in ('o1', 'o2', 'o3', 'codes', 'aux', 'qp', 'qps', 'qv', 'qvs'))]
oknc = [n for n in VAR if all(res['eq'][n][k] == 0 for k in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs'))]
pick = lambda names, nws: {c: list(min(((n, w) for n in names for w in nws), key=lambda x: res['cls'][f'{x[0]}_nw{x[1]}'][c])) for c, _ in Ld.xcls}
res['auto_be'] = pick(okbe, (4,)); res['auto_nc'] = pick(oknc, (4,)); res['auto_max'] = pick(list(VAR), (2, 4, 8))
AUTO = {k: G.per_from(res[k]) for k in ('auto_be', 'auto_nc', 'auto_max')}
print('auto', {k: res[k] for k in AUTO}, flush=True)
R = 512; E = inputs(R); st0 = dump_state(R); ref = {n: t.clone() for n, t in st0.items()}; oref = [run(E, Ld, ref, None).clone() for _ in range(3)]
for name, per in AUTO.items():
    d = {n: t.clone() for n, t in st0.items()}; dif = {}
    for s in range(3):
        o = run(E, Ld, d, {}, per=per).clone(); dif[f'o{s + 1}'] = int((o.view(torch.int16) != oref[s].view(torch.int16)).sum())
    dif.update({n: int((d[n].view(torch.uint8) != ref[n].view(torch.uint8)).sum()) for n in d}); dif.update(code_diff(Ld, d, ref))
    res['eq'][name] = dif; print('eq', name, dif, flush=True)
del ref, st0
for R in (128, 512):
    E = inputs(R); d = dump_state(R)
    r = dict(base_stx=timeit(lambda: run(E, Ld, d, None)))
    for name, v in VAR.items():
        r[name] = timeit(lambda: run(E, Ld, d, v)); r[name + '_bestnw'] = timeit(lambda: run(E, Ld, d, v, nw=best[name]))
    for name, per in AUTO.items(): r[name] = timeit(lambda: run(E, Ld, d, {}, per=per))
    res['ms'][R] = r; print('ms', R, r, flush=True)
R = 512; E = inputs(R); M = 8
PV = os.environ.get('B126_PLANVARS', 'base,dx,fqfd,rcdxwpfq').split(',')
for lab, pf in PLANS:
    Pl = torch.load(pf, map_location='cpu', weights_only=False)['plan']; tot = {}
    for k in sorted(Pl):
        bits, w = Pl[k]; L = G0.Lay(bits, w, 'cuda'); H = L.H
        torch.manual_seed(0)
        d = dict(codes=torch.randint(0, 256, (R, L.NB), dtype=torch.uint8, device='cuda'), aux=(torch.rand(R, L.NA, device='cuda') * 0.02 + 0.005).half(),
                 qp=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qps=torch.zeros(R, M, H, device='cuda'),
                 qv=torch.zeros(R, M, H, 128, dtype=torch.uint8, device='cuda'), qvs=torch.zeros(R, M, H, device='cuda'))
        for b, co, ao, nb, na in L.heads:
            if b == 32: d['aux'][:, ao:ao + na] = (torch.rand(R, na // 2, device='cuda') * 0.02).view(torch.float16)
        tot['base_stx'] = tot.get('base_stx', 0.0) + timeit(lambda: run(E, L, d, None), n=10)
        for name, v in VAR.items():
            if name not in PV: continue         # plans: NC (heads per class) is constexpr -> every layer x variant compiles; keep the list short
            tot[name] = tot.get(name, 0.0) + timeit(lambda: run(E, L, d, v), n=10)
        for name, per in AUTO.items():          # p4: a layer whose code rows are not 4-byte aligned cannot run WP -> that variant is n/a for the plan (counted, not summed)
            try: tot[name] = tot.get(name, 0.0) + timeit(lambda: run(E, L, d, {}, per=per), n=10)
            except AssertionError as ex: tot.setdefault('na_' + name, []).append(k); print('n/a', lab, k, name, str(ex)[:60], flush=True)
    res['plans'][lab] = dict(file=pf, ms_step={k: round(v, 3) for k, v in tot.items() if not k.startswith('na_')}, na={k: v for k, v in tot.items() if k.startswith('na_')})
    print('plan', lab, res['plans'][lab], flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('done', out)
