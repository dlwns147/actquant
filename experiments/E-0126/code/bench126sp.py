"""E-0126 p10 step 2 kernel bench: single-read state codec (gdn126s SP: whole [K, V] O' tile in registers, codes read once) vs the current best per class
(rcwpfqfd, auto_max nw: 4-bit 2, 6-bit 4, 8-bit 2).  exec_15 dump (S5 layer 0) tiled to 512 rows.
Per class c in 4 / 6 / 8 and num_warps in (4, 8, 16): ms per class launch (512 rows), and after 3 chained steps from the same state: codes differing / of, max |code step|,
aux values differing, o values differing (int16 view) vs the rcwpfqfd launch.
usage: python bench126sp.py <first.pt> <out.json>"""
import sys, json
import torch
import gdn126 as G0
import gdn126s as G
import packed98 as P
f, out = sys.argv[1], sys.argv[2]
D = torch.load(f, map_location='cuda'); l2 = D['l2']
Ld = G0.Lay(D['meta'][:, 0].cpu(), D['w'], 'cuda')
R = 512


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


def run(E, d, c, per):
    return G.step(E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], E['o'], Ld, d, E['X'], Ld.xcls, l2, E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], d['qp'].shape[1], only=c, per=per)


def timeit(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(3):
        e0.record()
        for _ in range(n): fn()
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / n)
    return round(min(ts), 4)


def cdiff(a, b, c):
    nd = tot = mx = 0
    for b_, co, ao, nb, na in Ld.heads:
        if b_ != c: continue
        ca = P.unpack_codes(a['codes'][:, co:co + nb], b_); cb = P.unpack_codes(b['codes'][:, co:co + nb], b_)
        dd = (ca - cb).abs(); nd += int((dd > 0).sum()); tot += dd.numel(); mx = max(mx, int(dd.max()))
    return nd, tot, mx


E = inputs(R); st0 = dump_state(R); res = dict(gpu=torch.cuda.get_device_name(), classes=[c for c, _ in Ld.xcls], cls={})
BEST = {4: 2, 6: 4, 8: 2}
for c in (4, 6, 8):
    if c not in [x for x, _ in Ld.xcls]: continue
    base = {c: dict(rc=1, wp=1, fq=1, fd=1, nw=BEST[c])}
    ref = {n: t.clone() for n, t in st0.items()}; oref = [run(E, ref, c, base).clone() for _ in range(3)]
    r = dict(base_nw=BEST[c], base_ms=timeit(lambda: run(E, dump_state(R) if False else ref, c, base)))
    for nw in (4, 8, 16):
        per = {c: dict(rc=1, wp=1, fq=1, fd=1, sp=1, nw=nw)}
        try:
            d = {n: t.clone() for n, t in st0.items()}; od = [run(E, d, c, per).clone() for _ in range(3)]
            ref2 = {n: t.clone() for n, t in st0.items()}
            for _ in range(3): run(E, ref2, c, base)
            nd, tot, mx = cdiff(d, ref2, c)
            ax = int((d['aux'].view(torch.int16) != ref2['aux'].view(torch.int16)).sum())
            od_ = sum(int((a.view(torch.int16) != b.view(torch.int16)).sum()) for a, b in zip(od, oref))
            r[f'sp_nw{nw}'] = dict(ms=timeit(lambda: run(E, d, c, per)), codes_differ=nd, codes_of=tot, code_step_max=mx, aux_differ=ax, o_differ=od_)
        except Exception as ex:   # noqa: BLE001
            r[f'sp_nw{nw}'] = dict(error=repr(ex)[:300])
        print(c, nw, r[f'sp_nw{nw}'], flush=True)
    res['cls'][c] = r; print('class', c, r, flush=True)
json.dump(res, open(out, 'w'), indent=1); print('done', out)
