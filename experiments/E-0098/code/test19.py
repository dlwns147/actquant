"""E-0098 exec_19 unit test + bench of gdn98u (_p1u / _p2u, no O' block) vs gdn98k v4 (_p1 / _p2) on a REAL in-model decode call
(exec_15's dump x15/ab/first.pt: S5 layer, inputs q k v g beta and the stored codes / aux / PW queue before the call), rows tiled to R.
Checks: o, codes, aux, qp, qps, qv, qvs after the call, bitwise. Bench: ms per call (one GDN layer) at R rows, both versions.
usage: python test19.py <first.pt> <out.json> [R=512] [NW=4]"""
import sys, json, time
import torch
import gdn98k as GK, gdn98u as GU

f, out = sys.argv[1], sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 512; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 4
D = torch.load(f, map_location='cuda')
q, k, v, g, beta, l2 = D['q'], D['k'], D['v'], D['g'], D['beta'], D['l2']; sb = D['store_before']
m0, _, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]; M = sb['qp'].shape[1]
rep = (R + m0 - 1) // m0
til = lambda t: t.repeat(rep, *([1] * (t.dim() - 1)))[:R].contiguous()
q, k, v, g, beta = (til(t) for t in (q, k, v, g, beta))
st0 = {n: til(t) for n, t in sb.items()}
meta, w, NB, NA = D['meta'], D['w'], D['NB'], D['NA']
qc = q.reshape(R * Hk, DK).contiguous(); kc = k.reshape(R * Hk, DK).contiguous(); vc = v.reshape(R * Hh, DV).contiguous()
gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous(); nbk = DV // 32
X = torch.empty(R * Hh, DK, DV, device='cuda'); ps = torch.zeros(R * Hh, nbk, DK, device='cuda')
qn = torch.zeros(R * Hh, M, DK, dtype=torch.uint8, device='cuda'); qns = torch.zeros(R * Hh, M, device='cuda')


def run(ver, d):
    o = torch.empty(R * Hh, DV, dtype=v.dtype, device='cuda'); qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    if ver == 'k':
        GK._p1[(R * Hh, nbk)](qc, kc, vc, gc, bc, o, meta, d['codes'], d['aux'], NB, NA, *qa, X, ps, qn, qns, o, o, o, DK ** -0.5,
                              H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CHECK=False, CB=32, num_warps=NW, enable_fp_fusion=False)
        GK._p2[(R * Hh, nbk)](kc, vc, bc, meta, w, d['codes'], d['aux'], NB, NA, *qa, X, ps, qn, qns,
                              H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, num_warps=NW, enable_fp_fusion=False)
    else:
        auxo = d['aux'].clone(); qv0 = d['qv'][:, 0].contiguous(); qvs0 = d['qvs'][:, 0].contiguous()
        GU._p1u[(R * Hh, nbk)](qc, kc, vc, gc, bc, o, meta, d['codes'], d['aux'], NB, NA, *qa, X, ps, qn, qns, o, o, o, DK ** -0.5,
                               H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CHECK=False, CB=32, WX=False, num_warps=NW, enable_fp_fusion=False)
        GU._p2u[(R * Hh, nbk)](kc, vc, bc, gc, auxo, qv0, qvs0, meta, w, d['codes'], d['aux'], NB, NA, *qa, X, ps, qn, qns,
                               H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, num_warps=NW, enable_fp_fusion=False)
    return o


res = dict(R=R, NW=NW, layer=D.get('layer'), M=M, H=Hh, eq={}, ms={})
dk = {n: t.clone() for n, t in st0.items()}; du = {n: t.clone() for n, t in st0.items()}
ok_, ou = run('k', dk), run('u', du)
for step in range(1, 4):                        # 3 chained steps (the second uses the first's codes / queue)
    if step > 1: ok_, ou = run('k', dk), run('u', du)
    res['eq'][f'step{step}_o'] = int((ok_.view(torch.int16) != ou.view(torch.int16)).sum())
    for n in dk: res['eq'][f'step{step}_{n}'] = int((dk[n].view(torch.uint8) != du[n].view(torch.uint8)).sum()) if dk[n].dtype != torch.uint8 else int((dk[n] != du[n]).sum())
res['values'] = {n: t.numel() for n, t in dk.items()}
for ver in ('k', 'u'):
    d = {n: t.clone() for n, t in st0.items()}
    for _ in range(3): run(ver, d)
    torch.cuda.synchronize(); n = 20; t0 = time.time()
    for _ in range(n): run(ver, d)
    torch.cuda.synchronize(); res['ms'][ver] = 1e3 * (time.time() - t0) / n
res['bitwise'] = all(x == 0 for x in res['eq'].values())
print(json.dumps(res), flush=True); json.dump(res, open(out, 'w'))
