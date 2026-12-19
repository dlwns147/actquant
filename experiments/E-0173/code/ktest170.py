"""E-0170 step 2 (kernel level, real captured inputs): the engine's batched state kernel gdn126s.step on E-0159 captured q, k, v, a, b of 4 ZebraLogic traces (rows = items), plan DB7, from a zero state, T steps
(queue fill 0..8, rollovers; row 1 is reset at step T//2 = a slot change: new state, new count).  usage: ktest170.py cap.pt plan.pt out.json layers T [dm] [mode]
mode check: per step the dither-aware oracle d170.oracle (stage check exact; full check vs the reference fit; decode-path check vs the torch decode of the previous state) ; mode dump: sha256 of every step's outputs (bit-identity of two trees).
Per-row encode counts start at T0 + 37 r (a non-trivial per-row phase); seeds 170001 + r."""
import os, sys, json, hashlib, torch
cap, plan_f, out, lays, T = sys.argv[1:6]; DM = int(sys.argv[6]) if len(sys.argv) > 6 else 0; MODE = sys.argv[7] if len(sys.argv) > 7 else 'check'; T = int(T)
os.environ['E170_DM'] = str(DM); os.environ['E170_TEST'] = '1'
import gdn126s as GS, gdn126 as G0, state98f as SF, packed98 as P, d170
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); plan = torch.load(plan_f, map_location='cpu')['plan']
m = len(C['layers']); LAY = [int(x) for x in lays.split(',')]; HS = hashlib.sha256(); res = {}
assert P.MF == m, (P.MF, m)
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto)
for j in LAY:
    bits = torch.as_tensor(plan[j][0]).int(); w = plan[j][1].float(); L = G0.Lay(bits, w, dev); lay = [C['layers'][r][j] for r in range(m)]; Hh = bits.numel()
    st = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    q, k, v = st('q'), st('k'), st('v'); Hk = q.shape[2]; K = V = 128
    a, b = st('a').reshape(T, m, Hh), st('b').reshape(T, m, Hh)
    g = (-lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(a.float() + lay[0]['dt_bias'].to(dev).float())); be = b.float().sigmoid()
    d = dict(codes=torch.zeros(m, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(m, L.NA, dtype=torch.float16, device=dev), qp=torch.zeros(m, 8, Hh, K, dtype=torch.uint8, device=dev),
             qps=torch.zeros(m, 8, Hh, device=dev), qv=torch.zeros(m, 8, Hh, V, dtype=torch.uint8, device=dev), qvs=torch.zeros(m, 8, Hh, device=dev))
    SS = torch.zeros(m, Hh, K, V, device=dev); TT = torch.tensor([100 + 37 * r for r in range(m)], dtype=torch.int32, device=dev); SB = torch.tensor([170001 + r for r in range(m)], dtype=torch.int32, device=dev)
    d170.SB = SB
    for t in range(T):
        if t == T // 2:                                   # slot change: row 1 gets a new (empty) state and a new count
            for n in d: d[n][1] = 0
            TT[1] = 7; SB[1] = 170999
        qc = q[t].reshape(m * Hk, K).contiguous(); kc = k[t].reshape(m * Hk, K).contiguous(); vc = v[t].reshape(m * Hh, V).contiguous(); gc = g[t].reshape(-1).contiguous(); bc = be[t].reshape(-1).contiguous()
        o = torch.empty(m * Hh, V, dtype=v.dtype, device=dev); d0 = {n: x.clone() for n, x in d.items()}
        d170.LAST[j] = TT.clone(); kw = dict(dm=DM, tt=TT, sb=SB, ly=j) if DM else {}
        GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, 1, m, Hh, Hk, K, V, SF.M_PW, NW=4, chk=(MODE == 'check'), per=PER, **kw)
        if DM: TT += 1
        if MODE == 'check': d170.oracle(None, j, L, d, d0, SS, torch.arange(m, device=dev), m, Hh, kc, vc, gc, bc, 1, Hk)
        if MODE == 'dump':
            torch.cuda.synchronize()
            for x in [o] + [d[n] for n in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')]: HS.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    print(j, 'done', {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in d170.ORD.items()}, flush=True)
res = dict(dm=DM, mode=MODE, layers=LAY, T=T, ord=d170.ORD, hash=HS.hexdigest())
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res))
