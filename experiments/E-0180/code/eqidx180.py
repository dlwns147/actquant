"""E-0180 check: encoded-index (stored codes) and aux equality of DM 7 (weylsd) vs DM 5 (published Weyl) on IDENTICAL inputs, kernel level, E-0159 captured q, k, v, a, b of 4 traces (rows), plan DB7.
Identical inputs hold where the stored state read by the step is identical in both arms: (a) step 0 (zero state, zero queue, per-row counts 100 + 37 r), (b) the step after the slot change of row 1 (state + queue of row 1 zeroed in both arms, count reset to 7).
At both points the kernel's O' tile is the same in both arms, so every stored code (and aux, queue arrays, o) must be bit-identical: counts 'unequal' must be 0.  Later steps differ in the decoded state by construction (DM 7 subtracts);
for those the DM 7 stage check of ktest170 (torch DM 5 encode z_uni of the kernel's own tile == stored codes) applies.
usage: eqidx180.py cap.pt plan.pt out.json layers T"""
import os, sys, json, torch
cap, plan_f, out, lays, T = sys.argv[1:6]; T = int(T)
import gdn126s as GS, gdn126 as G0, state98f as SF, packed98 as P
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); plan = torch.load(plan_f, map_location='cpu')['plan']
m = len(C['layers']); LAY = [int(x) for x in lays.split(',')]; assert P.MF == m, (P.MF, m)
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto); res = dict(points={}, layers=LAY)
NAMES = ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')
for j in LAY:
    bits = torch.as_tensor(plan[j][0]).int(); w = plan[j][1].float(); L = G0.Lay(bits, w, dev); lay = [C['layers'][r][j] for r in range(m)]; Hh = bits.numel()
    st = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    q, k, v = st('q'), st('k'), st('v'); Hk = q.shape[2]; K = V = 128
    a, b = st('a').reshape(T, m, Hh), st('b').reshape(T, m, Hh)
    g = (-lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(a.float() + lay[0]['dt_bias'].to(dev).float())); be = b.float().sigmoid()
    mk = lambda: dict(codes=torch.zeros(m, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(m, L.NA, dtype=torch.float16, device=dev), qp=torch.zeros(m, 8, Hh, K, dtype=torch.uint8, device=dev),
                      qps=torch.zeros(m, 8, Hh, device=dev), qv=torch.zeros(m, 8, Hh, V, dtype=torch.uint8, device=dev), qvs=torch.zeros(m, 8, Hh, device=dev))
    A = {dm: dict(d=mk(), SS=torch.zeros(m, Hh, K, V, device=dev), TT=torch.tensor([100 + 37 * r for r in range(m)], dtype=torch.int32, device=dev), SB=torch.zeros(m, dtype=torch.int32, device=dev)) for dm in (5, 7)}
    for t in range(T):
        if t == T // 2:
            for dm in A:
                for n in A[dm]['d']: A[dm]['d'][n][1] = 0
                A[dm]['TT'][1] = 7
        qc = q[t].reshape(m * Hk, K).contiguous(); kc = k[t].reshape(m * Hk, K).contiguous(); vc = v[t].reshape(m * Hh, V).contiguous(); gc = g[t].reshape(-1).contiguous(); bc = be[t].reshape(-1).contiguous()
        O = {}
        for dm in (5, 7):
            o = torch.empty(m * Hh, V, dtype=v.dtype, device=dev); X = A[dm]
            GS.step(qc, kc, vc, gc, bc, o, L, X['d'], X['SS'], L.xcls, 1, m, Hh, Hk, K, V, SF.M_PW, NW=4, chk=False, per=PER, dm=dm, tt=X['TT'], sb=X['SB'], ly=j)
            X['TT'] += 1; O[dm] = o
        if t in (0, T // 2):
            rows = list(range(m)) if t == 0 else [1]; key = f'L{j}_t{t}'; nv = 0; ne = 0; per_name = {}
            for n in NAMES:
                x5, x7 = A[5]['d'][n][rows], A[7]['d'][n][rows]; e = int((x5.contiguous().view(torch.uint8) != x7.contiguous().view(torch.uint8)).sum()); per_name[n] = e; ne += e; nv += x5.numel()
            o5 = O[5].view(m, Hh, V)[rows]; o7 = O[7].view(m, Hh, V)[rows]; eo = int((o5 != o7).sum())
            res['points'][key] = dict(rows=rows, values=nv, unequal=ne, by_array=per_name, o_unequal=eo, codes_values=int(A[5]['d']['codes'][rows].numel()))
    print(j, {k_: v_['unequal'] for k_, v_ in res['points'].items() if k_.startswith(f'L{j}_')}, flush=True)
res['total_unequal'] = sum(v['unequal'] for v in res['points'].values()); res['total_o_unequal'] = sum(v['o_unequal'] for v in res['points'].values()); res['total_values'] = sum(v['values'] for v in res['points'].values())
json.dump(res, open(out, 'w'), indent=1); print('EQIDX total unequal', res['total_unequal'], 'o unequal', res['total_o_unequal'], 'of', res['total_values'])
