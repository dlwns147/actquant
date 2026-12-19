import sys, json, time, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0169/p1')
import ref169base as RF
dev = 'cuda'; cap, out = sys.argv[1:3]; T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
LAY = range(24) if len(sys.argv) <= 4 else [int(x) for x in sys.argv[4].split(',')]
CK = [63, 127, 255, 511]; ARMS = ['rtn', 'fixed', 'weyl', 'iid', 'quad']; PHI = (5 ** .5 - 1) / 2
C = torch.load(cap, map_location='cpu'); plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']
m = len(C['layers']); res = {a: {str(t): [0., 0., 0., 0.] for t in CK} for a in ARMS}; uneq = 0; t0 = time.time()
for j in LAY:
    b0 = torch.as_tensor(plan[j][0]).int(); ix = (b0 == 2).nonzero()[:, 0]                  # width-2 heads only: heads are independent given the forced inputs
    if not len(ix): continue
    lay = [C['layers'][r][j] for r in range(m)]; HA = b0.numel(); H = len(ix); ixd = ix.to(dev)
    bits = b0[ix].to(dev); w = plan[j][1][ix].to(dev).float()
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2)[:, ixd].contiguous(); K, V = S0.shape[-2:]
    st = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    q, k, v = st('q'), st('k'), st('v')[:, :, ixd]; a, b = st('a').reshape(T, m, HA), st('b').reshape(T, m, HA)
    g = (-lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(a.float() + lay[0]['dt_bias'].to(dev).float()))[:, :, ixd]; be = b.float().sigmoid()[:, :, ixd]
    gen = torch.Generator(device=dev).manual_seed(1220 + j); psi = torch.rand(1, H, K, V, device=dev, generator=gen)
    O = {r: RF.fit_parts(S0, bits, w)[0] for r in ARMS}; Pq = torch.zeros(m, 8, H, K, device=dev); Vq = torch.zeros(m, 8, H, V, device=dev); Sx = S0.clone()
    for t in range(T):
        kf = RF.norm_qk(q[t], k[t], K, HA)[1][:, ixd]; dec = g[t].exp(); bk = be[t][..., None] * kf; vf = v[t].float()
        Rr = [RF.enc8(RF._A(Pq[:, i], kf, be[t], dec))[0] for i in range(8)]
        W = Rr[0][..., None] * Vq[:, 0][..., None, :]
        step = {}
        for r in ARMS:
            U = RF._A(O[r], kf, be[t], dec) + W; d0, rf, c, z0 = RF.fit_parts(U, bits, w); s = rf * c[:, :, None, :]
            if r == 'rtn': d = None
            elif r == 'fixed': d = psi - .5
            elif r == 'weyl': d = (t * PHI + psi) % 1 - .5
            elif r == 'iid': d = torch.rand(U.shape, device=dev, generator=gen) - .5
            else: d = ((t * t * PHI) % 1 + t * psi) % 1 - .5
            y = torch.where(s != 0, U / s, torch.zeros_like(U))
            if d is None: O[r] = d0
            else:
                z = (2 * torch.floor((y + 2 * d) / 2) + 1).clamp(-3, 3); O[r] = s * (z - 2 * d).clamp(-3, 3)
            if r == 'rtn' and t % 64 == 0:                                                     # own path with d = 0 against the fit
                yy = (U / rf) / c[:, :, None, :]; z = (2 * torch.floor(yy / 2) + 1).clamp(-3, 3); uneq += int(((rf * c[:, :, None, :]) * z != d0).sum())
            step[r] = s
        Pq = torch.stack(Rr[1:] + [RF.enc8(bk)[0]], 1); Vq = torch.cat([Vq[:, 1:], RF.enc8(vf)[0][:, None]], 1)
        Sx = RF._A(Sx, kf, be[t], dec) + bk[..., None] * vf[..., None, :]
        if t in CK:
            Q = torch.einsum('nmhk,nmhv->nhkv', Pq, Vq); n = float((Sx ** 2).sum())
            for r in ARMS:
                e = O[r] + Q - Sx; x = res[r][str(t)]; x[0] += float((e ** 2).sum()); x[1] += n; x[2] += float((e / (2 * step[r]).clamp_min(1e-12)).clamp(-100, 100).sum()); x[3] += e.numel()
    print(j, H, {r: round(res[r][str(CK[-1] if T > 511 else 63)][0], 1) for r in ARMS}, 'uneq', uneq, round(time.time() - t0), 's', flush=True)
    R = {r: {t: dict(rel=x[0] / max(x[1], 1e-30), signed=x[2] / max(x[3], 1)) for t, x in res[r].items()} for r in ARMS}
    json.dump(dict(cap=cap, T=T, uneq=uneq, res=R), open(out, 'w'), indent=1)
for r in ARMS: print(r, {t: (round(x['rel'], 4), round(x['signed'], 4)) for t, x in R[r].items()})
