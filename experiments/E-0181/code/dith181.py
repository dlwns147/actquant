"""E-0170 p1 step 1: reference (torch) forced replay of the subtractive-dither codec, hash phases instead of the stored random psi.
Arms rtn (d = 0), quad, iid.  Phases are 32-bit integer (exact wrap-around), see dithlib170.py.
usage: python dith170.py cap.pt out.json [T=512] [layers=all]    (copy of work/dith1220/dith.py; per-head errors added)"""
import os, sys, json, time, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0169/p1'); sys.path.insert(0, '/SSD/actquant_rloop/E-0181/code')
import ref169base as RF
import dithlib170 as D
dev = 'cuda'; cap, out = sys.argv[1:3]; T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
LAY = range(24) if len(sys.argv) <= 4 else [int(x) for x in sys.argv[4].split(',')]
CK = [63, 127, 255, 511]; ARMS = os.environ.get('E181_ARMS', 'rtn,quad,r2,h1,l1,r2e').split(','); SEED = 170001
C = torch.load(cap, map_location='cpu'); plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']
m = len(C['layers']); uneq = 0; t0 = time.time()
PH = {}     # per layer: per arm per checkpoint: per-head [err2, norm2]
for j in LAY:
    b0 = torch.as_tensor(plan[j][0]).int(); ix = (b0 == 2).nonzero()[:, 0]
    if not len(ix): continue
    lay = [C['layers'][r][j] for r in range(m)]; HA = b0.numel(); H = len(ix); ixd = ix.to(dev)
    bits = b0[ix].to(dev); w = plan[j][1][ix].to(dev).float()
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2)[:, ixd].contiguous(); K, V = S0.shape[-2:]
    st = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    q, k, v = st('q'), st('k'), st('v')[:, :, ixd]; a, b = st('a').reshape(T, m, HA), st('b').reshape(T, m, HA)
    g = (-lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(a.float() + lay[0]['dt_bias'].to(dev).float()))[:, :, ixd]; be = b.float().sigmoid()[:, :, ixd]
    key = D.keys(j, ixd, K, V, dev)                                   # [H, K, V] int64
    psi = D.psi32(key)                                                # [H, K, V] uint32 values in int64
    ii = torch.arange(K, device=dev)[None, :, None]; jj_ = torch.arange(V, device=dev)[None, None, :]; blk = (j * 64 + ixd.long())[:, None, None]
    x = (key ^ 0xA5170001) & D.M32; x = x ^ (x >> 16); x = (x * 0x7FEB352D) & D.M32; x = x ^ (x >> 15)
    PSI = dict(quad=psi, r2=(blk * 0x9E3779B9 + ii * 0xC13FA9A9 + jj_ * 0x91E10DA5) & D.M32, h1=x, l1=(key * 0x9E3779B9 + 0xA5170001) & D.M32)
    O = {r: RF.fit_parts(S0, bits, w)[0] for r in ARMS}; Pq = torch.zeros(m, 8, H, K, device=dev); Vq = torch.zeros(m, 8, H, V, device=dev); Sx = S0.clone()
    acc = {r: {t: None for t in CK} for r in ARMS}; nrm = {}
    for t in range(T):
        kf = RF.norm_qk(q[t], k[t], K, HA)[1][:, ixd]; dec = g[t].exp(); bk = be[t][..., None] * kf; vf = v[t].float()
        Rr = [RF.enc8(RF._A(Pq[:, i], kf, be[t], dec))[0] for i in range(8)]
        W = Rr[0][..., None] * Vq[:, 0][..., None, :]
        for r in ARMS:
            U = RF._A(O[r], kf, be[t], dec) + W; d0, rf, c, z0 = RF.fit_parts(U, bits, w); s = rf * c[:, :, None, :]
            if r == 'rtn': O[r] = d0; d = None
            else:
                if r == 'r2e':      # variant E/F: 2 d = (P >> 9) 2^-22 - 1 (23 mantissa bits), y = (U * (1/rf)) * (1/c) (reciprocal products)
                    P = (((t * t * D.PHI32) & D.M32) + ((t * PSI['r2']) & D.M32)) & D.M32; d = (P >> 9).float() * (2.0 ** -23) - 0.5
                    y = torch.where(s != 0, (U * (1.0 / rf)) * (1.0 / c[:, :, None, :]), torch.zeros_like(U)); z = (2 * torch.floor((y + 2 * d) / 2) + 1).clamp(-3, 3)
                    O[r] = s * (z - 2 * d).clamp(-3, 3)
                else:
                    d = D.dither_quad(t, PSI[r])       # [H, K, V] (broadcast over items)
                    O[r] = D.enc_dec(U, s, d)
            if r == 'rtn' and t % 64 == 0:
                yy = (U / rf) / c[:, :, None, :]; zz = (2 * torch.floor(yy / 2) + 1).clamp(-3, 3); uneq += int(((rf * c[:, :, None, :]) * zz != d0).sum())
        Pq = torch.stack(Rr[1:] + [RF.enc8(bk)[0]], 1); Vq = torch.cat([Vq[:, 1:], RF.enc8(vf)[0][:, None]], 1)
        Sx = RF._A(Sx, kf, be[t], dec) + bk[..., None] * vf[..., None, :]
        if t in CK:
            Q = torch.einsum('nmhk,nmhv->nhkv', Pq, Vq); nrm[t] = (Sx ** 2).sum((0, 2, 3)).cpu().tolist()
            for r in ARMS: acc[r][t] = ((O[r] + Q - Sx) ** 2).sum((0, 2, 3)).cpu().tolist()
    PH[j] = dict(heads=ixd.cpu().tolist(), norm={str(t): nrm[t] for t in CK}, err={r: {str(t): acc[r][t] for t in CK} for r in ARMS})
    print(j, H, {r: round(sum(acc[r][CK[-1]]), 1) for r in ARMS}, 'uneq', uneq, round(time.time() - t0), 's', flush=True)
    json.dump(dict(cap=cap, T=T, uneq=uneq, layers=PH), open(out, 'w'))
res = {}
for r in ARMS: res[r] = {str(t): sum(sum(PH[j]['err'][r][str(t)]) for j in PH) / sum(sum(PH[j]['norm'][str(t)]) for j in PH) for t in CK}
print(json.dumps({r: {t: round(x, 4) for t, x in v.items()} for r, v in res.items()}))
