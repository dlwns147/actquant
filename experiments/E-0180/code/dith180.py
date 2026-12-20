"""E-0180 forced replay (= E-0175 dith175.py structure, which is E-0170 dith170.py + arms): arms rtn, quad, weyl, weylsd with EXPLICIT dispatch (no default branch: an unknown arm raises).
  quad    d = dither_quad(t, psi)                        U -> D.enc_dec (subtractive)
  weyl    u = u_weyl(t, key)  (published phase, DM 5)    U -> D.s_uni(U, s, u)            (encode floor((y+3)/2 + u), plain decode s z)
  weylsd  u = u_weyl(t, key), d = u - 1/2 (DM 7)         D.enc_mode(7, U, s, d)           (SAME encode expression as weyl; reconstruction s clamp(z - 2d, -3, 3))
Checks recorded: 'idx_uneq_weylsd_vs_weyl' = count of stored-level (z) differences between enc_mode(7) and enc_mode(5) on the same U, s, u at every step (must be 0; the arms' state differs after step 0 but the check re-encodes the weylsd arm's own U with the weyl rule).
Phases are 32-bit integer (exact wrap-around), see dithlib170.py.  usage: python dith180.py cap.pt out.json [T=512] [layers=all]; env PLANF = plan (default HX1017)"""
import sys, os, json, time, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0169/p1'); sys.path.insert(0, '/SSD/actquant_rloop/E-0180/code')
import ref169base as RF
import dithlib170 as D
dev = 'cuda'; cap, out = sys.argv[1:3]; T = int(sys.argv[3]) if len(sys.argv) > 3 else 512
LAY = range(24) if len(sys.argv) <= 4 else [int(x) for x in sys.argv[4].split(',')]
CK = [63, 127, 255, 511]; ARMS = ['rtn', 'quad', 'weyl', 'weylsd']
C = torch.load(cap, map_location='cpu'); plan = torch.load(os.environ.get('PLANF', '/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'), map_location='cpu')['plan']
m = len(C['layers']); uneq = 0; idx_uneq = 0; idx_n = 0; t0 = time.time()
PH = {}
for j in LAY:
    b0 = torch.as_tensor(plan[j][0]).int(); ix = (b0 == 2).nonzero()[:, 0]
    if not len(ix): continue
    lay = [C['layers'][r][j] for r in range(m)]; HA = b0.numel(); H = len(ix); ixd = ix.to(dev)
    bits = b0[ix].to(dev); w = plan[j][1][ix].to(dev).float()
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2)[:, ixd].contiguous(); K, V = S0.shape[-2:]
    st = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    q, k, v = st('q'), st('k'), st('v')[:, :, ixd]; a, b = st('a').reshape(T, m, HA), st('b').reshape(T, m, HA)
    g = (-lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(a.float() + lay[0]['dt_bias'].to(dev).float()))[:, :, ixd]; be = b.float().sigmoid()[:, :, ixd]
    key = D.keys(j, ixd, K, V, dev); psi = D.psi32(key)
    O = {r: RF.fit_parts(S0, bits, w)[0] for r in ARMS}; Pq = torch.zeros(m, 8, H, K, device=dev); Vq = torch.zeros(m, 8, H, V, device=dev); Sx = S0.clone()
    acc = {r: {t: None for t in CK} for r in ARMS}; nrm = {}
    for t in range(T):
        kf = RF.norm_qk(q[t], k[t], K, HA)[1][:, ixd]; dec = g[t].exp(); bk = be[t][..., None] * kf; vf = v[t].float()
        Rr = [RF.enc8(RF._A(Pq[:, i], kf, be[t], dec))[0] for i in range(8)]
        W = Rr[0][..., None] * Vq[:, 0][..., None, :]
        uw = D.u_weyl(t, key)
        for r in ARMS:
            U = RF._A(O[r], kf, be[t], dec) + W; d0, rf, c, z0 = RF.fit_parts(U, bits, w); s = rf * c[:, :, None, :]
            if r == 'rtn':
                O[r] = d0
                if t % 64 == 0:
                    yy = (U / rf) / c[:, :, None, :]; zz = (2 * torch.floor(yy / 2) + 1).clamp(-3, 3); uneq += int(((rf * c[:, :, None, :]) * zz != d0).sum())
            elif r == 'quad': O[r] = D.enc_dec(U, s, D.dither_quad(t, psi))
            elif r == 'weyl': O[r] = D.s_uni(U, s, uw)
            elif r == 'weylsd':
                z7, O[r] = D.enc_mode(7, U, s, uw - 0.5)
                z5, _ = D.enc_mode(5, U, s, uw - 0.5); idx_uneq += int((z7 != z5).sum()); idx_n += z7.numel()
            else: raise ValueError(r)
        Pq = torch.stack(Rr[1:] + [RF.enc8(bk)[0]], 1); Vq = torch.cat([Vq[:, 1:], RF.enc8(vf)[0][:, None]], 1)
        Sx = RF._A(Sx, kf, be[t], dec) + bk[..., None] * vf[..., None, :]
        if t in CK:
            Q = torch.einsum('nmhk,nmhv->nhkv', Pq, Vq); nrm[t] = (Sx ** 2).sum((0, 2, 3)).cpu().tolist()
            for r in ARMS: acc[r][t] = ((O[r] + Q - Sx) ** 2).sum((0, 2, 3)).cpu().tolist()
    PH[j] = dict(heads=ixd.cpu().tolist(), norm={str(t): nrm[t] for t in CK}, err={r: {str(t): acc[r][t] for t in CK} for r in ARMS})
    print(j, H, {r: round(sum(acc[r][CK[-1]]), 1) for r in ARMS}, 'uneq', uneq, 'idx_uneq', idx_uneq, round(time.time() - t0), 's', flush=True)
    json.dump(dict(cap=cap, T=T, uneq=uneq, idx_uneq_weylsd_vs_weyl=idx_uneq, idx_n=idx_n, layers=PH), open(out, 'w'))
res = {}
for r in ARMS: res[r] = {str(t): sum(sum(PH[j]['err'][r][str(t)]) for j in PH) / sum(sum(PH[j]['norm'][str(t)]) for j in PH) for t in CK}
print(json.dumps({r: {t: round(x, 4) for t, x in v.items()} for r, v in res.items()}), 'idx_uneq', idx_uneq, 'of', idx_n)
