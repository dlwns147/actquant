"""E-0164: the 128-entry tile excursion (DP579, layer 14, t=1088, item 3, head 28, 3-bit): is it one R_0 fp8 byte at a rounding boundary?"""
import sys, torch
U = 2.0 ** -24
d = torch.load(sys.argv[1]); K = 128
tile, Om, P = d['tile'], d['Om_ref'], d['P']; M = P.shape[0]
diff = (tile - Om).abs(); rows = (diff > 0).any(1).nonzero()[:, 0].tolist()
print('rows where packed tile != reference tile:', len(rows), rows[:12], 'columns differing in those rows:', [int((diff[i] > 0).sum()) for i in rows[:8]])
i = int(diff.sum(1).argmax()); print('worst row', i, 'max |tile-Om|', float(diff[i].max()))
k = d['kraw'].double(); kn = k / torch.sqrt((k * k).sum() + 1e-6); beta = d['beta'].double(); a = d['g'].double().exp(); bk = beta * kn
P64 = P.double(); dot = (P64 * kn[None, :]).sum(1, keepdim=True)
Ap64 = a * (P64 - bk[None, :] * dot)
terms = a * (P64.abs() + bk[None, :].abs() * (P64.abs() * kn.abs()[None, :]).sum(1, keepdim=True))
s_ref = float(d['Rs_ref'][0]) if d['Rs_ref'].dim() else float(d['Rs_ref'])
print('s_ref (slot 0)', s_ref, 'amax/448 (float64 Ap64)', float(Ap64[0].abs().max()) / 448)
t = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double(); t = torch.unique(t[torch.isfinite(t) & (t >= 0)]); mids = (t[1:] + t[:-1]) / 2
y = float(Ap64[0, i]) / s_ref; ay = abs(y)
j = int(torch.searchsorted(mids, torch.tensor(ay)).clamp(1, len(mids) - 1)); dist = min(abs(ay - float(mids[j - 1])), abs(ay - float(mids[j])))
print('y64 = Ap64[0,i]/s_ref =', y, ' nearest e4m3 midpoint distance (relative, units of u):', dist / ay / U)
bnd = (127 + 3) * U * float(terms[0, i]) / abs(float(Ap64[0, i]))
print('rigorous bound of an fp32 evaluation, relative to |Ap_i| (units of u):', bnd / U)
print('reference value R_ref[0,i]', float(d['R_ref'][0, i]) if d['R_ref'].dim() > 1 else float(d['R_ref'][i]), ' byte', int(d['Rbyte_ref'][0, i] if d['Rbyte_ref'].dim() > 1 else d['Rbyte_ref'][i]))
Rr = d['R_ref'][0] if d['R_ref'].dim() > 1 else d['R_ref']
# packed R_0[i] recovered from the packed tile: tile = a(O - bk (k.O)) + R0 v0^T ; reference Om = same with R_ref; difference = (R0pk - R_ref) v0
v0 = d['V'][0]; c = int(v0.abs().argmax()); dR = float(tile[i, c] - Om[i, c]) / float(v0[c])
print('packed R_0[i] - reference R_0[i] =', dR, ' (one e4m3 step at s_ref is about', s_ref * float(2 ** (torch.floor(torch.log2(torch.tensor(abs(float(Rr[i])) / s_ref))) - 3)), ')')
for nw in (2, 4):
    pr = d['probe'][nw]
    print('probe nw', nw, ': byte slot0 row i', int(pr['byte'][0, i]), 'Ap', float(pr['Ap'][0, i]), 'scale', float(pr['s'][0]), ' |Ap_probe - Ap64|/|Ap64| (u):', abs(float(pr['Ap'][0, i]) - float(Ap64[0, i])) / abs(float(Ap64[0, i])) / U)
