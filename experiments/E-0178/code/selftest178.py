"""E-0178 quad-codec self-test: rep178's per-write arithmetic vs an independent per-head oracle built from E-0169's ref169base (dith170.py loop: RF._A, RF.enc8, RF.fit_parts + dithlib170.enc_dec),
width 2 on all 32 heads of one layer, same captured inputs, write counts 1.. (prompt-end encode = count 0). Compares the dithered state at writes 1, 64, 127 with rep178 --selftest --steps 127 (selftest_L{j}_t{k}.pt).
usage: selftest178.py CAPDIR REPOUT LAYER TRACE"""
import sys, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0169/p1'); sys.path.insert(0, '/SSD/actquant_rloop/E-0170/code')
import ref169base as RF, dithlib170 as D
capdir, rout, j, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); dev = 'cuda'; HD = 32; KD = 128; NIN = 16; T = NIN + 127
RF.norm_qk = lambda q, k_, K, H: (q.float() * K ** -0.5, k_.float())
C = torch.load(f'{capdir}/t{k}_L{j}.pt', map_location='cpu', weights_only=False)
plan = torch.load('/SSD/actquant_rloop/E-0172/plans/DB7.pt', map_location='cpu', weights_only=False)['plan']; w = plan[sorted(plan)[j]][1].float().to(dev)
bits = torch.full((HD,), 2, dtype=torch.int32, device=dev)
q, kk, v, g, be = [C[n][:T].to(dev) for n in ('q', 'k', 'v', 'g', 'beta')]; S0 = C['S0'].to(dev)[None].transpose(-1, -2).contiguous()
psi = D.psi32(D.keys(j, torch.arange(HD), KD, KD, dev))
d0, rf0, c0, _ = RF.fit_parts(S0, bits, w); O = D.enc_dec(S0, rf0 * c0[:, :, None, :], D.dither_quad(0, psi))
Pq = torch.zeros(1, 8, HD, KD, device=dev); Vq = torch.zeros(1, 8, HD, KD, device=dev); got = {}
for t in range(NIN, T):
    wc = t - NIN + 1; kf = kk[t].repeat_interleave(2, 0)[None].float(); qf = q[t]; dec = g[t][None].exp(); bt = be[t][None]; bk = bt[..., None] * kf; vf = v[t][None].float()
    Rr = [RF.enc8(RF._A(Pq[:, i], kf, bt, dec))[0] for i in range(8)]
    U = RF._A(O, kf, bt, dec) + Rr[0][..., None] * Vq[:, 0][..., None, :]
    d_, rf, c, _ = RF.fit_parts(U, bits, w); O = D.enc_dec(U, rf * c[:, :, None, :], D.dither_quad(wc, psi))
    Pq = torch.stack(Rr[1:] + [RF.enc8(bk)[0]], 1); Vq = torch.cat([Vq[:, 1:], RF.enc8(vf)[0][:, None]], 1)
    if wc in (1, 64, 127): got[wc] = O.clone()
ref = torch.load(f'{rout}/selftest_L{j}_t{k}.pt', map_location='cpu'); ok = True
for wc in (1, 64, 127):
    dmax = float((ref[wc]['O2'].to(dev) - got[wc]).abs().max()); ne = int((ref[wc]['O2'].to(dev) != got[wc]).sum()); print(f'write {wc}: max|rep178 - oracle| {dmax:.3e}, unequal elements {ne}'); ok &= (ne == 0)
print('SELFTEST', 'PASS (bit-equal)' if ok else 'FAIL')
