"""E-0173: CPU self-test of the SR-q / B2 reference codecs (idempotence on levels, unbiasedness, saturation exactness)."""
import torch, sys
sys.path.insert(0, '/SSD/actquant_rloop/E-0173/code')
import dithlib170 as D
g = torch.Generator().manual_seed(0)
s = torch.rand(1, 1, 64, 64, generator=g) + .5
psi = D.H(torch.randint(0, 2**31, (64, 64), generator=g))
lv = torch.tensor([-3., -1, 1, 3])[torch.randint(0, 4, (1, 1, 64, 64), generator=g)]
for t in (0, 1, 5, 77): assert torch.equal(D.enc_dec_srq(lv * s, s, D.u_quad(t, psi)), lv * s), t
U = (torch.rand(1, 1, 64, 64, generator=g) * 6 - 3) * s
m = sum(D.enc_dec_srq(U, s, D.u_quad(t, psi)) for t in range(1, 2001)) / 2000
print('srq mean |bias|/s over 2000 t:', ((m - U) / s).abs().mean().item())
print('b2 level at y=-3 / +3:', D.enc_dec_b2(torch.full((1, 1, 64, 64), -3.) * s, s, D.dither_quad(5, psi)).div(s).unique().tolist(), D.enc_dec_b2(torch.full((1, 1, 64, 64), 3.) * s, s, D.dither_quad(5, psi)).div(s).unique().tolist())
print('quad level at y=-3:', D.enc_dec(torch.full((1, 1, 64, 64), -3.) * s, s, D.dither_quad(5, psi)).div(s).mean().item())
print('SELFTEST OK')
