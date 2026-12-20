"""E-0170 step 2a: the Triton phase functions (gdn126s._dith) equal dithlib170 (torch int64 wrap-around) bit for bit."""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, '/SSD/actquant_rloop/E-0180/eng/code/w3'); sys.path.insert(0, '/SSD/actquant_rloop/E-0180/code')
import gdn126s as G, dithlib170 as D

@triton.jit
def kern(OUT, DM: tl.constexpr, P, K: tl.constexpr, V: tl.constexpr):
    t = tl.load(P); seedv = tl.load(P + 1); kbase = tl.load(P + 2)
    kk = tl.arange(0, K); cc = tl.arange(0, V)
    key = ((kbase.to(tl.uint32) + kk.to(tl.uint32)[:, None]) * 128 + cc[None, :]).to(tl.uint32)
    d = G._dith(DM, t.to(tl.uint32), seedv.to(tl.uint32), key)
    tl.store(OUT + kk[:, None] * V + cc[None, :], d)

dev = 'cuda'; bad = 0; n = 0
for DM in (1, 2, 5, 6, 7):
    for (t, layer, head, seed) in [(0, 0, 0, 5), (1, 3, 5, 170001), (2, 23, 63, 7), (511, 11, 17, 2 ** 31 + 5), (2099, 5, 40, 162001), (16500, 23, 63, 4294967295), (17000, 7, 1, 0)]:
        out = torch.empty(128, 128, device=dev)
        Pp = torch.tensor([t, seed - (2**32 if seed >= 2**31 else 0), (layer * 64 + head) * 128], dtype=torch.int32, device=dev); kern[(1,)](out, DM, Pp, K=128, V=128)
        key = D.keys(layer, torch.tensor([head]), 128, 128, dev)[0]
        ref = D.to_d(D.H(key ^ D.H(torch.tensor(seed & 0xFFFFFFFF, dtype=torch.int64, device=dev) ^ D.H(torch.tensor(t + 0x1234567, dtype=torch.int64, device=dev))))) if DM in (2, 6) else (D.u_weyl(t, key) - 0.5 if DM in (5, 7) else D.dither_quad(t, D.psi32(key)))
        ne = int((out != ref).sum()); bad += ne; n += 1
        print(DM, t, layer, head, seed, 'unequal', ne, 'min', float(out.min()), 'max', float(out.max()))
print('TOTAL unequal values', bad, 'in', n, 'cases of 16384')
