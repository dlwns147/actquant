"""E-0181 semantic check of the R2 variant kernel (probe copy PR2H: CHK 2 stores the decoded x, CHK 1 the O' tile) against the torch formulas of the codec, MIXED per-row encode counters (including 0, 1, large and near 2^32 wrap).
decode: x == s clamp(z - 2 d(tp)) bitwise; encode: codes_out == level(O' / s, d(te)) with the stored rf, c (count of mismatching codes, boundary cases possible because the kernel divides by reciprocal products).
usage: chk181.py MODULE LAYER"""
import os, sys, json, torch, importlib.util
N = 64; os.environ['E93_MF'] = str(N)
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
A = load('gs_a', sys.argv[1]); LYR = int(sys.argv[2])
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PA = A.per_from(auto)
g = torch.Generator(device=dev).manual_seed(11); j = LYR
bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
d0 = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
          qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
          qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
inp = dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
           gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev))
special = [0, 1, 2, 3, 127, 128, 1000, 65535, 65536, 2**20 + 3, 2**31 - 1, 2**31 + 5, 2**32 - 2, 2**32 - 1]     # encode counts of the first rows (uint32 wrap)
te = torch.tensor([special[r] if r < len(special) else (r * 7919 + 13) % (2**31) for r in range(N)], dtype=torch.int64)
TT = (te.to(torch.int64) & 0xFFFFFFFF).to(torch.int64); TT32 = TT.clone(); TT32[TT32 >= 2**31] -= 2**32; TT32 = TT32.to(torch.int32).to(dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
def run(chk):
    d = {k: v.clone() for k, v in d0.items()}; X = torch.zeros(N, Hh, K, V, device=dev); o = inp['o'].clone()
    A.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], o, L, d, X, [(c, hl) for c, hl in L.xcls if c == 2], 1, N, Hh, Hk, K, V, M, NW=4, per=PA, chk=chk, dm=1, tt=TT32.clone(), sb=SB, ly=j)
    return d, X
M32 = 0xFFFFFFFF
def d_of(t, blk, dev):      # t [N] int64, blk [H] -> d [N,H,K,V] float32 (R2 lattice, 23-bit)
    i = torch.arange(K, device=dev).view(1, 1, K, 1); jj = torch.arange(V, device=dev).view(1, 1, 1, V)
    psi = (blk.view(1, -1, 1, 1) * 0x9E3779B9 + i * 0xC13FA9A9 + jj * 0x91E10DA5) & M32
    tt = t.to(dev).view(-1, 1, 1, 1)
    P = (((tt * tt) & M32) * 0x9E3779B9 & M32) + ((tt * psi) & M32); P = P & M32
    return (P >> 9).float() * (2.0 ** -23) - 0.5
ix = (bits == 2).nonzero()[:, 0].tolist(); blk = torch.tensor([j * 64 + h for h in ix], device=dev, dtype=torch.int64)
meta = L.meta.cpu().reshape(-1)
def unpack(d, hs):
    out = torch.empty(N, len(hs), K, V, dtype=torch.int64); au_rr = torch.empty(N, len(hs), K, V); au_c = torch.empty(N, len(hs), V)
    codes = d['codes'].cpu(); aux = d['aux'].cpu().float()
    for n_, h in enumerate(hs):
        co = int(meta[h * 4 + 1]); ao = int(meta[h * 4 + 2])
        by = codes[:, co:co + K * V // 4].reshape(N, K, V // 4).to(torch.int64)
        out[:, n_] = ((by[:, :, :, None] >> (torch.arange(4) * 2)[None, None, None, :]) & 3).reshape(N, K, V)
        au_rr[:, n_] = aux[:, ao:ao + K * V // 32].reshape(N, K, V // 32).repeat_interleave(32, dim=2); au_c[:, n_] = aux[:, ao + K * V // 32:ao + K * V // 32 + V]
    return out, au_rr, au_c
# decode check
dB, X2 = run(2)
code, rr, cc = unpack(d0, ix); code = code.to(dev).float(); s = (rr.to(dev) * cc.to(dev)[:, :, None, :])
d_prev = d_of((TT - 1) & M32, blk, dev); z = code * 2 - 3
xr = (rr.to(dev) * cc.to(dev)[:, :, None, :]) * (z - 2 * d_prev).clamp(-3, 3)
xk = X2[:, ix]
print('decode: values', xr.numel(), 'bitwise unequal', int((xr.view(torch.int32) != xk.view(torch.int32)).sum()), 'max abs diff', float((xr - xk).abs().max()))
# encode check
dC, X1 = run(1)
om = X1[:, ix]; code2, rr2, cc2 = unpack(dC, ix); s2 = rr2.to(dev) * cc2.to(dev)[:, :, None, :]
d_e = d_of(TT & M32, blk, dev); y = torch.where(s2 != 0, om / s2, torch.zeros_like(om)); zz = (2 * torch.floor((y + 2 * d_e) / 2) + 1).clamp(-3, 3); exp_code = ((zz + 3) * 0.5).long()
bad = (exp_code != code2.to(dev)); print('encode: codes', exp_code.numel(), 'mismatch', int(bad.sum()), 'zero-step elements', int((s2 == 0).sum()))
if bad.any():
    yy = (y + 2 * d_e)[bad]; print('  mismatching elements: |frac distance of (y+2d)/2 to an integer| max', float(((yy / 2) - torch.round(yy / 2)).abs().max()), 'min', float(((yy / 2) - torch.round(yy / 2)).abs().min()))
