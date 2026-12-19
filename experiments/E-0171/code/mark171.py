"""E-0171: Markstein (y = RN(1/d); q0 = x*y; q = fma(fma(-q0, d, x), y, q0)) vs IEEE div_rn on random (x, d), d fp16-valued like the codec's row / column factors; counts mismatches"""
import torch, triton, triton.language as tl
@triton.jit
def k(X, D, O1, O2, O3, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i); d = tl.load(D + i)
    y = tl.div_rn(1.0, d); q0 = x * y
    tl.store(O1 + i, tl.div_rn(x, d)); tl.store(O2 + i, tl.fma(tl.fma(-q0, d, x), y, q0)); tl.store(O3 + i, q0)
n = 1 << 26; tot = 0; bad = 0; bad0 = 0
g = torch.Generator(device='cuda').manual_seed(1)
for rep in range(16):
    x = torch.randn(n, device='cuda', generator=g) * torch.exp(torch.randn(n, device='cuda', generator=g) * 3)
    d = (torch.rand(n, device='cuda', generator=g) * 0.2 + 1e-3).half().float()
    o1 = torch.empty_like(x); o2 = torch.empty_like(x); o3 = torch.empty_like(x)
    k[(n // 1024,)](x, d, o1, o2, o3, n, BLOCK=1024, enable_fp_fusion=False)
    tot += n; bad += int((o1.view(torch.int32) != o2.view(torch.int32)).sum()); bad0 += int((o1.view(torch.int32) != o3.view(torch.int32)).sum())
print('pairs', tot, 'markstein != ieee', bad, 'plain x*RN(1/d) != ieee', bad0)
