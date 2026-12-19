import torch, triton, triton.language as tl, subprocess
@triton.jit
def k(A, B, C, O, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i); b = tl.load(B + i); c = tl.load(C + i)
    tl.store(O + i, a * b + c)
n = 1 << 24; g = torch.Generator(device='cuda').manual_seed(0)
a, b, c = [torch.randn(n, device='cuda', generator=g) for _ in range(3)]
for fus in (False, True):
    o = torch.empty_like(a); r = k[(n // 1024,)](a, b, c, o, n, BLOCK=1024, enable_fp_fusion=fus)
    ref = (a * b) + c
    open('/tmp/k.cubin', 'wb').write(r.asm['cubin'])
    sass = subprocess.run(['cuobjdump', '-sass', '/tmp/k.cubin'], capture_output=True, text=True).stdout
    print('fusion', fus, 'FFMA', sass.count('FFMA'), 'FMUL', sass.count('FMUL'), 'FADD', sass.count('FADD'), 'differ from separate rounding', int((o != ref).sum()), flush=True)
