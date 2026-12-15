"""equivalence: fqr134._rd (vector form on dense buffer) vs torch reduced recurrence C-form (step0_kernel.ref)."""
import sys, os, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fqr134, step0_kernel as sk
dev = 'cuda'; torch.manual_seed(1); H, HK, K, V, NS, N = 32, 16, 128, 128, 40, 24
for R in (44,):
    U = torch.linalg.qr(torch.randn(H, K, R, device=dev))[0].contiguous(); C = torch.randn(NS, H, R, V, device=dev) * 0.1
    fqr134.S['U'] = {0: U}; ssm = torch.einsum('hkr,nhrv->nhvk', U, C).contiguous()      # vLLM layout [NS, H, V, K]
    idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
    q = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); k = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); v = torch.randn(N, H, V, device=dev, dtype=torch.bfloat16)
    a = torch.randn(N, H, device=dev, dtype=torch.bfloat16); b = torch.randn(N, H, device=dev, dtype=torch.bfloat16); A_log = torch.randn(H, device=dev) * 0.3; dtb = torch.randn(H, device=dev) * 0.3
    g = (-A_log.exp() * torch.nn.functional.softplus(a.float() + dtb)); beta = b.float().sigmoid()
    o_ref, C_ref = sk.ref(C, idx, U, q, k, v, g, beta)
    ss = ssm.clone(); o = fqr134.rdecode(ss, idx, 0, A_log, a, b, dtb, q, k, v)
    S_ref = torch.einsum('hkr,nhrv->nhvk', U, C_ref)
    print('R', R, 'out rel', ((o[0].float() - o_ref).norm() / o_ref.norm()).item(), 'state rel', ((ss[1:N + 1] - S_ref).norm() / S_ref.norm()).item(),
          'untouched', bool(torch.equal(ss[0], ssm[0]) and torch.equal(ss[N + 1:], ssm[N + 1:])))
    # span drift after 200 steps
    for _ in range(200): fqr134.rdecode(ss, idx, 0, A_log, a, b, dtb, q, k, v)
    x = ss[1:N + 1]; pr = torch.einsum('hkr,nhvk->nhvr', U, x); back = torch.einsum('hkr,nhvr->nhvk', U, pr)
    print('out-of-span rel after 200 steps', ((x - back).norm() / x.norm()).item())
    import time; torch.cuda.synchronize(); t = time.time()
    N2 = 128; idx2 = torch.arange(1, N2 + 1, device=dev, dtype=torch.int32); ssm2 = torch.randn(N2 + 1, H, V, K, device=dev) * 0.05
    q2 = torch.randn(N2, HK, K, device=dev, dtype=torch.bfloat16); k2 = torch.randn(N2, HK, K, device=dev, dtype=torch.bfloat16); v2 = torch.randn(N2, H, V, device=dev, dtype=torch.bfloat16)
    a2 = torch.randn(N2, H, device=dev, dtype=torch.bfloat16); b2 = torch.randn(N2, H, device=dev, dtype=torch.bfloat16)
    ms = sk.timeit(lambda: fqr134.rdecode(ssm2, idx2, 0, A_log, a2, b2, dtb, q2, k2, v2)); print('emulation kernel ms/layer N=128', ms, 'x24 =', ms * 24)
