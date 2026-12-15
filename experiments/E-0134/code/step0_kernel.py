"""E-0134 p1 step 0b: fixed-basis rank-r GDN decode kernel (one launch per layer, program = (row, head)): correctness vs torch reference, decode step time vs
the dense fused kernels of E-0132 (fq125._fdec: fp32 dense = all-32 plan, and the S30 plan), and measured state bytes (torch.cuda allocations).
Step: g,beta as vLLM; q,k l2-normed (eps 1e-6), q * K^-0.5; p = U^T k, z = U^T q; C <- a C; kv = C^T p; C += p ((v - kv) beta)^T; o = C^T z (bf16)."""
import os, sys, json, time
import torch, triton, triton.language as tl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

@triton.jit
def _rdec(C, c_n, c_h, IDX, U, u_h, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, scale,
          H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, RB: tl.constexpr):
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); ok = slot > 0
    kk = tl.arange(0, K); vv = tl.arange(0, V); rr = tl.arange(0, RB); rm = rr < R
    hk = h // REP
    q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6)); q = q * scale
    a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
    vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
    Um = tl.load(U + h * u_h + kk[:, None] * R + rr[None, :], mask=rm[None, :], other=0.0)          # [K, RB]
    p = tl.sum(Um * k[:, None], 0); z = tl.sum(Um * q[:, None], 0)                                   # [RB]
    base = tl.where(ok, slot, 0) * c_n + h * c_h
    off = rr[:, None] * V + vv[None, :]
    x = tl.load(C + base + off, mask=ok & rm[:, None], other=0.0)
    st = x * a
    kv = tl.sum(st * p[:, None], 0)
    st = st + p[:, None] * ((vnew - kv) * beta)[None, :]
    o = tl.sum(st * z[:, None], 0)
    tl.store(C + base + off, st, mask=ok & rm[:, None])
    tl.store(Op + (n * H + h) * V + vv, o.to(tl.bfloat16))

def rdec(C, idx, U, q, k, v, g, beta, R):
    N = q.shape[0]; H = v.shape[1]; V = v.shape[2]; K = q.shape[2]
    o = torch.empty(1, N, H, V, dtype=torch.bfloat16, device=q.device)
    RB = triton.next_power_of_2(R)
    _rdec[(N * H,)](C, C.stride(0), C.stride(1), idx, U, U.stride(0), q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                    g, beta, o, K ** -0.5, H=H, REP=H // k.shape[1], K=K, V=V, R=R, RB=RB, num_warps=4)
    return o

def ref(Cin, idx, U, q, k, v, g, beta):
    N, HK, K = q.shape; H = v.shape[1]; rep = H // HK
    qf = q.float().repeat_interleave(rep, 1); kf = k.float().repeat_interleave(rep, 1)
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * K ** -0.5; kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    Cn = Cin[idx.long()].clone(); p = torch.einsum('nhk,hkr->nhr', kf, U); z = torch.einsum('nhk,hkr->nhr', qf, U)
    Cn = Cn * g.exp()[:, :, None, None]; kv = torch.einsum('nhr,nhrv->nhv', p, Cn)
    Cn = Cn + p[..., None] * ((v.float() - kv) * beta[..., None])[:, :, None, :]
    return torch.einsum('nhr,nhrv->nhv', z, Cn), Cn

def timeit(f, n=100):
    for _ in range(10): f()
    torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n

def main():
    dev = 'cuda'; torch.manual_seed(0)
    H, HK, K, V, NS = 32, 16, 128, 128, 160
    res = dict(gpu=torch.cuda.get_device_name(0))
    Ns = [int(x) for x in os.environ.get('NS_ROWS', '16,64,128').split(',')]
    import fq125
    fq125.load_plan('/SSD/actquant_rloop/E-0121/plans/plan_S30.pt'); plan30 = {j: v for j, v in fq125.S['plan'].items()}
    plan32 = {j: (torch.full_like(b, 32), w) for j, (b, w) in plan30.items()}
    for R in [24, 44, 48]:
        U = torch.linalg.qr(torch.randn(H, K, R, device=dev))[0].contiguous()
        Cst = torch.randn(NS, H, R, V, device=dev) * 0.1
        N = 64; idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
        q = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); k = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); v = torch.randn(N, H, V, device=dev, dtype=torch.bfloat16)
        g = -torch.rand(N, H, device=dev) * 0.5; beta = torch.rand(N, H, device=dev)
        o_ref, C_ref = ref(Cst, idx, U, q, k, v, g, beta)
        C0 = Cst.clone(); o = rdec(C0, idx, U, q, k, v, g, beta, R)
        res[f'check_r{R}'] = dict(out_rel=((o[0].float() - o_ref).norm() / o_ref.norm()).item(), state_rel=((C0[idx.long()] - C_ref).norm() / C_ref.norm()).item(),
                                 untouched_ok=bool(torch.equal(C0[0], Cst[0]) and torch.equal(C0[N + 1:], Cst[N + 1:])))
    # timing: one layer, N rows, per-layer ms (x24 layers = step GDN cost)
    A_log = torch.randn(H, device=dev) * 0.3; dtb = torch.randn(H, device=dev) * 0.3
    for N in Ns:
        idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
        q = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); k = torch.randn(N, HK, K, device=dev, dtype=torch.bfloat16); v = torch.randn(N, H, V, device=dev, dtype=torch.bfloat16)
        a = torch.randn(N, H, device=dev, dtype=torch.bfloat16); b = torch.randn(N, H, device=dev, dtype=torch.bfloat16)
        g = (-A_log.exp() * torch.nn.functional.softplus(a.float() + dtb)).contiguous(); beta = b.float().sigmoid().contiguous()
        t = {}
        for name, plan in (('dense_fp32', plan32), ('S30', plan30)):
            fq125.S['plan'] = plan; fq125.S['lay'] = {}; fq125.S['q'] = {}
            ssm = torch.randn(NS, H, V, K, device=dev) * 0.05
            t[name] = timeit(lambda: fq125.fused_decode(ssm, idx, 0, A_log, a, b, dtb, q, k, v))
            if name == 'S30': t['S30_sched'] = fq125.S['plan'] is plan30
            del ssm; fq125.S['q'] = {}
        for R in [24, 44, 48]:
            U = torch.linalg.qr(torch.randn(H, K, R, device=dev))[0].contiguous(); C = torch.randn(NS, H, R, V, device=dev) * 0.1
            t[f'rank{R}'] = timeit(lambda: rdec(C, idx, U, q, k, v, g, beta, R))
        res[f'ms_per_layer_N{N}'] = t
        res[f'ms_per_step_24layers_N{N}'] = {kk: vv * 24 for kk, vv in t.items() if isinstance(vv, float)}
    # state bytes per request / per replica (nominal arithmetic; verified by allocation)
    heads = 24 * H
    byt = {'dense_fp32_per_req': heads * K * V * 4}
    for R in [24, 32, 44, 48]:
        byt[f'rank{R}_coef_per_req'] = heads * R * V * 4; byt[f'rank{R}_proj_per_replica'] = heads * K * R * 4
    torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
    x = torch.zeros(24 * NS, H, 48, V, device=dev); byt['alloc_check_rank48_160slots_MB'] = (torch.cuda.memory_allocated() - m0) / 1e6
    res['bytes'] = byt
    json.dump(res, open(os.environ.get('OUT', 'step0_kernel.json'), 'w'), indent=1); print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
