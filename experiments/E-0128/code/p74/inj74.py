"""p74 1-chunk injection: same (state, queue, q,k,v,g,beta) into (A) deployed per-token _fdec NORM=1 on raw q/k, (B) replay-style NORM=0 on torch-prenormed q/k,
(C) control = A with k perturbed by 1 bf16/fp32 ulp. Prints state rel error after each token over 2 chunks of 16 (carried across)."""
import sys, torch, copy
import fq125 as F
import triton
torch.manual_seed(0); dev = 'cuda'
H, K, V, HK = 16, 128, 128, 16; NS = 3
bits = torch.tensor([2, 3, 4, 6] * 4, dtype=torch.int32); wts = torch.ones(H, K)
F.S['plan'] = {0: (bits, wts)}
d = torch.load(sys.argv[1]) if len(sys.argv) > 1 else None
if d is not None:
    keys = sorted(d['plan']); F.S['plan'] = {0: (torch.where(d['plan'][keys[0]][0] == 32, torch.tensor(4), d['plan'][keys[0]][0]).int(), d['plan'][keys[0]][1].clone())}
H = len(F.S['plan'][0][0]); print('H', H)
T = 32
def mk(seed):
    g_ = torch.Generator(device=dev).manual_seed(seed)
    S0 = (torch.randn(NS, H, V, K, device=dev, generator=g_) * 0.05)
    q = torch.randn(T, HK, K, device=dev, generator=g_); k = torch.randn(T, HK, K, device=dev, generator=g_); v = torch.randn(T, H, V, device=dev, generator=g_)
    g = -torch.rand(T, H, device=dev, generator=g_) * 0.3; b = torch.rand(T, H, device=dev, generator=g_)
    return S0, q, k, v, g, b
def run(S0, q, k, v, g, b, norm, pert=False):
    F.S['q'].clear(); F.S['lay'].clear()
    ssm = S0.clone(); L = F._layer(0, ssm.device); QP, QPS, QV, QVS = F._queue(0, ssm)
    idx = torch.tensor([1], dtype=torch.int32, device=dev)
    F.apply_prefill(ssm, idx, 0)
    kk = k.clone()
    if pert: kk = kk * (1 + 2 ** -23)   # ~1 fp32 ulp (rounds some entries)
    if not norm:
        qn = q * (1.0 / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)); kn = kk * (1.0 / torch.sqrt((kk * kk).sum(-1, keepdim=True) + 1e-6))
    else: qn, kn = q, kk
    out = []
    o = torch.empty(1, H, V, device=dev, dtype=torch.bfloat16)
    for t in range(T):
        qt = qn[t:t + 1].contiguous(); kt = kn[t:t + 1].contiguous(); vt = v[t:t + 1].contiguous()
        F._fdec[(L['HC'],)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], L['WT'], qt, kt, vt, qt.stride(0), qt.stride(1), kt.stride(0), kt.stride(1), vt.stride(0), vt.stride(1),
                           g[t:t + 1].contiguous(), b[t:t + 1].contiguous(), o, QP, QPS, QV, QVS, K ** -0.5, L['HL'], H=H, REP=H // HK, K=K, V=V, M=F.M_PW, FAST=F.S['fast'], SUBSET=1, HC=L['HC'], NORM=1 if norm else 0, num_warps=F.S['nw'], enable_fp_fusion=False)
        out.append(ssm[1].clone())
    return out
def rel(a, b): return [float((x - y).norm() / x.norm()) for x, y in zip(a, b)]
S0, q, k, v, g, b = mk(1)
A = run(S0, q, k, v, g, b, True); A2 = run(S0, q, k, v, g, b, True); B = run(S0, q, k, v, g, b, False); C = run(S0, q, k, v, g, b, True, True)
f = lambda r: ' '.join(f'{x:.1e}' for x in r[::4] + [r[-1]])
print('A vs A (determinism):', f(rel(A, A2))); print('A vs B (norm path):  ', f(rel(A, B))); print('A vs C (1ulp k):     ', f(rel(A, C)))
