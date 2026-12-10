"""E-0093 step 14 unit test of k93w4 on random AWQ-style codes (GPU).  python unit93w4.py <out.json> [--sweep 1]
(1) pack / unpack round trip, (2) Triton deq == torch deq bitwise, (3) wmm vs F.linear(x, deq) per shape and bits: max abs / rel gap,
(4) batch invariance: row r alone (others zero) vs with random other rows vs rows permuted -> bitwise, (5) time per call,
(6) --sweep: time of each (BN, S, warps, stages) per shape (b = 4 and 3) -> picks for k93w4.CFG."""
import json, sys, time, itertools
import torch, torch.nn.functional as F
import k93w4 as W

torch.manual_seed(93); dev = 'cuda'; out = sys.argv[1]; sweep = '--sweep' in sys.argv
SH = [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)]


def mk(N, K, b):
    c = torch.randint(0, 2 ** b, (N, K), device=dev, dtype=torch.uint8)
    sc = (torch.rand(K // 128, N, device=dev) * 0.02 + 1e-3).to(torch.bfloat16); zp = torch.randint(0, 2 ** b, (K // 128, N), device=dev, dtype=torch.uint8)
    return c, W.pack(c, b), sc, zp


def tm(f, n=50):
    """GPU time per call: n calls captured in one CUDA graph (launch overhead excluded, as in the engine's captured step)."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): f()
    torch.cuda.current_stream().wait_stream(s); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n): f()
    g.replay(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / 5 / n


res = dict(cases=[], ok=True)
for (N, K), b in itertools.product(SH, (2, 3, 4)):
    c, wq, sc, zp = mk(N, K, b)
    rt = torch.equal(W.unpack(wq, b, K), c)
    Wt = W.deq_torch(wq, sc, zp, b, N, K); Wk = W.deq(wq, sc, zp, b, N, K)
    deq_eq = torch.equal(Wt.view(torch.int16), Wk.view(torch.int16))
    x = (torch.randn(32, K, device=dev) * 0.5).to(torch.bfloat16)
    y = W.wmm(x, wq, sc, zp, b, N, K); yr = F.linear(x, Wk); yf = x.float() @ Wk.float().T
    gap = (y.float() - yr.float()).abs(); gapf = (y.float() - yf).abs()
    # batch invariance
    x0 = torch.zeros_like(x); x0[5] = x[5]; y0 = W.wmm(x0, wq, sc, zp, b, N, K)
    x1 = (torch.randn(32, K, device=dev) * 3).to(torch.bfloat16); x1[5] = x[5]; y1 = W.wmm(x1, wq, sc, zp, b, N, K)
    pm = torch.randperm(32, device=dev); yp = W.wmm(x[pm].contiguous(), wq, sc, zp, b, N, K)
    inv = bool(torch.equal(y0[5], y[5]) and torch.equal(y1[5], y[5]) and torch.equal(yp, y[pm]))
    rep = all(torch.equal(W.wmm(x, wq, sc, zp, b, N, K), y) for _ in range(3))
    t_k = tm(lambda: W.wmm(x, wq, sc, zp, b, N, K)); t_bf = tm(lambda: F.linear(x, Wk)); t_dq = tm(lambda: F.linear(x, W.deq(wq, sc, zp, b, N, K)))
    r = dict(N=N, K=K, bits=b, roundtrip=rt, deq_bitwise=deq_eq, max_abs_vs_cublas=gap.max().item(), max_rel_vs_cublas=(gap.max() / yr.float().abs().max()).item(),
             frac_bitwise_vs_cublas=(gap == 0).float().mean().item(), max_abs_vs_fp32=gapf.max().item(), max_abs_cublas_vs_fp32=(yr.float() - yf).abs().max().item(),
             invariant=inv, repeat_bitwise=rep, ms_kernel=t_k, ms_cublas_bf16=t_bf, ms_deq_then_cublas=t_dq,
             gbps_kernel=(wq.numel() * 4 + sc.numel() * 3) / t_k / 1e6, cfg=W.CFG.get((N, K), W.DEFAULT))
    res['ok'] &= rt and deq_eq and inv and rep
    res['cases'].append(r); print(json.dumps(r), flush=True)

if sweep:
    res['sweep'] = []
    for (N, K) in SH:
        for b in (4, 3, 2):
            c, wq, sc, zp = mk(N, K, b); x = (torch.randn(32, K, device=dev) * 0.5).to(torch.bfloat16)
            for BN, S, nw, ns in itertools.product((32, 64, 128), (1, 2, 4, 8, 16), (4, 8), (2, 3)):
                if N % BN or K % (S * 128): continue
                try:
                    t = tm(lambda: W.wmm(x, wq, sc, zp, b, N, K, cfg=(BN, S, nw, ns)), n=30)
                except Exception as e:
                    t = None
                res['sweep'].append(dict(N=N, K=K, bits=b, BN=BN, S=S, warps=nw, stages=ns, ms=t))
            best = sorted([r for r in res['sweep'] if r['N'] == N and r['K'] == K and r['bits'] == b and r['ms']], key=lambda r: r['ms'])[:5]
            print('[sweep best]', N, K, b, json.dumps(best), flush=True)
json.dump(res, open(out, 'w'), indent=1); print('OK' if res['ok'] else 'FAIL'); sys.exit(0 if res['ok'] else 2)
