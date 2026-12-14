"""E-0125 p1 unit test + micro-benchmark of fq125 against a torch reference of the codec semantics (statecodecs.fit_codes rtn + PureWrite-S8
as gdn98k _p1 / _p2), with vLLM's own decode kernel. Random states of realistic scale, plan layer(s) of plan_S20.
  python test125.py <plan.pt> [layer j] [N]"""
import sys, time, os, math
import torch
import fq125 as F
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG

torch.manual_seed(0)
dev = torch.device('cuda')
plan = sys.argv[1]; J = int(sys.argv[2]) if len(sys.argv) > 2 else 0; N = int(sys.argv[3]) if len(sys.argv) > 3 else 96
F.load_plan(plan)
H, HK, K, V, M = 32, 16, 128, 128, 8
NS = N + 8
ofs = QG.fused_sigmoid_gating_delta_rule_update


def half(x): return x.clamp(2 ** -24, 65504).half().float()


def fit_ref(x, b, w):
    """statecodecs.fit_codes (rtn) for one tile x [K, V] fp32, width b, w [K]."""
    wb = w[:, None]
    two = b == 2
    qmax = 3.0 if two else float(2 ** (b - 1) - 1)
    if two:
        r = half((x.abs().reshape(K, V // 32, 32).mean(-1).clamp_min(1e-20) / wb).sqrt()).repeat_interleave(32, -1)
    else:
        r = half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt()).expand(K, V)
    y0 = x / r
    c = half((y0.abs() / qmax).amax(0, keepdim=True))
    def enc(cc):
        y = y0 / cc
        if two: return torch.where(y >= 0, 1., -1.) * torch.where(y.abs() >= 2, 3., 1.)
        return torch.round(y).clamp(-qmax, qmax)
    z = enc(c); vq = r * z; ww = wb.square()
    num = (ww * vq * x).sum(0, keepdim=True); den = (ww * vq.square()).sum(0, keepdim=True)
    c = half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = enc(c)
    return (r * c) * z


def fp8(x):
    amax = x.abs().amax(-1, keepdim=True); s = amax / 448.
    safe = torch.where(s > 0, s, torch.ones_like(s))
    c = (x / safe).clamp(-448., 448.).to(torch.float8_e4m3fn)
    return c.float() * torch.where(s > 0, safe, torch.zeros_like(s))


bits, w = F.S['plan'][J]; bits = bits.tolist(); w = w.float().to(dev)
print('layer', J, 'widths', {b: bits.count(b) for b in sorted(set(bits))}, 'N', N, flush=True)
ssm = torch.zeros(NS, H, V, K, device=dev)
idx = torch.arange(1, N + 1, dtype=torch.int32, device=dev)                 # slot 0 = null
x0 = torch.randn(NS, H, V, K, device=dev) * 0.05 * torch.rand(NS, H, 1, K, device=dev).add(0.2)
ssm.copy_(x0)
# ---------- prompt end
F.apply_prefill(ssm, idx, J); torch.cuda.synchronize()
QP, QPS, QV, QVS = F.S['q'][J]
mism = 0; tot = 0; maxrel = 0.0
for n in range(0, N, max(1, N // 8)):
    s = int(idx[n])
    for h in range(H):
        b = bits[h]; xt = x0[s, h].t()                                         # [K, V]
        if b == 32: ref = xt
        elif b == 16: ref = xt.half().float()
        else: ref = fit_ref(xt, b, w[h])
        got = ssm[s, h].t()
        d = (got != ref); mism += int(d.sum()); tot += d.numel()
        if b not in (16, 32): maxrel = max(maxrel, float(((got - ref).abs().max() / ref.abs().max())))
print(f'[prefill] values differing from torch fit_codes: {mism}/{tot} ({mism / tot:.2e}); max |diff| / max|ref| {maxrel:.3e}; null slot untouched {bool(torch.equal(ssm[0], x0[0]))}', flush=True)
# ---------- decode steps: one step at a time against the codec reference, started from the kernel's own (O, queue) before the step
A_log = torch.randn(H, device=dev) * 0.5; dt_bias = torch.randn(H, device=dev) * 0.5
chk = list(range(0, N, max(1, N // 6)))
def deq(c, sc): return c.view(torch.float8_e4m3fn).float() * sc[..., None]
for step in range(12):
    q = torch.randn(1, N, HK, K, device=dev).bfloat16(); k = torch.randn(1, N, HK, K, device=dev).bfloat16(); v = (torch.randn(1, N, H, V, device=dev) * 0.5).bfloat16()
    a = torch.randn(N, H, device=dev).bfloat16(); bb = torch.randn(N, H, device=dev).bfloat16()
    cu = torch.arange(N + 1, dtype=torch.int32, device=dev)
    S0 = ssm.clone(); Q0 = [t.clone() for t in F.S['q'][J]]
    o, _ = ofs(A_log=A_log, a=a, b=bb, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=ssm, inplace_final_state=True, cu_seqlens=cu,
               ssm_state_indices=idx, num_accepted_tokens=None, use_qk_l2norm_in_kernel=True, beta_scale=1.0)
    o_v = o.clone()
    F.apply_decode(ssm, idx, J, A_log, a, bb, dt_bias, q[0], k[0], v[0], o[0]); torch.cuda.synchronize()
    QP, QPS, QV, QVS = F.S['q'][J]
    sm = dict(st=0, st_tot=0, o=0, o_tot=0, st_rel=0.0, o_rel=0.0, qmis=0, qtot=0)
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias); beta = bb.float().sigmoid()
    for n in chk:
        s = int(idx[n])
        for h in range(H):
            b = bits[h]
            qq = q[0, n, h // 2].float(); kk = k[0, n, h // 2].float()
            qq = qq / torch.sqrt((qq * qq).sum() + 1e-6) * K ** -0.5; kk = kk / torch.sqrt((kk * kk).sum() + 1e-6)
            al = g[n, h].exp(); be = beta[n, h]; vn = v[0, n, h].float(); bk = be * kk
            Sold = S0[s, h].t()
            st = al * Sold; st = st + kk[:, None] * ((vn - st.t() @ kk) * be)[None, :]
            oo = st.t() @ qq
            if b in (16, 32):
                newS = st.half().float() if b == 16 else st; oref = oo.bfloat16().float()
            else:
                P = deq(Q0[0][s, :, h], Q0[1][s, :, h]); Vv = deq(Q0[2][s, :, h], Q0[3][s, :, h])
                O = Sold - (P[:, :, None] * Vv[:, None, :]).sum(0)
                Ap = al * (P - bk[None, :] * (P @ kk)[:, None]); R = fp8(Ap)
                dl = (((R - Ap) @ qq)[:, None] * Vv).sum(0)
                oref = (oo.bfloat16().float() + dl).bfloat16().float()
                AO = al * (O - bk[:, None] * (kk @ O)[None, :])
                On = fit_ref(AO + R[0][:, None] * Vv[0][None, :], b, w[h])
                Pn = torch.cat([R[1:], fp8(bk[None])]); Vn = torch.cat([Vv[1:], fp8(vn[None])])
                newS = On + (Pn[:, :, None] * Vn[:, None, :]).sum(0)
                gp = deq(QP[s, :, h], QPS[s, :, h]); gv = deq(QV[s, :, h], QVS[s, :, h])
                sm['qmis'] += int((gp != Pn).sum()) + int((gv != Vn).sum()); sm['qtot'] += Pn.numel() + Vn.numel()
            got = ssm[s, h].t()
            d = (got - newS).abs(); sc = newS.abs().max().clamp_min(1e-30)
            sm['st'] += int((d > 1e-4 * sc).sum()); sm['st_tot'] += d.numel(); sm['st_rel'] = max(sm['st_rel'], float(d.max() / sc))
            od = (o[0, n, h].float() - oref).abs(); sm['o'] += int((od > 0).sum()); sm['o_tot'] += od.numel(); sm['o_rel'] = max(sm['o_rel'], float(od.max() / oref.abs().max().clamp_min(1e-30)))
    print(f'[decode step {step}] state values off by > 1e-4 x max: {sm["st"]}/{sm["st_tot"]} max rel {sm["st_rel"]:.2e} | o bf16 values differing {sm["o"]}/{sm["o_tot"]} max rel {sm["o_rel"]:.2e} '
          f'| queue values differing {sm["qmis"]}/{sm["qtot"]} | o changed by PW term vs vLLM {int((o != o_v).sum())} | null slot untouched {bool(torch.equal(ssm[0], S0[0]))}', flush=True)
fp32_ok = True
# ---------- micro benchmark: vLLM decode kernel alone vs + fq125, this layer's plan; and an all-GGA-8 layer / all-16 layer
def bench(fn, it=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
    for _ in range(it): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / it
q = torch.randn(1, N, HK, K, device=dev).bfloat16(); k = torch.randn(1, N, HK, K, device=dev).bfloat16(); v = torch.randn(1, N, H, V, device=dev).bfloat16()
a = torch.randn(N, H, device=dev).bfloat16(); bb = torch.randn(N, H, device=dev).bfloat16(); cu = torch.arange(N + 1, dtype=torch.int32, device=dev)
def run_v(): return ofs(A_log=A_log, a=a, b=bb, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=ssm, inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=idx, num_accepted_tokens=None, use_qk_l2norm_in_kernel=True, beta_scale=1.0)
def run_f(jj):
    def f():
        o, _ = run_v(); F.apply_decode(ssm, idx, jj, A_log, a, bb, dt_bias, q[0], k[0], v[0], o[0])
    return f
tv = bench(run_v)
res = {'vllm': tv}
F.S['plan'][100] = (torch.full((H,), 8), F.S['plan'][J][1]); F.S['plan'][101] = (torch.full((H,), 16), F.S['plan'][J][1]); F.S['plan'][102] = (torch.full((H,), 2), F.S['plan'][J][1])
for nm, jj in ((f'layer{J}', J), ('all8', 100), ('all16', 101), ('all2', 102)):
    ssm.copy_(x0); F.S['q'].pop(jj, None); res[nm] = bench(run_f(jj))
ssm.copy_(x0)
for jj in range(24):
    if jj in F.S['plan']: F.S['q'].pop(jj, None)
tot_v = 24 * tv
def model_step():
    for jj in range(24):
        o, _ = run_v(); F.apply_decode(ssm, idx, jj, A_log, a, bb, dt_bias, q[0], k[0], v[0], o[0])
res['24 layers plan (ms)'] = bench(model_step, 20); res['24 layers vllm only (ms)'] = tot_v
print('[bench ms per call, N=%d]' % N, {kk: round(vv, 4) for kk, vv in res.items()}, 'num_warps', F.S['nw'], flush=True)
# ---------- fused kernel vs (vLLM kernel + separate pass): same inputs, separate queues (plan alias 200 = layer J)
F.S['plan'][200] = F.S['plan'][J]; F.S['lay'].pop(200, None)
ssmA = x0.clone(); ssmB = x0.clone(); F.S['q'].pop(J, None); F.S['q'].pop(200, None)
F.apply_prefill(ssmA, idx, J); F.apply_prefill(ssmB, idx, 200)
for step in range(8):
    q = torch.randn(1, N, HK, K, device=dev).bfloat16(); k = torch.randn(1, N, HK, K, device=dev).bfloat16(); v = (torch.randn(1, N, H, V, device=dev) * 0.5).bfloat16()
    a = torch.randn(N, H, device=dev).bfloat16(); bb = torch.randn(N, H, device=dev).bfloat16()
    oA, _ = ofs(A_log=A_log, a=a, b=bb, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=ssmA, inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=idx, num_accepted_tokens=None, use_qk_l2norm_in_kernel=True, beta_scale=1.0)
    F.apply_decode(ssmA, idx, J, A_log, a, bb, dt_bias, q[0], k[0], v[0], oA[0])
    oB = F.fused_decode(ssmB, idx, 200, A_log, a, bb, dt_bias, q[0], k[0], v[0]); torch.cuda.synchronize()
    d = (ssmA - ssmB).abs(); scl = ssmA.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-30)
    h32 = [h for h in range(H) if bits[h] == 32]
    qa = F.S['q'][J]; qb = F.S['q'][200]
    print(f'[fused vs separate step {step}] state rel > 1e-4: {int((d / scl > 1e-4).sum())}/{d.numel()} max rel {float((d / scl).max()):.2e}; fp32 heads max abs {float(d[:, h32].max()) if h32 else 0:.2e}; '
          f'o differing {int((oA != oB).sum())}/{oA.numel()}; queue codes differing {int((qa[0] != qb[0]).sum()) + int((qa[2] != qb[2]).sum())}; null slot untouched {bool(torch.equal(ssmB[0], x0[0]))}', flush=True)
    ssmB.copy_(ssmA); qb[0].copy_(qa[0]); qb[1].copy_(qa[1]); qb[2].copy_(qa[2]); qb[3].copy_(qa[3])      # one step at a time
res = {}
for nm, pl in ((f'layer{J}', F.S['plan'][J]), ('all8', (torch.full((H,), 8), F.S['plan'][J][1])), ('all16', (torch.full((H,), 16), F.S['plan'][J][1])), ('all32', (torch.full((H,), 32), F.S['plan'][J][1]))):
    F.S['plan'][300] = pl; F.S['lay'].pop(300, None); F.S['q'].pop(300, None); ssm.copy_(x0)
    res['fused ' + nm] = bench(lambda: F.fused_decode(ssm, idx, 300, A_log, a, bb, dt_bias, q[0], k[0], v[0]))
ssm.copy_(x0)
res['fused 24 layers plan (ms)'] = bench(lambda: [F.fused_decode(ssm, idx, jj, A_log, a, bb, dt_bias, q[0], k[0], v[0]) for jj in range(24)], 20)
res['vllm 24 layers (ms)'] = 24 * bench(run_v)
for dbg in (1, 2, 3):
    F.S['dbg'] = dbg; F.S['plan'][300] = (torch.full((H,), 8), F.S['plan'][J][1]); F.S['lay'].pop(300, None); F.S['q'].pop(300, None); ssm.copy_(x0)
    res[f'fused all8 dbg{dbg}'] = bench(lambda: F.fused_decode(ssm, idx, 300, A_log, a, bb, dt_bias, q[0], k[0], v[0]))
F.S['dbg'] = 0
print('[bench fused ms, N=%d]' % N, {kk: round(vv, 4) for kk, vv in res.items()}, 'num_warps', F.S['nw'], 'fast', F.S['fast'], flush=True)
