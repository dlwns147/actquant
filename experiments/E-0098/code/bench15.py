"""E-0098 exec_15 micro-benchmark of the fused state step kernels (no model): one GDN layer call at R rows, H = 32 value heads (16 key
heads), synthetic codes with the head widths of a GGA plan mix (b in {2, 4, 16}: fractions from the argument), for num_warps 4 / 8 / 16 and
M = 8 (S2_GGA_PW) / 0 (S3_GGA44); reports ms per call (CUDA events, 50 reps), registers and spills of the compiled kernel; and the
engine98j path's kernels for scale (state98f _dec + _enc_a / torch reductions / _enc_b + engine98i fused GDN), same shapes.
usage: bench15.py <out.json> [R=128]"""
import json, sys
import torch
import gdn98k as GK
import state98f as SF

out = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 128
dev = 'cuda'; H, HK, K, V, M = 32, 16, 128, 128, 8
torch.manual_seed(0)
bits = torch.tensor([4] * 24 + [2] * 6 + [16] * 2)
w = torch.rand(H, K) + 0.5
L = SF.Layout(bits, w, dev)
codes = torch.randint(0, 256, (R, L.NB), dtype=torch.uint8, device=dev)
aux = (torch.rand(R, L.NA, device=dev) * 0.01 + 0.001).half()
qp = torch.randint(0, 100, (R, M, H, K), dtype=torch.uint8, device=dev); qps = torch.rand(R, M, H, device=dev) * 1e-3
qv = torch.randint(0, 100, (R, M, H, V), dtype=torch.uint8, device=dev); qvs = torch.rand(R, M, H, device=dev) * 1e-3
q = torch.randn(R * HK, K, device=dev).bfloat16(); k = torch.randn(R * HK, K, device=dev).bfloat16(); v = torch.randn(R * H, V, device=dev).bfloat16()
g = -torch.rand(R * H, device=dev); beta = torch.rand(R * H, device=dev).bfloat16()
o = torch.empty(R * H, V, device=dev, dtype=torch.bfloat16)


def tm(f, n=50):
    f(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): f()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / n


res = dict(R=R, gpu=torch.cuda.get_device_name(), bits=bits.tolist(), runs=[])
for MM in ():
    for nw in (16,):
        qa = (qp, qps, qv, qvs) if MM else (codes,) * 4
        def f():
            return GK._step_s[(R * H,)](q, k, v, g, beta, o, L.meta, L.w, codes, aux, L.NB, L.NA, *qa, o, o, o, o, K ** -0.5,
                                        H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, num_warps=nw, enable_fp_fusion=False)
        try:
            kern = f(); ms = tm(f)
            r = dict(M=MM, nw=nw, ms=ms, regs=getattr(kern, 'n_regs', None), spills=getattr(kern, 'n_spills', None))
        except Exception as ex:   # noqa: BLE001
            r = dict(M=MM, nw=nw, error=repr(ex)[:300])
        res['runs'].append(r); print(json.dumps(r), flush=True)
X = torch.empty(R * H, K, V, device=dev)
for MM, nw, ker in [(8, 4, 3), (0, 4, 3)]:
    if True:
        qa = (qp, qps, qv, qvs) if MM else (codes,) * 4
        def f2():
            return (GK._step_s3 if ker == 3 else GK._step_s2)[(R * H,)](q, k, v, g, beta, o, L.meta, L.w, codes, aux, L.NB, L.NA, *qa, X, o, o, o, K ** -0.5,
                                         H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, CB=32, num_warps=nw, enable_fp_fusion=False)
        try:
            kern = f2(); ms = tm(f2)
            r = dict(ker=ker, M=MM, nw=nw, ms=ms, regs=getattr(kern, 'n_regs', None), spills=getattr(kern, 'n_spills', None))
        except Exception as ex:   # noqa: BLE001
            r = dict(ker=ker, M=MM, nw=nw, error=repr(ex)[:300])
        res['runs'].append(r); print(json.dumps(r), flush=True)
for MM in (8, 0):
    outs = []
    for ker in (2, 3):
        c_, a_ = codes.clone(), aux.clone(); qq = [t.clone() for t in (qp, qps, qv, qvs)] if MM else [c_] * 4; o_ = torch.empty_like(o)
        (GK._step_s3 if ker == 3 else GK._step_s2)[(R * H,)](q, k, v, g, beta, o_, L.meta, L.w, c_, a_, L.NB, L.NA, *qq, X, o, o, o, K ** -0.5,
            H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
        outs.append([o_, c_, a_] + (qq if MM else []))
    eq = [bool(torch.equal(x_, y_)) for x_, y_ in zip(*outs)]
    res.setdefault('v2_eq_v3', {})[MM] = eq; print(json.dumps(dict(M=MM, v2_eq_v3=eq)), flush=True)
PS = torch.zeros(R * H, 4, K, device=dev); QN = torch.zeros(R * H, M, K, dtype=torch.uint8, device=dev); QNS = torch.zeros(R * H, M, device=dev)
def run4(MM, nw, o_, c_, a_, qq):
    k1 = GK._p1[(R * H, 4)](q, k, v, g, beta, o_, L.meta, c_, a_, L.NB, L.NA, *qq, X, PS, QN, QNS, o, o, o, K ** -0.5,
                            H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, CB=32, num_warps=nw, enable_fp_fusion=False)
    k2 = GK._p2[(R * H, 4)](k, v, beta, L.meta, L.w, c_, a_, L.NB, L.NA, *qq, X, PS, QN, QNS,
                            H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CB=32, num_warps=nw, enable_fp_fusion=False)
    return k1, k2
for MM in (8, 0):
    for nw in (2, 4, 8):
        qa = [qp, qps, qv, qvs] if MM else [codes] * 4
        try:
            k1, k2 = run4(MM, nw, o, codes, aux, qa); ms = tm(lambda: run4(MM, nw, o, codes, aux, qa))
            r = dict(ker=4, M=MM, nw=nw, ms=ms, regs=[k1.n_regs, k2.n_regs], spills=[k1.n_spills, k2.n_spills])
        except Exception as ex:   # noqa: BLE001
            r = dict(ker=4, M=MM, nw=nw, error=repr(ex)[:400])
        res['runs'].append(r); print(json.dumps(r), flush=True)
    c_, a_ = codes.clone(), aux.clone(); qq = [t.clone() for t in (qp, qps, qv, qvs)] if MM else [c_] * 4; o_ = torch.empty_like(o)
    GK._step_s3[(R * H,)](q, k, v, g, beta, o_, L.meta, L.w, c_, a_, L.NB, L.NA, *qq, X, o, o, o, K ** -0.5,
        H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
    c4, a4 = codes.clone(), aux.clone(); q4 = [t.clone() for t in (qp, qps, qv, qvs)] if MM else [c4] * 4; o4 = torch.empty_like(o)
    run4(MM, 4, o4, c4, a4, q4)
    eq = [bool(torch.equal(x_, y_)) for x_, y_ in zip([o_, c_, a_] + (qq if MM else []), [o4, c4, a4] + (q4 if MM else []))]
    dif = [int((x_ != y_).sum()) for x_, y_ in zip([o_, c_, a_] + (qq if MM else []), [o4, c4, a4] + (q4 if MM else []))]
    res.setdefault('v3_eq_v4', {})[MM] = dict(eq=eq, n_differ=dif); print(json.dumps(dict(M=MM, v3_eq_v4=eq, n_differ=dif)), flush=True)
# BF16 kernel
xb = torch.randn(R, H, K, V, device=dev).bfloat16() * 0.01
def fb():
    return GK._gdn1b[(R * H, V // 32)](q, k, v, g, beta, xb, o, K ** -0.5, H=H, HK=HK, REP=H // HK, DK=K, DV=V, BV=32, L2=True, num_warps=4)
kb = fb(); res['bf16'] = dict(ms=tm(fb), regs=kb.n_regs, spills=kb.n_spills); print(json.dumps(res['bf16']), flush=True)
# engine98j path pieces at the same shapes
SS = torch.empty(R, H, K, V, device=dev); SO = torch.empty_like(SS)
def dec():
    SF._dec[(R * H,)](codes, aux, L.meta, SS, SO, qp, qps, qv, qvs, L.NB, L.NA, H=H, K=K, V=V, M=M, num_warps=8, enable_fp_fusion=False)
res['j_dec_pw_ms'] = tm(dec)
class D: pass
st = D(); st.lay = {0: L}
d = dict(codes=codes.clone(), aux=aux.clone())
def enc():
    SF.FastStore.enc(st, 0, d, SS, SS)
res['j_enc_exact_ms'] = tm(enc)
print(json.dumps({k_: v_ for k_, v_ in res.items() if k_ != 'runs'}), flush=True)
json.dump(res, open(out, 'w'), indent=1)
