"""E-0093 step 13 fix: is the qk3 / pv3 gap of unit93hq a kernel error or reference arithmetic?
Same shapes / data / reference as unit93hq (BHkv 8, R 4, D 256, T 2048, groups of 32) for b = 2, 3, 4:
  kernel  : b 3 -> engine93hq qk3 / pv3 (Triton);  b 2 / 4 -> E-0080 CUDA ext qk_packed / pv_packed (the KV2 / KV4 kernels)
  ref32   : unpack + fp32 torch matmul (unit93hq's reference), TF32 flags recorded
  ref64   : unpack + fp64 matmul (exact up to fp64)
Reports maxabs(kernel - ref32), maxabs(kernel - ref64), maxabs(ref32 - ref64), ref scale.
usage: python tol93hq.py <out.json>"""
import json, sys
import torch
import engine93hq as Q
import hyb93hp as HP

out = sys.argv[1]; dev = 'cuda'; G = 32
res = dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32, matmul_precision=torch.get_float32_matmul_precision(),
           tf32_cudnn=torch.backends.cudnn.allow_tf32)
BHkv, R, D, T = 8, 4, 256, 2048
for seed in (0, 1):
    for b in (2, 3, 4):
        torch.manual_seed(seed)
        Kr = (torch.randn(BHkv, D, T, device=dev) * 2).to(torch.bfloat16); Vr = torch.randn(BHkv, T, D, device=dev).to(torch.bfloat16)
        q = torch.randn(BHkv * R, D, device=dev); noise = torch.randn(BHkv * R, 64, device=dev)
        kc, kx, km = Q.qpack(Kr, b); vc, vx, vm = Q.qpack(Vr, b)
        Kd = Q.qunpack(kc, kx, km, b); Vd = Q.qunpack(vc, vx, vm, b)
        sref = (q.view(BHkv, R, D) @ Kd.float()).view(BHkv * R, T) * 0.0625
        s64 = (q.double().view(BHkv, R, D) @ Kd.double()).view(BHkv * R, T) * 0.0625
        if b == 3: s = Q.qk3(q, kc, kx, km, 0.0625, R)
        else: s = HP.H_ext().qk_packed(q.contiguous(), kc, kx, km, b, G, 0.0625)
        P = torch.softmax(torch.cat([sref, noise], -1), -1)
        oref = (P[:, :T].reshape(BHkv, R, T) @ Vd.float()).reshape(BHkv * R, D)
        o64 = (P[:, :T].double().reshape(BHkv, R, T) @ Vd.double()).reshape(BHkv * R, D)
        if b == 3: o = Q.pv3(P, vc, vx, vm, R, 2).sum(0)
        else: o = HP.H_ext().pv_packed(P, vc, vx, vm, b, G, 2).sum(0)
        torch.cuda.synchronize()
        r = dict(qk_kern_vs_ref32=float((s - sref).abs().max()), qk_kern_vs_ref64=float((s.double() - s64).abs().max()),
                 qk_ref32_vs_ref64=float((sref.double() - s64).abs().max()), qk_ref_scale=float(s64.abs().max()),
                 pv_kern_vs_ref32=float((o - oref).abs().max()), pv_kern_vs_ref64=float((o.double() - o64).abs().max()),
                 pv_ref32_vs_ref64=float((oref.double() - o64).abs().max()), pv_ref_scale=float(o64.abs().max()))
        res[f'b{b}_seed{seed}'] = r; print(f'b{b} seed{seed}', r, flush=True)
json.dump(res, open(out, 'w'), indent=1); print(res)
