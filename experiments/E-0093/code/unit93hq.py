"""E-0093 step 13 unit checks (cpu | cuda): 3-bit bit planes, KV3 quantisation vs e61, W4 dequant, Triton kernels (cuda).
usage: python unit93hq.py <cpu|cuda> <out.json>"""
import json, sys, time
import torch
import engine93hq as Q
from e61 import fq_asym, fq_masked

dev = sys.argv[1]; out = sys.argv[2]; torch.manual_seed(0); res = {}
# 1. pack3 / unpack3 codes round trip, word count = 3 per 32 codes
for n in (32, 64, 256, 4096):
    c = torch.randint(0, 8, (3, 5, n), device=dev, dtype=torch.int32); w = Q.pack3(c)
    res[f'codes_n{n}'] = dict(words=w.shape[-1], expect=n * 3 // 32, equal=bool((Q.unpack3_codes(w) == c).all()))
# 2. quant_pack3 -> unpack3 == fq_asym (V, groups along last dim) and fq_masked (K) on rotated-like BF16 data
x = (torch.randn(4, 256, 512, device=dev) * torch.rand(4, 256, 1, device=dev) * 3).to(torch.bfloat16)
v2 = Q.unpack3(*Q.quant_pack3(x)); res['v_vs_fq_asym_differ'] = int((v2 != fq_asym(x[None], 3, 32, -1)[0]).sum())
K = x.transpose(1, 2).contiguous()                                    # (h, n, D): groups of 32 tokens per channel
k2 = Q.unpack3(*Q.quant_pack3(K.transpose(1, 2))).transpose(1, 2)
res['k_vs_fq_masked_differ'] = int((k2 != fq_masked(K[None], 3, 32, -2, None)[0]).sum())
# 3. W4 dequant: torch reference vs the awqclip95 formula on random codes; Triton vs torch (cuda)
nout, nin = 512, 1024; W0 = torch.randn(nout, nin, device=dev); sv = torch.rand(nin, device=dev) + 0.5
w = (W0 * sv).reshape(-1, 128); mx, mn = w.amax(1, keepdim=True), w.amin(1, keepdim=True)
sc = (mx - mn).clamp(min=1e-5) / 15; z = (-torch.round(mn / sc)).clamp_(0, 15)
cq = torch.clamp(torch.round(w / sc) + z, 0, 15); Qf = ((cq - z) * sc).reshape(nout, nin); Weff = (Qf / sv.view(1, -1)).to(torch.bfloat16)
codes = (cq.reshape(nout, nin // 8, 8).to(torch.int32) << torch.arange(0, 32, 4, device=dev, dtype=torch.int32)).sum(-1, dtype=torch.int32)
scale = sc.view(nout, -1).contiguous(); zero = z.view(nout, -1).to(torch.uint8).contiguous()
res['w4_torch_differ'] = int((Q.deq_w4_torch(codes, scale, zero, sv, nout, nin).view(torch.int16) != Weff.view(torch.int16)).sum())
if dev == 'cuda':
    res['w4_triton_differ'] = int((Q.deq_w4(codes, scale, zero, sv, nout, nin).view(torch.int16) != Weff.view(torch.int16)).sum())
    # 4. qk3 / pv3 vs unpack3 + fp32 matmul
    BHkv, R, D, T = 8, 4, 256, 2048
    Kr = (torch.randn(BHkv, D, T, device=dev) * 2).to(torch.bfloat16); Vr = (torch.randn(BHkv, T, D, device=dev)).to(torch.bfloat16)
    kc, kx, km = Q.quant_pack3(Kr); vc, vx, vm = Q.quant_pack3(Vr)
    q = torch.randn(BHkv * R, D, device=dev)
    sref = (q.view(BHkv, R, D) @ Q.unpack3(kc, kx, km).float()).view(BHkv * R, T) * 0.0625
    s = Q.qk3(q, kc, kx, km, 0.0625, R); torch.cuda.synchronize()
    res['qk3_maxabs'] = float((s - sref).abs().max()); res['qk3_ref_scale'] = float(sref.abs().max())
    P = torch.softmax(torch.cat([sref, torch.randn(BHkv * R, 64, device=dev)], -1), -1)
    oref = (P[:, :T].reshape(BHkv, R, T) @ Q.unpack3(vc, vx, vm).float()).reshape(BHkv * R, D)
    o = Q.pv3(P, vc, vx, vm, R, 2).sum(0); torch.cuda.synchronize()
    res['pv3_maxabs'] = float((o - oref).abs().max()); res['pv3_ref_scale'] = float(oref.abs().max())
    o2 = Q.pv3(P, vc, vx, vm, R, 2).sum(0); res['pv3_repeat_bitwise'] = bool(torch.equal(o, o2))
    t0 = time.time()
    for _ in range(20): Q.qk3(q, kc, kx, km, 0.0625, R); Q.pv3(P, vc, vx, vm, R, 2)
    torch.cuda.synchronize(); res['qk3_pv3_ms_T2048_BHkv8'] = (time.time() - t0) / 20 * 1e3
ok = all(v['equal'] and v['words'] == v['expect'] for k, v in res.items() if k.startswith('codes_')) and res['v_vs_fq_asym_differ'] == 0 \
    and res['k_vs_fq_masked_differ'] == 0 and res['w4_torch_differ'] == 0
if dev == 'cuda':
    ok = ok and res['w4_triton_differ'] == 0 and res['qk3_maxabs'] <= 1e-3 * max(1, res['qk3_ref_scale']) and res['pv3_maxabs'] <= 1e-4 and res['pv3_repeat_bitwise']
res['pass'] = bool(ok); json.dump(res, open(out, 'w'), indent=1); print('[unit93hq]', res, flush=True)
sys.exit(0 if ok else 2)
