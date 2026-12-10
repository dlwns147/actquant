"""E-0093 step 13 fix: decode K / V through qk3 / pv3 with one-hot q / P and compare elementwise with unpack3.
usage: python dbg93hq.py <out.json>"""
import json, sys, torch
import engine93hq as Q
out = sys.argv[1]; torch.manual_seed(0); dev = 'cuda'; D, T = 256, 256; res = {}
Kr = (torch.randn(1, D, T, device=dev) * 2).to(torch.bfloat16); kc, kx, km = Q.quant_pack3(Kr); Kd = Q.unpack3(kc, kx, km).float()[0]
Kk = torch.stack([Q.qk3(torch.nn.functional.one_hot(torch.tensor([d], device=dev), D).float(), kc, kx, km, 1.0, 1)[0] for d in range(D)])
bad = (Kk != Kd).nonzero()
res['k_bad'] = int(bad.shape[0]); res['k_bad_tmod32_hist'] = torch.bincount(bad[:, 1] % 32, minlength=32).tolist() if len(bad) else []
res['k_bad_examples'] = [[int(d), int(t), float(Kk[d, t]), float(Kd[d, t])] for d, t in bad[:8]]
c = Q.unpack3_codes(kc)[0]; res['k_bad_code_hist'] = torch.bincount(c[bad[:, 0], bad[:, 1]], minlength=8).tolist() if len(bad) else []
Vr = torch.randn(1, T, D, device=dev).to(torch.bfloat16); vc, vx, vm = Q.quant_pack3(Vr); Vd = Q.unpack3(vc, vx, vm).float()[0]
Vk = torch.stack([Q.pv3(torch.nn.functional.one_hot(torch.tensor([t], device=dev), T).float(), vc, vx, vm, 1, 1).sum(0)[0] for t in range(T)])
bv = (Vk != Vd).nonzero(); res['v_bad'] = int(bv.shape[0])
res['v_bad_dmod32_hist'] = torch.bincount(bv[:, 1] % 32, minlength=32).tolist() if len(bv) else []
res['v_bad_examples'] = [[int(t), int(d), float(Vk[t, d]), float(Vd[t, d])] for t, d in bv[:8]]
json.dump(res, open(out, 'w'), indent=1); print(res)
