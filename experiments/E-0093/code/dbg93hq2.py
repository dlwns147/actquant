"""E-0093 step 13 fix: localize the qk3 / pv3 error at unit93hq's shapes (error by kv, r, t-group, T, BHkv).
usage: python dbg93hq2.py <out.json>"""
import json, sys, torch
import engine93hq as Q
out = sys.argv[1]; dev = 'cuda'; D = 256; res = {}
for BHkv, R, T in ((1, 1, 256), (1, 4, 256), (8, 4, 256), (1, 1, 2048), (8, 4, 2048)):
    torch.manual_seed(0)
    Kr = (torch.randn(BHkv, D, T, device=dev) * 2).to(torch.bfloat16); kc, kx, km = Q.quant_pack3(Kr); Kd = Q.unpack3(kc, kx, km).double()
    q = torch.randn(BHkv * R, D, device=dev)
    s64 = (q.double().view(BHkv, R, D) @ Kd).view(BHkv * R, T)
    s = Q.qk3(q, kc, kx, km, 1.0, R).double(); e = (s - s64).abs()
    r = dict(maxabs=float(e.max()), by_row=[float(x) for x in e.amax(1)][:8], by_tgroup=[float(x) for x in e.view(-1, T // 32, 32).amax((0, 2))][:16],
             by_tmod32=[float(x) for x in e.view(-1, T // 32, 32).amax((0, 1))])
    i = int(e.argmax()); rr, tt = i // T, i % T; kv = rr // R
    r['worst'] = dict(row=rr, t=tt, s=float(s[rr, tt]), ref=float(s64[rr, tt]))
    # decode column tt via one-hot rows of the same kv
    oh = torch.zeros(BHkv * R, D, device=dev); col = []
    for d in range(D):
        oh.zero_(); oh[kv * R, d] = 1; col.append(float(Q.qk3(oh, kc, kx, km, 1.0, R)[kv * R, tt]))
    col = torch.tensor(col, dtype=torch.float64, device=dev); r['worst_col_decode_bad'] = int((col != Kd[kv, :, tt]).sum())
    r['worst_dot_from_decoded'] = float((q[rr].double() * col).sum())
    res[f'BHkv{BHkv}_R{R}_T{T}'] = r; print(BHkv, R, T, r, flush=True)
json.dump(res, open(out, 'w'), indent=1)
