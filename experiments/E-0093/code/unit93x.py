"""E-0093 step 6 CPU unit test of engine93x's packed storage (run with TRITON_INTERPRET=1 on CPU, or on a GPU with --device cuda).
 U1 pack layout: for bits {2,3,4,8} x groups {32,128}: unpacking the words gives back the codes exactly; for {2,4,8} the words equal
    kivi_packed.quantize_and_pack_last_dim (= engine93's layout) bitwise.
 U2 mixed per-layer K / V bits (4 layers: (3,3) (2,4) (8,2) (4,8)): raw K / V stored through Engine._store_raw, then the packed
    attention kernel vs an fp64 reference on the dequantized values (independently recomputed), 3 rows of lengths 300 / 700 / 1030.
 U3 row alone (B = 1) vs in the batch of 3: bitwise.
  python unit93x.py --out <json> [--device cpu|cuda]"""
import argparse, json, os, sys, types
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu'); a = ap.parse_args()
import engine93x as X
from model.kv_rotation import hadamard
from model.tf5.kivi_packed import quantize_and_pack_last_dim
dev = a.device; torch.manual_seed(93); res = dict(U1=[], U2=[], U3=[])
# ---- U1
for b in (2, 3, 4, 8):
    for g in (32, 128):
        x = torch.randn(2, 8, 128, 256, device=dev, dtype=torch.bfloat16)
        q, sc, mn = X.quant_codes(x, g, b); nw = X.wpw(b); w = X.pack_words(q.reshape(2, 8, 128 * 2, 128), b, nw)
        pf = 32 // b; sh = torch.arange(0, pf * b, b, device=dev, dtype=torch.int32)
        un = ((w[..., None] >> sh) & ((1 << b) - 1)).reshape(2, 8, 256, nw * pf)[..., :128].reshape(2, 8, 128, 256)
        r = dict(bits=b, group=g, words_per_128=nw, roundtrip_exact=bool(torch.equal(un, q)))
        if b != 3:
            c0, s0, m0 = quantize_and_pack_last_dim(x, g, b)
            r['same_as_engine93_layout'] = bool(torch.equal(c0, w.reshape(c0.shape)) and torch.equal(s0, sc) and torch.equal(m0, mn))
        res['U1'].append(r); print('[U1]', r, flush=True)
# ---- U2 / U3
LB = [(3, 3), (2, 4), (8, 2), (4, 8)]; ns = [300, 700, 1030]; nl = len(LB)
def mk(B):
    e = X.Engine.__new__(X.Engine); e.dev = dev; e.mode = 'packed'; e.nl = nl; e.fp = False
    e.kc = types.SimpleNamespace(k_bits=[k for k, _ in LB], v_bits=[v for _, v in LB], k_group_size=[128] * nl, v_group_size=[128] * nl)
    e.H = hadamard(128, dev, torch.bfloat16); e.Hf = e.H.float(); e.alloc(B, max(ns) + 16); return e
KV = [[(torch.randn(8, n, 128, device=dev).bfloat16(), torch.randn(8, n, 128, device=dev).bfloat16()) for n in ns] for _ in range(nl)]
Q = torch.randn(len(ns), 32, 128, device=dev).bfloat16()
eb = mk(len(ns))
for l in range(nl):
    for r, n in enumerate(ns): eb._store_raw(l, r, *KV[l][r], n)
lens = torch.tensor([n - 1 for n in ns], device=dev, dtype=torch.int32); nch = (max(ns) + X.CH - 1) // X.CH
def run(e, rows, l):
    sl = {k: [x[rows] for x in e.P[k]] for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')}
    q = Q[rows]; qr = (q.float().reshape(-1, 128) @ e.Hf).view(q.shape)
    o1, o2 = X.attn_decode_packed(q, qr, lens[rows], dict(e.P, **sl), l, nch)
    return o1 + (o2.reshape(-1, 128) @ e.Hf.T).view(o2.shape)
H = eb.H; H64 = H.double()
def deq(x, g, b):           # independent dequantization (same bf16 arithmetic as the kernel's _deq), rotated domain
    q, sc, mn = X.quant_codes(x, g, b); B_, nh, D, T = x.shape
    y = (q.view(B_, nh, D, T // g, g).float() * sc.float()[..., None]).bfloat16().float() + mn.float()[..., None]
    return y.bfloat16().double().view(B_, nh, D, T)
for l, (kb, vb) in enumerate(LB):
    out = run(eb, slice(0, len(ns)), l)
    for r, n in enumerate(ns):
        k, v = KV[l][r]; fk = 128; kq_end = ((n - 1) // 128) * 128; vq_end = n - 1 - 128
        Ke = k.double().clone(); Ve = v.double().clone()
        if kq_end > fk:
            xk = (k[None, :, fk:kq_end] @ H).transpose(2, 3).contiguous()
            Ke[:, fk:kq_end] = deq(xk.view(1, 8, 128, -1), 128, kb)[0].transpose(1, 2) @ H64.T
        if vq_end > X.SINK:
            xv = (v[None, :, X.SINK:vq_end] @ H).contiguous()
            Ve[:, X.SINK:vq_end] = deq(xv, 128, vb)[0] @ H64.T
        qq = Q[r].double().view(8, 4, 128); s_ = torch.einsum('hgd,htd->hgt', qq, Ke) * 128 ** -0.5
        ref = torch.einsum('hgt,htd->hgd', s_.softmax(-1), Ve).reshape(32, 128)
        err = (out[r].double() - ref).abs().max().item()
        alone = run(eb, slice(r, r + 1), l)[0]
        res['U2'].append(dict(layer=l, kbits=kb, vbits=vb, row=r, n=n, max_abs_err_vs_fp64=err, ref_absmax=ref.abs().max().item()))
        res['U3'].append(dict(layer=l, row=r, alone_vs_batch_bitwise=bool(torch.equal(alone, out[r]))))
        print('[U2]', res['U2'][-1], res['U3'][-1], flush=True)
res['pass'] = all(r['roundtrip_exact'] and r.get('same_as_engine93_layout', True) for r in res['U1']) and all(r['max_abs_err_vs_fp64'] < 1e-4 for r in res['U2']) \
    and all(r['alone_vs_batch_bitwise'] for r in res['U3'])
json.dump(res, open(a.out, 'w'), indent=1); print('[unit93x] pass', res['pass'])
