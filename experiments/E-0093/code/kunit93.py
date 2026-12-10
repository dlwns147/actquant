"""E-0093 step 5 kernel unit test (random tensors, no model): engine93 decode-attention kernels vs an fp64 reference, and
row invariance (the same row alone vs inside a batch of 24 with other lengths / contents) bitwise.
  python kunit93.py --out <json>   (PYTHONPATH incl. E-0093/code, E-0089/code, search_tf5)"""
import argparse, json, sys
import torch
import engine93 as E
from model.tf5.kivi_packed import quantize_and_pack_last_dim as QP
from model.kv_rotation import hadamard
from quant.kivi_utils.new_pack import fake_quant as FQ0
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
torch.manual_seed(0); dev = 'cuda'; res = {}
R, SINK, CH = E.R, E.SINK, E.CH


def ref_attn(q, K, V, n):
    """q (32, 128) ; K / V (8, >=n, 128) fp64 reference over positions [0, n)."""
    out = torch.empty(32, 128, dtype=torch.float64, device=dev)
    for h in range(8):
        s = (q[h * 4:(h + 1) * 4].double() @ K[h, :n].double().T) * 128 ** -0.5
        out[h * 4:(h + 1) * 4] = torch.softmax(s, -1) @ V[h, :n].double()
    return out


# ---- bf16 kernel
TM = 4096; B = 24
K = torch.randn(B, 8, TM, 128, device=dev).to(torch.bfloat16); V = torch.randn_like(K); q = torch.randn(B, 32, 128, device=dev).to(torch.bfloat16)
lens = torch.randint(5, TM - 1, (B,), device=dev, dtype=torch.int32); lens[0] = 1500; lens[1] = 0; lens[2] = CH - 1; lens[3] = CH
nch = (int(lens.max()) + 1 + CH - 1) // CH
o = E.attn_decode(q, lens, K, V, nch)
err = max(float((o[i].double() - ref_attn(q[i], K[i], V[i], int(lens[i]) + 1)).abs().max()) for i in range(B))
inv = []
for i in range(4):
    li = lens[i:i + 1].clone(); n1 = (int(li) + 1 + CH - 1) // CH
    o1 = E.attn_decode(q[i:i + 1], li, K[i:i + 1], V[i:i + 1], n1)
    inv.append(bool(torch.equal(o1[0], o[i])))
# same row at another batch position with different neighbours
perm = torch.randperm(B, device=dev); K2, V2, q2, l2 = K[perm].clone(), V[perm].clone(), q[perm].clone(), lens[perm].clone()
o2 = E.attn_decode(q2, l2, K2, V2, nch); inv_perm = bool(torch.equal(o2, o[perm]))
# change other rows' contents and add a longer row (more chunks in the grid)
K3, V3, l3 = K.clone(), V.clone(), lens.clone(); K3[1:] = torch.randn_like(K3[1:]); l3[5] = TM - 1
o3 = E.attn_decode(q, l3, K3, V3, (TM + CH - 1) // CH); inv_other = bool(torch.equal(o3[0], o[0]))
res['bf16'] = dict(max_abs_err_vs_fp64=err, alone_vs_batch_bitwise=inv, permuted_bitwise=inv_perm, other_rows_changed_bitwise=inv_other)
print(res['bf16'], flush=True)

# ---- packed kernel (2-bit K / V, groups 128) built through the engine's own buffers and rules
class Fake:
    pass
for kb, vb, g in ((2, 2, 128), (4, 4, 128), (2, 2, 32)):
    s = Fake(); s.H = hadamard(128, dev, torch.bfloat16); s.Hf = s.H.float(); s._pack = E.Engine._pack
    s.nl = 1; s.Tmax = TM
    P = dict(TMAX=TM, kb=[kb], vb=[vb], kg=[g], vg=[g]); P['fk'] = [-(-SINK // g) * g]
    bf = dict(device=dev, dtype=torch.bfloat16); i32 = dict(device=dev, dtype=torch.int32)
    P['Kq'] = [torch.zeros(B, 8, 128, TM // (32 // kb), **i32)]; P['Ks'] = [torch.zeros(B, 8, 128, TM // g, **bf)]; P['Km'] = [torch.zeros_like(P['Ks'][0])]
    P['Vq'] = [torch.zeros(B, 8, TM, 128 // (32 // vb), **i32)]; P['Vs'] = [torch.zeros(B, 8, TM, 128 // g, **bf)]; P['Vm'] = [torch.zeros_like(P['Vs'][0])]
    P['Ksk'] = [torch.zeros(B, 8, R, 128, **bf)]; P['Krg'] = [torch.zeros(B, 8, R, 128, **bf)]; P['Vsk'] = [torch.zeros(B, 8, 16, 128, **bf)]; P['Vrg'] = [torch.zeros(B, 8, 2 * R, 128, **bf)]
    s.P = P; s._qk_group = lambda l, r, a, x, s=s: E.Engine._qk_group(s, l, r, a, x)
    for r in range(B):
        n = int(lens[r]) + 1; k, v = K[r], V[r]; f = P['fk'][0]
        # fill exactly as Engine.prefill does for n tokens (positions 0..n-1), the kernel then attends [0, n-1]
        n0 = n - 1     # prefill holds positions [0, n0); position n0 is the "current" token, written like a decode step
        P['Ksk'][0][r, :, :min(f, n0)] = k[:, :min(f, n0)]; kq_end = (n0 // R) * R
        for a_ in range(0, kq_end, R):
            f0 = f if a_ == 0 else 0; s._qk_group(0, r, a_, k[None, :, a_ + f0:a_ + R])
        for t in range(kq_end, n0): P['Krg'][0][r, :, t % R] = k[:, t]
        P['Vsk'][0][r, :, :min(SINK, n0)] = v[:, :min(SINK, n0)]
        if n0 - R > SINK:
            code, sc, mn = QP(v[None, :, SINK:n0 - R] @ s.H, g, vb)
            P['Vq'][0][r, :, SINK:n0 - R] = code[0]; P['Vs'][0][r, :, SINK:n0 - R] = sc[0]; P['Vm'][0][r, :, SINK:n0 - R] = mn[0]
        for t in range(max(0, n0 - 2 * R), n0): P['Vrg'][0][r, :, t % (2 * R)] = v[:, t]
        # current token (decode-step writes)
        P['Krg'][0][r, :, n0 % R] = k[:, n0]; P['Vrg'][0][r, :, n0 % (2 * R)] = v[:, n0]
        if n0 < f: P['Ksk'][0][r, :, n0] = k[:, n0]
        if n0 < SINK: P['Vsk'][0][r, :, n0] = v[:, n0]
        # reference K / V as the kernel should see them
        kd = k[:, :n].float().clone(); vd = v[:, :n].float().clone()
        if kq_end > f:
            x = (k[None, :, f:kq_end] @ s.H)[0]                                                    # rotated bf16
            kd[:, f:kq_end] = (FQ0(x[None].contiguous(), g, kb, 'channel')[0].float() @ s.Hf.T)
        if n0 - R > SINK:
            x = (v[None, :, SINK:n0 - R] @ s.H)
            vd[:, SINK:n0 - R] = (FQ0(x.contiguous(), g, vb, 'token')[0].float() @ s.Hf.T)
        s.__dict__.setdefault('ref', {})[r] = (kd, vd)
    qf = q.float(); qr = (qf.reshape(-1, 128) @ s.Hf).view(B, 32, 128)
    o1, o2 = E.attn_decode_packed(q, qr, lens, P, 0, nch)
    o = o1 + (o2.reshape(-1, 128) @ s.Hf.T).view(B, 32, 128)
    errs = []
    for r in range(B):
        kd, vd = s.ref[r]; n = int(lens[r]) + 1
        errs.append(float((o[r].double() - ref_attn(q[r], kd, vd, n)).abs().max()))
    inv = []
    for i in range(4):
        li = lens[i:i + 1].clone(); n1 = (int(li) + 1 + CH - 1) // CH
        Pi = dict(P, **{k_: [x[0][i:i + 1]] for k_, x in P.items() if isinstance(x, list) and torch.is_tensor(x[0])})
        a1, a2 = E.attn_decode_packed(q[i:i + 1], qr[i:i + 1], li, Pi, 0, n1)
        inv.append(bool(torch.equal(a1[0], o1[i]) and torch.equal(a2[0], o2[i])))
    res[f'packed_k{kb}v{vb}g{g}'] = dict(max_abs_err_vs_fp64_of_dequant=max(errs), alone_vs_batch_bitwise=inv)
    print(f'packed k{kb}v{vb}g{g}', res[f'packed_k{kb}v{vb}g{g}'], flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
