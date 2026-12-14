"""E-0126 p6: ablation of engine98t._attn_split_t (where does the time go?). MODE 0 full | 1 unpack only (no dots) | 2 dots only (no loads)
 | 3 K unpack + QK dot only | 4 V unpack + PV dot only (p from constant). Timing only (outputs meaningless for MODE != 0)."""
import os, sys
os.environ.setdefault('E93_MF', '512'); os.environ.setdefault('E98_KVG', '128')
import engine98y                       # noqa: F401
import engine98t as ET, engine98f as EF, packed98 as P, engine98j as EJ
import triton, triton.language as tl, torch, types
from engine98t import _ktv, _vtv

@triton.jit
def _abl(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
         NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
         PREC: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        sink = tl.zeros([D], tl.float32)
        kc = tl.zeros([D, BT], tl.float32) + 0.5; vc = tl.zeros([BT, D], tl.float32) + 0.5
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            if MODE == 1:
                k = _ktv(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
                v = _vtv(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
                sink += tl.sum(k, 1) + tl.sum(v, 0)
            elif MODE == 2:
                s = tl.dot(q, kc, input_precision=PREC) * scale
                mnew = tl.maximum(m, tl.max(s, 1)); p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
                l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, vc, input_precision=PREC); m = mnew
            elif MODE == 3:
                k = _ktv(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
                s = tl.dot(q, k, input_precision=PREC) * scale
                mnew = tl.maximum(m, tl.max(s, 1)); p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
                l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, vc, input_precision=PREC); m = mnew
            else:
                s = tl.dot(q, kc, input_precision=PREC) * scale
                mnew = tl.maximum(m, tl.max(s, 1)); p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
                v = _vtv(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
                l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=PREC); m = mnew
        acc += sink[None, :]
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)

MF, nkv, D, Tc, R_, w = P.MF, 4, 256, 16384, 4, int(sys.argv[1]) if len(sys.argv) > 1 else 2
dev = 'cuda'; torch.manual_seed(0)
e = types.SimpleNamespace(probe={0: dict(kind='static', bk=w, bv=w)}, nkv=nkv, hd=D, dev=dev, capture=None)
Ly = P.ArenaLayer(e, 0, Tc)
for a in (Ly.ak, Ly.av): a.copy_(torch.randint(0, 256, a.shape, dtype=torch.uint8, device=dev))
for role in 'KV':
    for r in range(MF):
        c, mx, mn = Ly.view(r, role, w, Tc); mx.copy_(torch.rand(mx.shape, device=dev).to(torch.bfloat16) + 1); mn.copy_(-torch.rand(mn.shape, device=dev).to(torch.bfloat16))
q = torch.randn(MF, nkv * R_, D, device=dev).contiguous()
dn = torch.full((MF,), 12000, dtype=torch.long, device=dev)
meta = torch.tensor([[w, w, Tc]] * MF, dtype=torch.int32, device=dev)
nsp = 16; nst = nsp
MO = torch.empty(MF * nkv * nst * 16, device=dev); LO = torch.empty_like(MO); OO = torch.empty(MF * nkv * nst * 16, D, device=dev)
ak, av = Ly.ak, Ly.av
for mode in (0, 1, 2, 3, 4):
    f = lambda: _abl[(MF * nkv, nsp)](q, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, dn, MO, LO, OO,
        ak.shape[1] // 4, av.shape[1] // 4, 0.0625, EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nst, NKV=nkv, D=D, R=R_, RP=16, BT=64, SPL=1024, GQ=128, PREC=ET.PREC, MODE=mode, num_warps=8, enable_fp_fusion=False)
    f(); torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); t = torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(10): f()
    t.record(); torch.cuda.synchronize(); print('MODE', mode, f'{s.elapsed_time(t) / 10:.3f} ms', flush=True)
