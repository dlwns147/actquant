"""E-0163 FROZEN REFERENCE (sha256 recorded in results/reference.md). GGA + PureWrite-S8 decode step with STATE (O) AND QUEUE KEPT APART.
Follows StateQuant @71d6db63fa5d330dc21c296764c133f47ca20929 (/SSD/actquant_rloop/E-0054/StateQuant):
  methods_ext/gga.py  PureWrite._A, fp8_vec, PureWrite.step / prepare / output_delta
  kernels/_stepquant_triton.py  _fit_parts (the repository CUDA fit; launched here exactly as `fit()` launches it: num_warps 8, default fp fusion)
The decisive rounding is the repository's TRITON fit (P). The torch fit (T, step_quant.fit) is used only as a locator in the analysis.
No import from any engine file. Slow, plain torch + the repository's own Triton function."""
import sys
sys.path.insert(0, '/SSD/actquant_rloop/E-0054/StateQuant/src')
import torch
import triton
import triton.language as tl
from statequant.kernels._stepquant_triton import _fit_parts
from statequant.methods_ext.gga import PureWrite, fp8_vec

M_PW = 8
_A = PureWrite._A


@triton.jit
def _parts_kernel(X, RF, CC, ZZ, BITS, W, H, DK, DV: tl.constexpr, DKP: tl.constexpr, DVP: tl.constexpr, GROUP: tl.constexpr, HAS_TWO: tl.constexpr):
    """_stepquant_fit with the same body, but it stores the parts (row-factor tile rf, column factors c, signed levels z) of _fit_parts."""
    pid = tl.program_id(0)
    h = pid % H
    ok = tl.arange(0, DKP)
    ov = tl.arange(0, DVP)
    m = (ok[:, None] < DK) & (ov[None, :] < DV)
    off = pid.to(tl.int64) * DK * DV + ok[:, None] * DV + ov[None, :]
    x = tl.load(X + off, mask=m, other=0.)
    b = tl.load(BITS + h)
    w = tl.load(W + h * DK + ok, mask=ok < DK, other=1.)
    if b == 16:
        return
    if HAS_TWO:
        if b == 2:
            r, rf, c, z = _fit_parts(x, w, m, 3., DK, DV, DKP, DVP, True, GROUP)
            tl.store(RF + off, rf, mask=m); tl.store(ZZ + off, z, mask=m); tl.store(CC + pid * DV + ov, c, mask=ov < DV)
            return
    qmax = tl.exp2((tl.minimum(b, 8) - 1).to(tl.float32)) - 1
    r, rf, c, z = _fit_parts(x, w, m, qmax, DK, DV, DKP, DVP, False, GROUP)
    tl.store(RF + off, rf, mask=m); tl.store(ZZ + off, z, mask=m); tl.store(CC + pid * DV + ov, c, mask=ov < DV)


def fit_parts(x, bits, w, group=32):
    """x [B, H, K, V] fp32; bits [H] int32 cuda; w [H, K] fp32 -> (decoded, rf [B,H,K,V], c [B,H,V], z [B,H,K,V]); pivots (16) -> fp16 cast, parts 0; width 32 untouched (not part of the call)."""
    B, H, DK, DV = x.shape
    x = x.float().contiguous(); rf = torch.zeros_like(x); zz = torch.zeros_like(x); cc = torch.zeros(B, H, DV, device=x.device)
    has_two = bool((bits == 2).any())
    DKP, DVP = triton.next_power_of_2(DK), max(triton.next_power_of_2(DV), group)
    _parts_kernel[(B * H,)](x, rf, cc, zz, bits.int().contiguous(), w.float().contiguous(), H, DK, DV, DKP=DKP, DVP=DVP, GROUP=group, HAS_TWO=has_two, num_warps=8 if DKP * DVP >= 128 * 128 else 4)
    dec = (rf * cc[:, :, None, :]) * zz
    piv = (bits == 16)[None, :, None, None]
    dec = torch.where(piv, x.half().float(), dec)
    return dec, rf, cc, zz


def enc8(x):
    """fp8_vec of the repository, also returning codes (e4m3 bits) and scale; asserts nothing: self-check in selftest()."""
    amax = x.abs().amax(-1, keepdim=True); sc = amax / torch.full_like(amax, 448.)
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    c8 = (x / safe).clamp(-448., 448.).to(torch.float8_e4m3fn)
    xh = torch.where(sc > 0, c8.float() * safe, torch.zeros_like(x))
    return xh, c8.view(torch.uint8), torch.where(sc > 0, sc, torch.zeros_like(sc))[..., 0]


def gates(A_log, a, b, dt_bias):
    """g = -exp(A_log) softplus(a + dt_bias) (fp32 torch), beta = sigmoid(b) fp32, a_dec = exp(g) (torch)."""
    g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float()); beta = b.float().sigmoid()
    return g, beta, g.exp()


def norm_qk(q, k, K, H):
    """l2 norm eps 1e-6 in fp32 torch (1/sqrt(sum+1e-6), IEEE), q scaled by K^-0.5; heads repeated GQA."""
    qf = q.float(); kf = k.float()
    qf = qf * (1.0 / torch.sqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)) * K ** -0.5
    kf = kf * (1.0 / torch.sqrt((kf * kf).sum(-1, keepdim=True) + 1e-6))
    rep = H // qf.shape[1]
    return qf.repeat_interleave(rep, 1), kf.repeat_interleave(rep, 1)


def step(O, Pq, Vq, q, k, v, g, beta, bits, w, full=True):
    """one decode step from decoded O [N,H,K,V] and queue Pq, Vq [N,M,H,K|V] (decoded fp32, oldest slot first; zero scale slots = zero).
    q, k [N,HK,K] bf16, v [N,H,V] bf16, g beta [N,H].  Returns dict with every stage."""
    N, H, K, V = O.shape; M = Pq.shape[1]
    qf, kf = norm_qk(q, k, K, H); vf = v.float(); a = g.exp(); bk = beta[..., None] * kf
    AO = _A(O, kf, beta, a)
    Pj = [Pq[:, j] for j in range(M)]                                                                           # [N,H,K]
    Ap = [_A(Pj[j], kf, beta, a) for j in range(M)]
    Rr = [enc8(x) for x in Ap]                                                                                  # (decoded, codes, scale)
    Vj = [Vq[:, j] for j in range(M)]
    Om = AO + Rr[0][0][..., None] * Vj[0][..., None, :]                                                         # oldest slot popped (queue full; empty slots are zero)
    On, rf, cc, zz = fit_parts(Om, bits, w)
    pc = enc8(bk); vc = enc8(vf)
    new = bk[..., None] * vf[..., None, :]
    piv = (bits == 16)[None, :, None, None]
    On = torch.where(piv, (AO + new).half().float(), On)
    # output (PureWrite.step as in E-0160 steprec): o = (A O)^T q + (bk.q) v + sum_j (R_j.q) V_j
    o = torch.einsum('nhkv,nhk->nhv', AO, qf) + (bk * qf).sum(-1, keepdim=True) * vf
    for r, vj in zip(Rr, Vj): o = o + (r[0] * qf).sum(-1, keepdim=True) * vj
    out = dict(qf=qf, kf=kf, a=a, bk=bk, AO=AO, Ap=Ap, Rr=Rr, Om=Om, On=On, rf=rf, cc=cc, zz=zz, pc=pc, vc=vc, o=o)
    return out


def selftest(dev='cuda'):
    """frozen self-checks: fit_parts reproduces the repository fit() bit for bit; enc8 reproduces fp8_vec bit for bit."""
    from statequant.kernels._stepquant_triton import fit as fit_P
    g = torch.Generator(device=dev).manual_seed(7)
    bits = torch.tensor([2, 3, 4, 6, 8, 16] * 5 + [2, 4], dtype=torch.int32, device=dev)[:32]; H = 32
    w = torch.rand(H, 128, device=dev, generator=g) + 0.5
    x = torch.randn(3, H, 128, 128, device=dev, generator=g) * torch.rand(3, H, 1, 1, device=dev, generator=g)
    d1 = fit_P(x, bits, w); d2 = fit_parts(x, bits, w)[0]
    y = torch.randn(5, 7, 128, device=dev, generator=g) * 3
    xh = enc8(y)[0]; xr = fp8_vec(y)
    return int((d1 != d2).sum()), int((xh != xr).sum())
