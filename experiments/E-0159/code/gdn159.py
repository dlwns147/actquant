"""E-0159: prompt-end encode of a packed GDN state from a dense fp32 state tile (width 2 / 3 / 4 / 6 / 8 / 16 / 32), same arithmetic as the scored fq125 MODE 0
(whole-tile row sums, FD = reciprocal products when FD=1), codes written through gdn126s._pack (so width 3 uses the new 8-codes-per-3-bytes layout).
S0 layout = vLLM ssm_state [R, H, V, K]; the packed tile is S0[r, h].T = [K, V]."""
import torch
import triton
import triton.language as tl
from gdn98k import _half
import gdn126s as G
import gdn126 as G0
import packed98 as P


@triton.jit
def _ini(S0, META, CODES, C32, AUX, AUX32, NB, NA, HL, Wt, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, FD: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC)
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); vv = tl.arange(0, V)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co
    sbase = (r * H + h).to(tl.int64) * K * V
    w = tl.load(Wt + h * K + kk)
    if BC == 32:
        a32 = abase // 2
        x = tl.load(S0 + sbase + kk[:, None] + vv[None, :] * K)
        tl.store(AUX32 + a32 + kk[:, None] * V + vv[None, :], x)
    elif BC == 16:
        x = tl.load(S0 + sbase + kk[:, None] + vv[None, :] * K)
        tl.store(AUX + abase + kk[:, None] * V + vv[None, :], x.to(tl.float16))
    elif BC == 2:
        for cb in range(0, V // 32):
            cc_ = cb * 32 + tl.arange(0, 32)
            x = tl.load(S0 + sbase + kk[:, None] + cc_[None, :] * K)
            G._enc(x, w, x, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, 32, BC, FD, 0, 0, 0)
    else:
        x = tl.load(S0 + sbase + kk[:, None] + vv[None, :] * K)
        mf = tl.sum(tl.abs(x), 1) * (1.0 / V)
        rf = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mf, 1e-20), w)))
        G._enc(x, w, rf, CODES, C32, AUX, cbase, abase, kk, vv, 0, K, V, V, BC, FD, 0, 0, 0)


def init_state(S0, L, d, FD=1, NW=8):
    """S0 [R, H, V, K] fp32 (cuda) -> fills d['codes'], d['aux'] (queue zero)."""
    R, H, V, K = S0.shape
    a32 = d['aux'].view(torch.float32)
    for c, hl in L.xcls:
        nc = hl.numel()
        _ini[(R * nc,)](S0, L.meta, d['codes'], a32, d['aux'], a32, L.NB, L.NA, hl, L.w, H=H, K=K, V=V, NC=nc, BC=c, FD=FD, num_warps=NW, enable_fp_fusion=False)


def new_state(L, R, dev, M=8, H=32, K=128, V=128):
    return dict(codes=torch.zeros(R, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(R, L.NA, dtype=torch.float16, device=dev),
                qp=torch.zeros(R, M, H, K, dtype=torch.uint8, device=dev), qps=torch.zeros(R, M, H, dtype=torch.float32, device=dev),
                qv=torch.zeros(R, M, H, V, dtype=torch.uint8, device=dev), qvs=torch.zeros(R, M, H, dtype=torch.float32, device=dev))


def dense_O(L, d, K=128, V=128):
    """decoded O [R, H, K, V] (no queue) from the packed layout, torch."""
    R = d['codes'].shape[0]; out = torch.zeros(R, len(L.heads), K, V, device=d['codes'].device)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b == 32: out[:, h] = d['aux'][:, ao:ao + na].contiguous().view(torch.float32).reshape(R, K, V); continue
        if b == 16: out[:, h] = d['aux'][:, ao:ao + na].float().reshape(R, K, V); continue
        code = P.unpack_codes(d['codes'][:, co:co + nb].reshape(R, K, -1), b).float()
        z = code * 2 - 3 if b == 2 else code - (2 ** (b - 1) - 1)
        nr = K * V // 32 if b == 2 else K
        rr = d['aux'][:, ao:ao + nr].float().reshape(R, K, -1).repeat_interleave(32 if b == 2 else V, -1)
        cc = d['aux'][:, ao + nr:ao + na].float()[:, None, :]
        out[:, h] = (rr * cc) * z
    return out


def dense_logical(L, d, K=128, V=128):
    """O + sum_{s=0..7} P_s V_s^T (slot order, fp32) = the logical state the scored path stores (heads < 16 bit); [R, H, K, V]."""
    O = dense_O(L, d, K, V); M = d['qp'].shape[1]
    for h, (b, *_r) in enumerate(L.heads):
        if b >= 16: continue
        x = O[:, h]
        for s in range(M):
            Pp = d['qp'][:, s, h].view(torch.float8_e4m3fn).float() * d['qps'][:, s, h][:, None]
            Vv = d['qv'][:, s, h].view(torch.float8_e4m3fn).float() * d['qvs'][:, s, h][:, None]
            x = x + Pp[:, :, None] * Vv[:, None, :]
        O[:, h] = x
    return O


def dense_parts(L, d, K=128, V=128):
    """per head (width < 16): stored integer codes z [R, H, K, V] (signed, as decoded), row-factor tile rr [R, H, K, V] (fp16 values as fp32, broadcast over V or the 32-group), column factors cc [R, H, V]."""
    R = d['codes'].shape[0]; H = len(L.heads); dev = d['codes'].device
    Z = torch.zeros(R, H, K, V, device=dev); RR = torch.zeros(R, H, K, V, device=dev); CC = torch.zeros(R, H, V, device=dev)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b >= 16: continue
        code = P.unpack_codes(d['codes'][:, co:co + nb].reshape(R, K, -1), b).float()
        Z[:, h] = code * 2 - 3 if b == 2 else code - (2 ** (b - 1) - 1)
        nr = K * V // 32 if b == 2 else K
        RR[:, h] = d['aux'][:, ao:ao + nr].float().reshape(R, K, -1).repeat_interleave(32 if b == 2 else V, -1)
        CC[:, h] = d['aux'][:, ao + nr:ao + na].float()
    return Z, RR, CC
