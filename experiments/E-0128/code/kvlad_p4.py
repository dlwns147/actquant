"""E-0128 p4: KV width LADDER on the vllm121 'M' fake-quant path (one-way demotion by total length t = seq_len).
Stage(t) = #{T_k <= t} (T = switch lengths, increasing). Per-unit (layer, KV head, K / V) qmax tables QMS[l, stage, 4, 2] = 2^w - 1.
decode (query_len 1, s -> e = s + 1): stage(e) > stage(s) and s >= 2G: every group coded before this step (g < s // G - 1, or g < s // G - 2 when s % G == 0) is re-quantized from its stored values at the new width, K and V
  separately and ONLY where that unit's width changed (an unchanged side is not touched); then, if s % G == 0, the newly due group s // G - 2 is coded fresh at stage(e).
  otherwise the newly due group s // G - 2 (s % G == 0, s >= 2G) is coded at stage(e)'s width. prefill (whole prompt, chunking is off): groups < (e - 1) // G - 1 coded at stage(e)'s width.
Group arithmetic = vllm121._fq_group_kv (K per channel over the 128-token group, V per token per 128-channel group; IEEE div, rint, bf16 store).
A ladder with a single stage (T = []) is vllm121._kvq_mix token for token (same arithmetic, same group rule).
install(W_stages, T) AFTER vllm121.install('M', ...)."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vllm111 as V
import vllm121 as V121
from vllm121 import _fq_group_kv

STATS = dict(lad_pre=0, lad_post=0)
LAD = dict(QMS=None, T=None, NST=1)


@triton.jit
def _fq_kv_part(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, dk, dv, G: tl.constexpr, D: tl.constexpr):
    """_fq_group_kv, but K only if dk, V only if dv (same arithmetic)."""
    t = g * G + tl.arange(0, G)
    blk = tl.load(BT + r.to(tl.int64) * bt_stride + t // BS).to(tl.int64)
    off = (t % BS).to(tl.int64)
    d = tl.arange(0, D)
    if dk:
        kp = Kc + blk[:, None] * sKb + off[:, None] * sKt + h * sKh + d[None, :]
        k = tl.load(kp).to(tl.float32)
        mn = tl.min(k, 0); mx = tl.max(k, 0)
        sc = tl.maximum(libdevice.div_rn(mx - mn, qk), 1e-10)
        q = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(k - mn[None, :], sc[None, :])), 0.0), qk)
        tl.store(kp, (q * sc[None, :] + mn[None, :]).to(tl.bfloat16))
    if dv:
        HD: tl.constexpr = D // G
        for c in tl.static_range(HD):
            dc = c * G + tl.arange(0, G)
            vp = Vc + blk[:, None] * sVb + off[:, None] * sVt + h * sVh + dc[None, :]
            v = tl.load(vp).to(tl.float32)
            vmn = tl.min(v, 1); vmx = tl.max(v, 1)
            vs = tl.maximum(libdevice.div_rn(vmx - vmn, qv), 1e-10)
            vq = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(v - vmn[:, None], vs[:, None])), 0.0), qv)
            tl.store(vp, (vq * vs[:, None] + vmn[:, None]).to(tl.bfloat16))


@triton.jit
def _stg(t, TT, NT: tl.constexpr):
    s = 0
    for i in tl.static_range(NT):
        s += (t >= tl.load(TT + i)).to(tl.int32)
    return s


@triton.jit
def _kvq_lad(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, QMS, TT, NT: tl.constexpr, MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        sn = _stg(e, TT, NT)
        qkn = tl.load(QMS + (sn * 4 + h) * 2); qvn = tl.load(QMS + (sn * 4 + h) * 2 + 1)
        if MODE == 0:
            if ql == 1:
                so = _stg(s, TT, NT)
                if (sn != so) & (s >= 2 * G):
                    qko = tl.load(QMS + (so * 4 + h) * 2); qvo = tl.load(QMS + (so * 4 + h) * 2 + 1)
                    dk = qkn != qko; dv = qvn != qvo
                    if dk | dv:
                        for g in range(0, s // G - 1 - (s % G == 0).to(tl.int32)):
                            _fq_kv_part(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qkn, qvn, dk, dv, G, D)
                        if h == 0: tl.atomic_add(CNT + 2, 1)
                    if s % G == 0:
                        _fq_group_kv(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qkn, qvn, G, D)
                        if h == 0: tl.atomic_add(CNT, 1)
                elif (s % G == 0) & (s >= 2 * G):
                    _fq_group_kv(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qkn, qvn, G, D)
                    if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                hi = (e - 1) // G - 1
                lo = 0
                if s > 0: lo = (s - 1) // G - 1
                for g in range(lo, hi):
                    _fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qkn, qvn, G, D)
                    if h == 0: tl.atomic_add(CNT + 1, 1)


def kv_fq(impl, kv_cache, md, mode, nkv, D):
    K, Vv = V.kv_views(impl, kv_cache, nkv, D)
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]; dev = kv_cache.device
    if dev not in V._CNT: V._CNT[dev] = (torch.zeros(3, dtype=torch.int64, device=dev), {})
    cnt, nrs = V._CNT[dev]
    if R not in nrs: nrs[R] = torch.tensor([R], dtype=torch.int32, device=dev)
    l = V._att_l(impl)
    _kvq_lad[(R, nkv)](K, Vv, bt, qsl, sl, nrs[R], bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2),
                       cnt, LAD['QMS'][l], LAD['TT'], NT=len(LAD['T']), MODE=mode, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
    STATS['lad_post' if mode else 'lad_pre'] += 1


def install(W_stages, T):
    """W_stages: list of W [8][4][2] (stage 0 first; widths only go down); T[k-1] = switch length of stage k."""
    assert len(W_stages) == len(T) + 1 and list(T) == sorted(T)
    Wt = torch.tensor(W_stages, dtype=torch.float32)                            # [NST, 8, 4, 2]
    assert (Wt[1:] <= Wt[:-1]).all(), 'KV width goes up'
    LAD['QMS'] = (2.0 ** Wt - 1.0).permute(1, 0, 2, 3).contiguous().cuda()      # [8, NST, 4, 2]
    LAD['T'] = [int(t) for t in T]; LAD['TT'] = torch.tensor(LAD['T'] or [0], dtype=torch.int32).cuda(); LAD['NST'] = len(W_stages)
    V.kv_fq = kv_fq
    print(f'[kvlad_p4] KV ladder {len(W_stages)} stages T {LAD["T"]}', flush=True)
