"""E-0111 exec_1: COPY of E-0110 vllm110.py + arms PK (fp32 state + PM-KVQ-style progressive KV) and LSP (progressive KV + late state switch).
Progressive KV (kv_bits 'P'): per attention layer l, stage thresholds T1 < T2 < T3 (total sequence length incl. prompt; env E111_PK = json
{"bits": [8, 4, 2], "T": {l: [T1, T2, T3]}}); stage(L) = #{T_k < L}, bits = [16, 8, 4, 2][stage]. Groups follow vllm98's KIVI g128 rule (a group is
coded once (g + 2) 128 <= position); at stage 0 nothing is coded (bf16); when a decode step crosses a threshold, EVERY group coded so far (and the
bf16 ones) is re-quantized in place at the new width from its STORED (dequantized) values (PM-KVQ / E-0078: the shrink reads the stored values);
prompt groups are coded once at prompt end at the width of stage(prompt length). Same arithmetic as _fq_group with a run-time qmax.
LSP: the PK cache + vllm110's LS state path (LSTAR = the reservation-derived switch length).

E-0110 docstring: E-0110 exec_1: COPY of E-0098 exec_17 vllm98.py + arm LS (late switch: fp32 state until the sequence length reaches L*, then the live fp32 state is encoded
(GGA@4 plan, empty PW queue) and decoding continues with the codec = K3S5). KV 3 bit g128 throughout. L* = env E110_LSTAR (total tokens incl. the latest sampled
token; 0 = K3S5, huge = K). Everything else unchanged.

Original docstring: E-0098 exec_17 (D-088): stock vLLM (0.35, gs15 venv) + FAKE quantization of the KV cache and the GDN recurrent state that reproduces the
packed engine's values (engine98j KV g128 / engine98k state codecs). install(arm) BEFORE vllm.LLM(...) is built, in the same process
(VLLM_ENABLE_V1_MULTIPROCESSING=0) with cudagraph_mode PIECEWISE (attention and GDN core are splitting ops -> they run eagerly).

KV (arms R / K / K2 / S5 / K3S5 / K2S5 ...): KIVI g128 + Hadamard as score98 / engine98j at E98_KVG = 128.
  - Attention.forward is wrapped: q, k, v are rotated (x.float() @ H -> bf16, H = Sylvester / sqrt(256), hyb93hp.hadamard) before the
    op and the output is rotated back (o.float() @ H^T -> bf16). The paged cache therefore holds the rotated K / V, as the engine's.
  - The backend impl's forward is wrapped by one Triton kernel before and one after the original:
      before (decode rows, query_len 1 at position p): if p % 128 == 0 and p >= 256, group g = p / 128 - 2 is fake-quantized in place;
      after  (prefill rows, query_len > 1 covering [s, e)): every group g with (g + 2) * 128 <= e - 1 not done by an earlier chunk.
    = score98.t_pack at g = 128: position j is packed at sequence length 128 (j // 128) + 256, the prompt's j < tg(L) at join; a query at
    p >= L sees j < tg(p) = ((p - 128) // 128) 128 coded, the rest bf16; prompt queries see everything bf16 (the prompt attends before the
    post kernel). K: per channel over the group's 128 tokens; V: per token over groups of 128 channels. Arithmetic = e61.fq_masked /
    fq_asym (fp32 min / max, scale = max((mx - mn) / qmax, 1e-10), q = rint((x - mn) / scale) clamped, q * scale + mn without FMA, bf16).
State (arms with a state codec): QwenGatedDeltaNetAttention._forward_core is wrapped; its decode recurrence call
  (fused_sigmoid_gating_delta_rule_update, the module global) is replaced for decode rows by exec_15's fused codec step (gdn98k _p1 / _p2
  for S2_GGA_PW / S3_GGA44, _gdn1b for BF16) on per-slot code buffers (codes / aux / PW queue, layout state98f.Layout = the engine's stored
  form), gathered / scattered by vLLM's state slot index. Prefill: vLLM's own chunked kernel in fp32 (full precision inside the prompt), then
  the prompt-end state of each prefill row is encoded (state98f FastStore.enc 'exact' = statecodecs.fit_codes; pivots fp16; PW queue
  empty) = engine join(). vLLM's fp32 ssm_state slot is not read again for that row.
  g = -exp(A_log) softplus(a + dt_bias) (fp32), beta = sigmoid(b) (bf16), as HF Qwen3.5 before torch_recurrent_gated_delta_rule.
Stats: STATS (calls of each path) and CHECK hooks (check_kv / check_state) for the oracle test (test98v.py)."""
import math, os, sys, types
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KVG = 128
CFG = dict(kv_bits=None, state=None, rot=False, arm=None)
LSTAR = int(float(os.environ.get('E111_LSTAR', os.environ.get('E110_LSTAR', '0'))))
import json as _json
PK = _json.loads(os.environ.get('E111_PK', '{}'))
STATS = dict(ls_switch_decode=0, ls_switch_prefill=0, ls_mixed_steps=0, attn_pre=0, attn_post=0, gdn_dec=0, gdn_dec_rows=0, gdn_prefill_enc=0, gdn_prefill_rows=0, rot=0)
ARMS = {'A0': (None, None), 'R': (4, None), 'K': (3, None), 'K2': (2, None), 'S5': (4, 'S2_GGA_PW'), 'S': (4, 'S3_GGA44'),
        'Sb': (4, 'BF16'), 'K3S5': (3, 'S2_GGA_PW'), 'K2S5': (2, 'S2_GGA_PW'), 'K3Sb': (3, 'BF16'), 'K2Sb': (2, 'BF16'),
        'S5f': (None, 'S2_GGA_PW'), 'LS': (3, 'S2_GGA_PW'), 'PK': ('P', None), 'LSP': ('P', 'S2_GGA_PW')}                         # S5f: state codec only (bf16 KV), for tests
E67 = os.environ.get('E67', '/SSD/actquant_rloop/work/rloop/experiments/E-0067')


# ============================================================================================== Hadamard
_HM = {}
def hadamard(n, dev):
    k = (n, str(dev))
    if k not in _HM:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HM[k] = (h / math.sqrt(n)).to(device=dev, dtype=torch.float32)
    return _HM[k]


# ============================================================================================== KV fake quant (paged cache, in place)
@triton.jit
def _fq_group(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, BITS: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    qmax = (2 ** BITS - 1) * 1.0
    t = g * G + tl.arange(0, G)
    blk = tl.load(BT + r.to(tl.int64) * bt_stride + t // BS).to(tl.int64)
    off = (t % BS).to(tl.int64)
    d = tl.arange(0, D)
    kp = Kc + blk[:, None] * sKb + off[:, None] * sKt + h * sKh + d[None, :]
    k = tl.load(kp).to(tl.float32)                                       # [G tokens, D channels]
    mn = tl.min(k, 0); mx = tl.max(k, 0)                                  # per channel over the group's tokens
    sc = tl.maximum(libdevice.div_rn(mx - mn, qmax), 1e-10)
    q = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(k - mn[None, :], sc[None, :])), 0.0), qmax)
    tl.store(kp, (q * sc[None, :] + mn[None, :]).to(tl.bfloat16))
    HD: tl.constexpr = D // G
    for c in tl.static_range(HD):                                         # V: per token, groups of G channels
        dc = c * G + tl.arange(0, G)
        vp = Vc + blk[:, None] * sVb + off[:, None] * sVt + h * sVh + dc[None, :]
        v = tl.load(vp).to(tl.float32)
        vmn = tl.min(v, 1); vmx = tl.max(v, 1)
        vs = tl.maximum(libdevice.div_rn(vmx - vmn, qmax), 1e-10)
        vq = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(v - vmn[:, None], vs[:, None])), 0.0), qmax)
        tl.store(vp, (vq * vs[:, None] + vmn[:, None]).to(tl.bfloat16))


@triton.jit
def _kvq(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT,
         MODE: tl.constexpr, BITS: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        if MODE == 0:
            if (ql == 1) & (s % G == 0) & (s >= 2 * G):
                _fq_group(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, BITS, G, D)
                if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                hi = (e - 1) // G - 1                                    # groups g < hi: (g + 2) G <= e - 1
                lo = 0
                if s > 0: lo = (s - 1) // G - 1                          # done by the previous chunk
                for g in range(lo, hi):
                    _fq_group(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, BITS, G, D)
                    if h == 0: tl.atomic_add(CNT + 1, 1)


@triton.jit
def _fq_group_rt(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qmax, G: tl.constexpr, D: tl.constexpr):
    """= _fq_group with a run-time qmax (progressive KV)."""
    t = g * G + tl.arange(0, G)
    blk = tl.load(BT + r.to(tl.int64) * bt_stride + t // BS).to(tl.int64)
    off = (t % BS).to(tl.int64)
    d = tl.arange(0, D)
    kp = Kc + blk[:, None] * sKb + off[:, None] * sKt + h * sKh + d[None, :]
    k = tl.load(kp).to(tl.float32)
    mn = tl.min(k, 0); mx = tl.max(k, 0)
    sc = tl.maximum(libdevice.div_rn(mx - mn, qmax), 1e-10)
    q = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(k - mn[None, :], sc[None, :])), 0.0), qmax)
    tl.store(kp, (q * sc[None, :] + mn[None, :]).to(tl.bfloat16))
    HD: tl.constexpr = D // G
    for c in tl.static_range(HD):
        dc = c * G + tl.arange(0, G)
        vp = Vc + blk[:, None] * sVb + off[:, None] * sVt + h * sVh + dc[None, :]
        v = tl.load(vp).to(tl.float32)
        vmn = tl.min(v, 1); vmx = tl.max(v, 1)
        vs = tl.maximum(libdevice.div_rn(vmx - vmn, qmax), 1e-10)
        vq = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(v - vmn[:, None], vs[:, None])), 0.0), qmax)
        tl.store(vp, (vq * vs[:, None] + vmn[:, None]).to(tl.bfloat16))


@triton.jit
def _stage(L, T1, T2, T3):
    return (L > T1).to(tl.int32) + (L > T2).to(tl.int32) + (L > T3).to(tl.int32)


@triton.jit
def _qmax_of(st, B1, B2, B3):
    b = tl.where(st == 1, B1, tl.where(st == 2, B2, B3))
    return ((1 << b) - 1).to(tl.float32)


@triton.jit
def _kvq_prog(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, T1, T2, T3, B1, B2, B3,
              MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """progressive KV. decode (MODE 0, query_len 1 at position s, new length e = s + 1): if stage(e) != stage(s) (> 0) every group g < N(s) =
    s // G - 1 (s >= 2G) is re-quantized at the new width; else the newly due group s / G - 2 (s % G == 0, s >= 2G) is coded if stage > 0.
    prefill (MODE 1, whole prompt [0, e)): groups g < (e - 1) // G - 1 coded at stage(e)'s width."""
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        if MODE == 0:
            if ql == 1:
                sn = _stage(e, T1, T2, T3); so = _stage(s, T1, T2, T3)
                if sn > 0:
                    qm = _qmax_of(sn, B1, B2, B3)
                    if (sn != so) & (s >= 2 * G):
                        for g in range(0, s // G - 1):
                            _fq_group_rt(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT + 2, 1)
                    elif (s % G == 0) & (s >= 2 * G):
                        _fq_group_rt(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                sn = _stage(e, T1, T2, T3)
                if sn > 0:
                    qm = _qmax_of(sn, B1, B2, B3)
                    hi = (e - 1) // G - 1
                    lo = 0
                    if s > 0: lo = hi        # chunked prompt continuation: not supported (run111 prefills whole prompts); skip
                    for g in range(lo, hi):
                        _fq_group_rt(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qm, G, D)
                        if h == 0: tl.atomic_add(CNT + 1, 1)


def kv_views(impl, kv_cache, nkv, D):
    """-> K, V views [num_blocks, block_size, nkv, D] of the backend's cache tensor."""
    n = type(impl).__name__
    if kv_cache.dim() == 5 and kv_cache.shape[0] == 2:                    # FlashAttention-style [2, nb, bs, h, d]
        K, V = kv_cache[0], kv_cache[1]
    elif kv_cache.dim() == 5 and kv_cache.shape[1] == 2:                  # FlashInfer-style [nb, 2, bs, h, d]
        K, V = kv_cache[:, 0], kv_cache[:, 1]
    elif kv_cache.dim() == 4 and kv_cache.shape[-1] == 2 * D:             # Triton [nb, h, bs, 2d]
        K, V = kv_cache[..., :D].transpose(1, 2), kv_cache[..., D:].transpose(1, 2)
    else: raise RuntimeError(f'unknown kv cache layout {n} {tuple(kv_cache.shape)}')
    assert K.shape[2] == nkv and K.shape[3] == D and K.stride(3) == 1 and V.stride(3) == 1, (n, K.shape, K.stride())
    return K, V


_CNT = {}
def kv_fq(impl, kv_cache, md, mode, nkv, D):
    K, V = kv_views(impl, kv_cache, nkv, D)
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]
    dev = kv_cache.device
    if dev not in _CNT: _CNT[dev] = (torch.zeros(3, dtype=torch.int64, device=dev), {})
    cnt, nrs = _CNT[dev]
    if R not in nrs: nrs[R] = torch.tensor([R], dtype=torch.int32, device=dev)
    nr = getattr(md, 'num_reqs', None)
    nrt = nrs[R]
    if CFG['kv_bits'] == 'P':
        l = _att_l(impl); T = PK['T'][str(l)]; b = PK['bits']
        _kvq_prog[(R, nkv)](K, V, bt, qsl, sl, nrt, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), V.stride(0), V.stride(1), V.stride(2),
                            cnt, int(T[0]), int(T[1]), int(T[2]), int(b[0]), int(b[1]), int(b[2]), MODE=mode, G=KVG, D=D, num_warps=8, enable_fp_fusion=False)
        return
    _kvq[(R, nkv)](K, V, bt, qsl, sl, nrt, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), V.stride(0), V.stride(1), V.stride(2),
                   cnt, MODE=mode, BITS=CFG['kv_bits'], G=KVG, D=D, num_warps=8, enable_fp_fusion=False)


def _att_l(impl):
    l = getattr(impl, '_e111l', None)
    if l is None: raise RuntimeError('attention layer index not set')
    return l


def fq_reference(x, bits, dim_tokens):
    """torch reference = e61.fq_masked(x[None], bits, 128, -2) (K, dim_tokens=True) / fq_asym(x[None], bits, 128, -1) (V)."""
    xt = x.float().movedim(-2 if dim_tokens else -1, -1); shp = xt.shape; n = shp[-1]
    xg = xt.reshape(*shp[:-1], n // KVG, KVG); mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1; scale = ((mx - mn) / qmax).clamp_min(1e-10)
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    return (q * scale + mn).reshape(shp).movedim(-1, -2 if dim_tokens else -1).to(x.dtype)


# ============================================================================================== state store
def _import_state98f():
    """state98f imports packed98 (the whole HF engine stack) only for its base class / MF: give it a stub so it loads in the vLLM venv."""
    if 'state98f' in sys.modules: return sys.modules['state98f']
    stub = 'packed98' not in sys.modules
    if stub:
        m = types.ModuleType('packed98'); m.StateStore = object; m.MF = 0; sys.modules['packed98'] = m
    import state98f
    return state98f


class Store:
    """per GDN layer j: codes / aux (+ PW queue) [NS, ...] for every vLLM state slot; BF16: x [NS, H, K, V] bf16."""
    def __init__(s, kind, dev):
        s.kind, s.dev = kind, dev; s.L = {}; s.d = {}
        if kind != 'BF16':
            SF = _import_state98f(); s.SF = SF
            plan = torch.load(f'{E67}/results/gga_plan.pt', map_location='cpu')
            assert plan['group'] == 32
            s.plan = plan['plan']; s.keys = sorted(s.plan)
            for j, li in enumerate(s.keys): s.L[j] = SF.Layout(s.plan[li][0], s.plan[li][1], dev)
        s.scr = {}

    def layer(s, j, ssm, H):
        """views into vLLM's own fp32 ssm_state slot bytes (2 MiB per slot and layer, never read by vLLM again after the prompt: decode
        runs our kernels; chunked prefill is off): codes | aux fp16 | PW queue (qp u8 [M, H, 128], qps f32 [M, H], qv, qvs); BF16: x."""
        if j in s.d: return s.d[j]
        NS = ssm.shape[0]; rs = ssm.stride(0) * 4; tot = ssm[0].numel() * 4
        u8 = ssm.view(torch.uint8)
        def reg(o, n): return torch.as_strided(u8, (NS, n), (rs, 1), u8.storage_offset() + o)
        al = lambda x: (x + 255) // 256 * 256
        if s.kind == 'BF16':
            n = H * 128 * 128 * 2; assert n <= tot
            d = dict(x=reg(0, n).view(torch.bfloat16).unflatten(-1, (H, 128, 128)))
        else:
            L = s.L[j]; assert L.H == H, (L.H, H)
            o = 0; d = dict(codes=reg(o, L.NB)); o = al(o + L.NB)
            d['aux'] = reg(o, 2 * L.NA).view(torch.float16); o = al(o + 2 * L.NA)
            if s.kind == 'S2_GGA_PW':
                M = s.SF.M_PW
                d['qp'] = reg(o, M * H * 128).unflatten(-1, (M, H, 128)); o = al(o + M * H * 128)
                d['qps'] = reg(o, M * H * 4).view(torch.float32).unflatten(-1, (M, H)); o = al(o + M * H * 4)
                d['qv'] = reg(o, M * H * 128).unflatten(-1, (M, H, 128)); o = al(o + M * H * 128)
                d['qvs'] = reg(o, M * H * 4).view(torch.float32).unflatten(-1, (M, H)); o = al(o + M * H * 4)
            assert o <= tot, (o, tot)
            s.bytes = getattr(s, 'bytes', {}); s.bytes[j] = o
        s.d[j] = d; return d

    def scratch(s, name, shape, dtype=torch.float32):
        n = math.prod(shape); b = s.scr.get(name)
        if b is None or b.numel() < n or b.dtype != dtype:
            b = torch.zeros(max(n, 1), dtype=dtype, device=s.dev); s.scr[name] = b
        return b[:n].view(shape)


ST = dict(store=None, cur=None)


def gdn_decode(q, k, v, g, beta, idx, j):
    """one-token GDN step + codec for rows idx (vLLM state slots). q / k [N, Hk, 128], v [N, H, 128] bf16, g fp32 [N, H], beta [N, H].
    -> o [N, H, 128] (v dtype). The kernels / launch are engine98k.FastStoreK._fused (E98K_KER = 4) with m = N rows gathered."""
    import gdn98k as GK
    st = ST['store']; N, Hk, DK = k.shape; Hh, DV = v.shape[1], v.shape[2]
    d = st.layer(j, ST['ssm'][j], Hh)
    qc = q.reshape(N * Hk, DK).contiguous(); kc = k.reshape(N * Hk, DK).contiguous(); vc = v.reshape(N * Hh, DV).contiguous()
    gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
    o = torch.empty(N * Hh, DV, dtype=v.dtype, device=v.device)
    ix = idx.long()
    if st.kind == 'BF16':
        x = d['x'].index_select(0, ix)
        GK._gdn1b[(N * Hh, DV // 32)](qc, kc, vc, gc, bc, x, o, DK ** -0.5, H=Hh, HK=Hk, REP=Hh // Hk, DK=DK, DV=DV, BV=32, L2=True, num_warps=4)
        d['x'].index_copy_(0, ix, x)
        return o.view(N, Hh, DV)
    SF = st.SF; L = st.L[j]; pw = 'qp' in d
    sub = {n: t.index_select(0, ix) for n, t in d.items()}
    qa = (sub['qp'], sub['qps'], sub['qv'], sub['qvs']) if pw else (sub['codes'],) * 4
    nbk = DV // 32; MM = SF.M_PW if pw else 0
    X = st.scratch('X', (N * Hh, DK, DV)); ps = st.scratch('ps', (N * Hh, nbk, DK))
    qn = st.scratch('qn', (N * Hh, SF.M_PW, DK), torch.uint8); qns = st.scratch('qns', (N * Hh, SF.M_PW))
    GK._p1[(N * Hh, nbk)](qc, kc, vc, gc, bc, o, L.meta, sub['codes'], sub['aux'], L.NB, L.NA, *qa, X, ps, qn, qns, o, o, o, DK ** -0.5,
                          H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=True, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
    GK._p2[(N * Hh, nbk)](kc, vc, bc, L.meta, L.w, sub['codes'], sub['aux'], L.NB, L.NA, *qa, X, ps, qn, qns,
                          H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=True, CB=32, num_warps=4, enable_fp_fusion=False)
    for n, t in sub.items(): d[n].index_copy_(0, ix, t)
    return o.view(N, Hh, DV)


def gdn_prefill_encode(ssm_state, idx, j):
    """prompt-end state (fp32, vLLM slot idx; vLLM stores [H, V, K], the engine / codec [H, K, V]) -> the store (engine join(): fit_codes codes, pivots fp16, PW queue empty)."""
    st = ST['store']; ix = idx.long(); x = ssm_state.index_select(0, ix).float().transpose(-1, -2).contiguous()   # vLLM [H, V, K] -> [H, K, V]
    d = st.layer(j, ssm_state, x.shape[1])
    if st.kind == 'BF16':
        d['x'].index_copy_(0, ix, x.to(torch.bfloat16)); return
    sub = dict(codes=torch.zeros(len(ix), *d['codes'].shape[1:], dtype=d['codes'].dtype, device=x.device),
               aux=torch.zeros(len(ix), *d['aux'].shape[1:], dtype=d['aux'].dtype, device=x.device))
    st.SF.FastStore.enc(_EncSelf(st, j), j, sub, x, x)
    d['codes'].index_copy_(0, ix, sub['codes']); d['aux'].index_copy_(0, ix, sub['aux'])
    if 'qp' in d:
        for n in ('qp', 'qps', 'qv', 'qvs'): d[n].index_fill_(0, ix, 0)


class _EncSelf:
    """the attributes FastStore.enc reads from its self."""
    def __init__(s, st, j): s.lay = st.L


def decode_store(j, idx):
    """-> (logical, O) rows [n, H, K, V] fp32 of the store (tests), via state98f._dec; without a queue both are the decoded codes."""
    st = ST['store']; SF = st.SF; L = st.L[j]; d = st.d[j]; ix = idx.long(); n = len(ix)
    sub = {k: t.index_select(0, ix).contiguous() for k, t in d.items()}
    out = torch.zeros(n, L.H, 128, 128, device=st.dev); out2 = torch.zeros_like(out)
    if 'qp' in sub:
        SF._dec[(n * L.H,)](sub['codes'], sub['aux'], L.meta, out, out2, sub['qp'], sub['qps'], sub['qv'], sub['qvs'], L.NB, L.NA, H=L.H, K=128, V=128, M=SF.M_PW, num_warps=8, enable_fp_fusion=False)
        return out, out2                                  # state98f._dec(out, outo): out = logical O + sum p v^T, out2 = O (in that order)
    SF._dec[(n * L.H,)](sub['codes'], sub['aux'], L.meta, out, out, sub['codes'], sub['codes'], sub['codes'], sub['codes'], L.NB, L.NA, H=L.H, K=128, V=128, M=0, num_warps=8, enable_fp_fusion=False)
    return out, out


# ============================================================================================== install
HOOKS = dict(kv_post=None, gdn_after=None)          # test callbacks


def install(arm):
    kv_bits, state = ARMS[arm]
    CFG.update(kv_bits=kv_bits, state=state, rot=kv_bits is not None, arm=arm)
    os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
    from vllm.model_executor.layers.attention import Attention
    if CFG['rot'] and not getattr(Attention, '_e98', False):
        of = Attention.forward
        def fwd(self, query, key, value, output_shape=None, output_dtype=None):
            D = self.head_size
            H = getattr(self, '_e98H', None)
            if H is None or key is None:
                return of(self, query, key, value, output_shape=output_shape, output_dtype=output_dtype)
            dt = query.dtype
            q = (query.reshape(-1, D).float() @ H).to(dt).view(query.shape)
            k = (key.reshape(-1, D).float() @ H).to(dt).view(key.shape)
            v = (value.reshape(-1, D).float() @ H).to(dt).view(value.shape)
            out = of(self, q, k, v, output_shape=output_shape, output_dtype=output_dtype)
            return (out.reshape(-1, D).float() @ H.t()).to(out.dtype).view(out.shape)
        oi = Attention.__init__
        def init(self, *a, **kw):
            oi(self, *a, **kw)
            if self.head_size == 256: self._e98H = hadamard(256, torch.device('cuda', torch.cuda.current_device()))
        Attention.forward = fwd; Attention.__init__ = init; Attention._e98 = True
    _patch_sched()
    if kv_bits is not None:
        _patch_impls()
    if state is not None:
        _patch_gdn()


def _patch_impls():
    import importlib
    for mod, cls in (('vllm.v1.attention.backends.flash_attn', 'FlashAttentionImpl'), ('vllm.v1.attention.backends.triton_attn', 'TritonAttentionImpl'),
                     ('vllm.v1.attention.backends.flashinfer', 'FlashInferImpl')):
        try: C = getattr(importlib.import_module(mod), cls)
        except Exception as e: print(f'[vllm98] no {mod}.{cls}: {type(e).__name__}', flush=True); continue
        if getattr(C, '_e98', False): continue
        of = C.forward
        def fwd(self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None, _of=of, **kw):
            if attn_metadata is None or CFG['kv_bits'] is None or kv_cache.numel() == 0:
                return _of(self, layer, query, key, value, kv_cache, attn_metadata, output=output, output_scale=output_scale, output_block_scale=output_block_scale, **kw)
            D = self.head_size; nkv = self.num_kv_heads
            if getattr(self, '_e111l', None) is None: self._e111l = _att_index(layer)
            kv_fq(self, kv_cache, attn_metadata, 0, nkv, D); STATS['attn_pre'] += 1
            r = _of(self, layer, query, key, value, kv_cache, attn_metadata, output=output, output_scale=output_scale, output_block_scale=output_block_scale, **kw)
            kv_fq(self, kv_cache, attn_metadata, 1, nkv, D); STATS['attn_post'] += 1
            if HOOKS['kv_post'] is not None: HOOKS['kv_post'](self, layer, kv_cache, attn_metadata)
            return r
        C.forward = fwd; C._e98 = True
        print(f'[vllm98] patched {cls}', flush=True)


def _att_index(layer):
    n = getattr(layer, 'layer_name', None) or getattr(layer, 'prefix', '')
    i = int(n.split('layers.')[1].split('.')[0]); assert i % 4 == 3, n
    return i // 4


def _layer_j(prefix):
    i = int(prefix.split('layers.')[1].split('.')[0]); assert i % 4 != 3, prefix
    return i - i // 4


LS = dict(pos={}, mode={})      # per layer j: tokens processed per vLLM state slot [NS] int64; 1 = slot holds codec bytes (switched)


def _ls_tabs(j, ssm):
    if j not in LS['pos']:
        NS = ssm.shape[0]
        LS['pos'][j] = torch.zeros(NS, dtype=torch.int64, device=ssm.device); LS['mode'][j] = torch.zeros(NS, dtype=torch.bool, device=ssm.device)
    return LS['pos'][j], LS['mode'][j]


def _ls_decode(ofs, j, A_log, a, b, dt_bias, q, k, v, initial_state, inplace_final_state, cu_seqlens, ssm_state_indices, qkn, beta_scale, kw):
    """arm LS decode step for the N decode rows: rows whose slot is in fp32 mode run vLLM's own recurrence; a row whose sequence length (tokens processed + 1)
    has reached L* is first encoded (live fp32 state -> GGA+PW codes, empty queue) and then runs the codec step (gdn_decode, as K3S5)."""
    N = q.shape[1]; slot = ssm_state_indices[:N].long()
    pos, mode = _ls_tabs(j, ST['ssm'][j])
    sw = (~mode[slot]) & (pos[slot] + 1 >= LSTAR)
    if bool(sw.any()):
        ix = slot[sw]
        gdn_prefill_encode(ST['ssm'][j], ix, j); mode[ix] = True
        if j == 0: STATS['ls_switch_decode'] += int(ix.numel())
    cm = mode[slot]; ncod = int(cm.sum())
    pos[slot] += 1
    def codec(sel):
        aa = a[:N][sel]; bb = b[:N][sel]
        g = -A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dt_bias); beta = bb.sigmoid()
        o = gdn_decode(q[0][sel], k[0][sel], v[0][sel], g, beta, slot[sel].to(ssm_state_indices.dtype), j)
        return o
    if ncod == 0:
        return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                   cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=None, use_qk_l2norm_in_kernel=qkn, beta_scale=beta_scale, **kw)
    if ncod == N:
        o = codec(torch.ones(N, dtype=torch.bool, device=q.device)); STATS['gdn_dec'] += 1; STATS['gdn_dec_rows'] += N
        return o.view(1, N, *o.shape[1:]), None
    if j == 0: STATS['ls_mixed_steps'] += 1
    fp = ~cm; nf = int(fp.sum())
    of_, _ = ofs(A_log=A_log, a=a[:N][fp], b=b[:N][fp], dt_bias=dt_bias, q=q[:, fp], k=k[:, fp], v=v[:, fp], initial_state=initial_state, inplace_final_state=inplace_final_state,
                 cu_seqlens=torch.arange(nf + 1, dtype=cu_seqlens.dtype, device=cu_seqlens.device), ssm_state_indices=ssm_state_indices[:N][fp], num_accepted_tokens=None,
                 use_qk_l2norm_in_kernel=qkn, beta_scale=beta_scale, **kw)
    oc = codec(cm)
    out = torch.empty(1, N, *oc.shape[1:], dtype=oc.dtype, device=oc.device)
    out[:, fp] = of_.to(oc.dtype); out[0, cm] = oc
    STATS['gdn_dec'] += 1; STATS['gdn_dec_rows'] += ncod
    return out, None


def _patch_gdn():
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention
    if getattr(C, '_e98', False): return
    ofs = QG.fused_sigmoid_gating_delta_rule_update
    def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
            num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
        cur = ST['cur']
        if cur is None or num_accepted_tokens is not None:
            return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                       cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens,
                       use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
        assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1, (use_qk_l2norm_in_kernel, beta_scale, q.shape)
        N = q.shape[1]
        if CFG['arm'] in ('LS', 'LSP'):
            return _ls_decode(ofs, cur, A_log, a, b, dt_bias, q, k, v, initial_state, inplace_final_state, cu_seqlens, ssm_state_indices, use_qk_l2norm_in_kernel, beta_scale, kw)
        a = a[:N]; b = b[:N]
        g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
        beta = b.sigmoid()
        o = gdn_decode(q[0], k[0], v[0], g, beta, ssm_state_indices[:N], cur)
        STATS['gdn_dec'] += 1; STATS['gdn_dec_rows'] += N
        return o.view(1, N, *o.shape[1:]), None
    QG.fused_sigmoid_gating_delta_rule_update = fsg
    ofc = C._forward_core
    def core(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None: return ofc(self, mixed_qkv, b, a, core_attn_out)
        assert not (self.use_replayssm or self.enable_packed_recurrent_decode or self.enable_fused_gdn_spec_decode), 'unsupported GDN path'
        assert md.spec_sequence_masks is None
        j = _layer_j(self.prefix)
        if ST['store'] is None: ST['store'] = Store(CFG['state'], mixed_qkv.device); ST['ssm'] = {}
        ST['ssm'][j] = self.kv_cache[1]
        ST['cur'] = j
        try: r = ofc(self, mixed_qkv, b, a, core_attn_out)
        finally: ST['cur'] = None
        if md.num_prefills > 0:
            if j == 0:
                STATS['prefill_steps'] = STATS.get('prefill_steps', 0) + 1
                hi = md.prefill_has_initial_state
                if hi is not None and bool(hi.any()):     # a continued (chunked) prompt: its start state was overwritten by codes
                    STATS['chunked_prefill'] = STATS.get('chunked_prefill', 0) + 1
                    if os.environ.get('E98V_STRICT', '1') == '1': raise RuntimeError('chunked prefill with a state codec')
            pidx = md.prefill_state_indices
            if CFG['arm'] in ('LS', 'LSP'):
                pos, mode = _ls_tabs(j, self.kv_cache[1])
                ql = torch.diff(md.non_spec_query_start_loc)[md.num_decodes:md.num_decodes + pidx.shape[0]].long()
                pos[pidx.long()] = ql; do = ql + 1 >= LSTAR; mode[pidx.long()] = do
                if bool(do.any()):
                    gdn_prefill_encode(self.kv_cache[1], pidx[do], j); STATS['gdn_prefill_enc'] += 1
                if j == 0: STATS['gdn_prefill_rows'] += int(pidx.shape[0]); STATS['ls_switch_prefill'] += int(do.sum())
            else:
                gdn_prefill_encode(self.kv_cache[1], pidx, j); STATS['gdn_prefill_enc'] += 1; STATS['gdn_prefill_rows'] += int(pidx.shape[0]) if j == 0 else 0
        if HOOKS['gdn_after'] is not None: HOOKS['gdn_after'](self, j, md)
        return r
    C._forward_core = core; C._e98 = True
    print('[vllm98] patched QwenGatedDeltaNetAttention._forward_core', flush=True)


PREEMPTED = []


def _patch_sched():
    """count preemptions (V1 recompute: the request is prefilled again over prompt + generated tokens, so a state arm sees those tokens
    at full precision once; rows are flagged by run98v)."""
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, '_e98', False): return
    op = Scheduler._preempt_request
    def pre(self, request, *a, **kw):
        PREEMPTED.append(request.request_id); STATS['preempt'] = STATS.get('preempt', 0) + 1
        return op(self, request, *a, **kw)
    Scheduler._preempt_request = pre; Scheduler._e98 = True
