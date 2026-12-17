"""E-0121 p1: KV {4, 3, 2} menu + per-unit mixed KV (layer x KV head x K / V) in the vLLM 0.35 fake-quant runner, with the E-0118 SnapKV-D cap-hit
fallback and the E-0118 state arms. vllm111 / vllm113 are E-0118 COPIES, imported unchanged; everything new is here.
KV modes (install(kv, ...)):
  'PK' / 'PK432' : vllm111 progressive path (_kvq_prog) driven by env E111_PK (set by the runner BEFORE vllm111 is imported):
                   PK = bits [8, 4, 2] at T (sched118); PK432 = bits [4, 3, 2] at T = [0, T_4, T_3] (stage 1 = 4 b from token 0, prompt at 4 b).
                   Eviction re-coding at 2 b (vllm113 E['bits'] = 2; sched121 guarantees eviction only at 2 b).
  'M'            : static per-unit widths W [8, 4, 2] (K4 / K3 / K2 = every unit b). New kernels _kvq_mix / _regroup_mix = vllm111 _kvq / vllm113
                   _regroup with the group arithmetic of _fq_group_rt (identical code) but a separate run-time qmax for K and for V per KV head,
                   read from a per-layer table QM [8, 4, 2] (2^w - 1, fp32). Group rule unchanged (a group is coded once (g + 2) 128 <= position;
                   prompt groups at prompt end; after a compaction the moved groups are re-coded from their stored values at the SAME unit widths).
  'REF<b>'       : the existing uniform path = vllm113.install(b) (E-0113 EV-b: vllm111 _kvq with constexpr BITS = b, regroup at b) for the
                   known-answer "K-uniform plan through 'M' == existing uniform path".
  'NONE'         : bf16 KV, no rotation, no fallback (state-only trace runs).
State: None (vLLM fp32 path) | 'SPK' (GGA@4+PW codec from the prompt end = vllm111 LSP with LSTAR 0, as vllm118); S20 / S30 / joint plans add
  s32_118 on top in the runner (fp32 heads), as E-0118.
Run-time checks: over-cap rows (vllm118's check: no decode row holds more than P + B_b + 129 tokens) and, with E121_CHECK=1, a grid check: once
  per attention layer, on the first decode row whose compact length reaches 640, groups 1 and 2 (tokens 128..383) are read back and, per unit,
  the number of distinct values per K channel (over the group's 128 tokens) and per V token (per 128-channel group) must be <= 2^w (STATS
  grid_fail = 0) and reach 2^w somewhere (grid_full: the width is not lower than planned)."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vllm111 as V
import vllm113 as E113

STATS = dict(over_rows=0, max_excess=-10 ** 9, checked_steps=0, mix_pre=0, mix_post=0, regroup_mix=0, grid_checked=0, grid_fail=0, grid_full=0, grid_units=0)
MIX = dict(QM=None, W=None, cur_l=None, grid_done=set(), check=os.environ.get('E121_CHECK', '0') == '1')


@triton.jit
def _fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G: tl.constexpr, D: tl.constexpr):
    """= vllm111._fq_group_rt (same arithmetic, line for line) with qmax qk for K and qv for V."""
    t = g * G + tl.arange(0, G)
    blk = tl.load(BT + r.to(tl.int64) * bt_stride + t // BS).to(tl.int64)
    off = (t % BS).to(tl.int64)
    d = tl.arange(0, D)
    kp = Kc + blk[:, None] * sKb + off[:, None] * sKt + h * sKh + d[None, :]
    k = tl.load(kp).to(tl.float32)
    mn = tl.min(k, 0); mx = tl.max(k, 0)
    sc = tl.maximum(libdevice.div_rn(mx - mn, qk), 1e-10)
    q = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(k - mn[None, :], sc[None, :])), 0.0), qk)
    tl.store(kp, tl.where(qk > 0.0, (q * sc[None, :] + mn[None, :]).to(tl.bfloat16).to(tl.float32), k))   # p70: qk <= 0 = unit not quantized (exact no-op)
    HD: tl.constexpr = D // G
    for c in tl.static_range(HD):
        dc = c * G + tl.arange(0, G)
        vp = Vc + blk[:, None] * sVb + off[:, None] * sVt + h * sVh + dc[None, :]
        v = tl.load(vp).to(tl.float32)
        vmn = tl.min(v, 1); vmx = tl.max(v, 1)
        vs = tl.maximum(libdevice.div_rn(vmx - vmn, qv), 1e-10)
        vq = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(v - vmn[:, None], vs[:, None])), 0.0), qv)
        tl.store(vp, tl.where(qv > 0.0, (vq * vs[:, None] + vmn[:, None]).to(tl.bfloat16).to(tl.float32), v))


@triton.jit
def _kvq_mix(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, QM, MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """= vllm111._kvq (same group rule) with per-head (qk, qv) = QM[h, 0], QM[h, 1] of this layer."""
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        qk = tl.load(QM + h * 2); qv = tl.load(QM + h * 2 + 1)
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        if MODE == 0:
            if (ql == 1) & (s % G == 0) & (s >= 2 * G):
                _fq_group_kv(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                hi = (e - 1) // G - 1
                lo = 0
                if s > 0: lo = tl.maximum((s - 1) // G - 1, 0)   # p8 fix: s <= 128 gave lo = -1 -> group -1 read garbage (NaN) on the 2nd chunk
                for g in range(lo, hi):
                    _fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                    if h == 0: tl.atomic_add(CNT + 1, 1)


@triton.jit
def _regroup_mix(Kc, Vc, BT, r, lo, hi, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, QM, G: tl.constexpr, D: tl.constexpr):
    """= vllm113._regroup with the layer's per-head (qk, qv)."""
    h = tl.program_id(0)
    rr = h * 0 + r
    qk = tl.load(QM + h * 2); qv = tl.load(QM + h * 2 + 1)
    for g in range(lo, hi):
        _fq_group_kv(Kc, Vc, BT, rr, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)


_orig_kv_fq = V.kv_fq


def kv_fq(impl, kv_cache, md, mode, nkv, D):
    if V.CFG['kv_bits'] != 'M': return _orig_kv_fq(impl, kv_cache, md, mode, nkv, D)
    K, Vv = V.kv_views(impl, kv_cache, nkv, D)
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]; dev = kv_cache.device
    if dev not in V._CNT: V._CNT[dev] = (torch.zeros(3, dtype=torch.int64, device=dev), {})
    cnt, nrs = V._CNT[dev]
    if R not in nrs: nrs[R] = torch.tensor([R], dtype=torch.int32, device=dev)
    l = V._att_l(impl); qm = MIX['QM'][l]
    _kvq_mix[(R, nkv)](K, Vv, bt, qsl, sl, nrs[R], bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2),
                       cnt, qm, MODE=mode, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
    STATS['mix_post' if mode else 'mix_pre'] += 1
    if MIX['check'] and mode == 0 and l not in MIX['grid_done']: _grid_check(K, Vv, md, l, nkv, D)


def _grid_check(K, Vv, md, l, nkv, D):
    sl = md.seq_lens; R = sl.shape[0]; ql = (md.query_start_loc[1:R + 1] - md.query_start_loc[:R])
    cand = torch.nonzero((ql == 1) & (sl >= 640)).flatten()
    if cand.numel() == 0: return
    r = int(cand[0]); bt = md.block_table[r]; BS = K.shape[1]
    pos = torch.arange(128, 384, device=K.device); blk = bt[pos // BS].long(); off = (pos % BS).long()
    k = K[blk, off].float(); v = Vv[blk, off].float()                                     # [256 tokens, nkv, D]
    W = MIX['W']
    for h in range(nkv):
        for gi in range(2):
            kg = k[gi * 128:(gi + 1) * 128, h]; vg = v[gi * 128:(gi + 1) * 128, h]       # [128, D]
            nk = max(int(torch.unique(kg[:, c]).numel()) for c in range(0, D, 17))
            nv = max(int(torch.unique(vg[t, c * 128:(c + 1) * 128]).numel()) for t in range(0, 128, 9) for c in range(D // 128))
            for n, w in ((nk, int(W[l][h][0])), (nv, int(W[l][h][1]))):
                STATS['grid_units'] += 1
                if n > 2 ** w: STATS['grid_fail'] += 1
                if n == 2 ** w: STATS['grid_full'] += 1
    STATS['grid_checked'] += 1; MIX['grid_done'].add(l)


class _RegroupLauncher:
    """stands in for vllm113._regroup: same call signature; the scalar qmax argument (vllm113's E['bits']) is replaced by the current layer's table."""
    def __getitem__(self, grid):
        def launch(*args, **kw):
            a = list(args); qm = MIX['QM'][MIX['cur_l']]
            STATS['regroup_mix'] += 1
            return _regroup_mix[grid](*a[:14], qm, **kw)
        return launch


def install(kv, state, lut, W=None):
    assert os.environ.get('E111_LSTAR', '0') == '0'
    if kv == 'NONE':
        V.CFG.update(kv_bits=None, rot=False)
        V._patch_sched()
    elif kv.startswith('REF'):
        E113.install(int(kv[3:]), 'snap', lut)
    else:
        E113.install(2, 'snap', lut)
        if kv in ('PK', 'PK432'):
            assert 'E111_PK' in os.environ and V.PK, 'set E111_PK before importing vllm111'
            V.CFG.update(kv_bits='P')
        else:
            assert kv == 'M' and W is not None
            MIX['W'] = W
            MIX['QM'] = (2.0 ** torch.tensor(W, dtype=torch.float32) - 1.0).cuda().contiguous()      # [8, 4, 2]
            V.CFG.update(kv_bits='M'); V.kv_fq = kv_fq
            oe = E113._evict_layer
            def evict_layer(kv_cache, K, V_, l, st, nkv, D):
                MIX['cur_l'] = l
                try: return oe(kv_cache, K, V_, l, st, nkv, D)
                finally: MIX['cur_l'] = None
            E113._evict_layer = evict_layer; E113._regroup = _RegroupLauncher()
    if state == 'SPK':
        V.CFG.update(state='S2_GGA_PW', arm='LSP'); V._patch_gdn()
    else:
        assert state is None, state
        V.CFG.update(state=None)
    if lut is not None and kv != 'NONE':
        of = E113._step
        def step(md, nb, dev):
            st = of(md, nb, dev)
            if E113.E['lut'] is not None:
                ex = (st['cnew'] - st['P'] - st['Bb'] - E113.E['win'] - 1)[st['dec']]
                if ex.numel():
                    STATS['max_excess'] = max(STATS['max_excess'], int(ex.max())); STATS['over_rows'] += int((ex > 0).sum())
                STATS['checked_steps'] += 1
            return st
        E113._step = step
    print(f'[vllm121] kv {kv} state {state} PK {os.environ.get("E111_PK", "")[:200]} W {None if W is None else [sum(sum(h) for h in l) / 8 for l in W]} '
          f'lut {None if lut is None else (int(lut[100]), int(lut[-1]))} CFG {V.CFG}', flush=True)
