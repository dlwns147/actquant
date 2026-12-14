"""E-0127 p1: ONLINE per-request width changes (KV units + state heads) in the vLLM 0.35 fake-quant runner. vllm111 / vllm113 / vllm121 are imported, never edited.
KV  : vllm121 'M' path with ONE change: the per-unit qmax is read per request, from a table QMT[l] [num_blocks, 4 KV heads, 2 (K, V)] fp32 indexed by the request's
      FIRST attention block id (stable for the request's life, as vllm113's compact-length table). Default entry = 2^start - 1. A KV cut = write the new qmax of the unit and
      re-quantize that unit's already coded groups from their stored values (_requant_k / _requant_v: arithmetic copied line for line from vllm121._fq_group_kv, one side only);
      groups coded later (the 128-token recent window, new tokens) use the new width through the table.
State: the vLLM fp32 recurrence (native kernel, no codec store) + a per-(slot, head) width table WST[j] [num_blocks, 32] int8 (default 32 = fp32, indexed by the request's
      block id of GDN layer j's group). Heads with width < 32 are written back through the STEP fake quant (statecodecs.fit_codes with the calib118 impact factors, the same
      arithmetic as the calibration cost / the codec rounding, no PW queue, no pivots other than width 16 = fp16 cast) after every decode step of that layer (= what a codec that
      stores the head at width w does each token). A state cut = write the width and re-encode that head's current state once at the new width (counter 'cut_reencode').
      Cuts of one head inside one controller step are composed into ONE re-encode at the final width.
The tables are reset by a BlockPool.free_blocks hook. Nothing here decides WHEN to cut: ctl127.py does (host-side byte ledger).
Host syncs: KV path none beyond vllm121 (table reads in the kernel). State path: none until the first state cut ever (STATE['active'] False); after that one nonzero() per GDN layer
per decode step (the pairs to write back)."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import vllm111 as V
import vllm113 as E113
import vllm121 as V121

STATS = dict(kv_cuts=0, kv_requant_calls=0, state_cuts=0, cut_reencode=0, wb_calls=0, wb_pairs=0, table_resets=0, kv_rows_default=0)
KV = dict(QMT=None, start=4, nb=0, K=None)          # QMT [8, NB, 4, 2] fp32 (a view per layer is passed to the kernel)
STATE = dict(WST=None, active=False, ssm={}, WI={}, names=None, nb=0, fit=None)
MODE = dict(kv=False)


@triton.jit
def _kvq_mixr(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, QMT, MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """= vllm121._kvq_mix (same group rule, same arithmetic through V121._fq_group_kv) with (qk, qv) read per request: QMT[(first block of the row) * 4 + h, 0 / 1]."""
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        b0 = tl.load(BT + r.to(tl.int64) * bt_stride).to(tl.int64)
        qk = tl.load(QMT + (b0 * 4 + h) * 2); qv = tl.load(QMT + (b0 * 4 + h) * 2 + 1)
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        if MODE == 0:
            if (ql == 1) & (s % G == 0) & (s >= 2 * G):
                V121._fq_group_kv(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                if h == 0: tl.atomic_add(CNT, 1)
        else:
            if ql > 1:
                hi = (e - 1) // G - 1
                lo = 0
                if s > 0: lo = (s - 1) // G - 1
                for g in range(lo, hi):
                    V121._fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                    if h == 0: tl.atomic_add(CNT + 1, 1)


@triton.jit
def _requant_k(Kc, BT, ng, bt_stride, BS, sKb, sKt, sKh, qk, h, G: tl.constexpr, D: tl.constexpr):
    """K side of vllm121._fq_group_kv (line for line) for groups 0 .. ng-1 of the single request in BT[0]."""
    for g in range(0, ng):
        t = g * G + tl.arange(0, G)
        blk = tl.load(BT + t // BS).to(tl.int64)
        off = (t % BS).to(tl.int64)
        d = tl.arange(0, D)
        kp = Kc + blk[:, None] * sKb + off[:, None] * sKt + h * sKh + d[None, :]
        k = tl.load(kp).to(tl.float32)
        mn = tl.min(k, 0); mx = tl.max(k, 0)
        sc = tl.maximum(libdevice.div_rn(mx - mn, qk), 1e-10)
        q = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(k - mn[None, :], sc[None, :])), 0.0), qk)
        tl.store(kp, (q * sc[None, :] + mn[None, :]).to(tl.bfloat16))


@triton.jit
def _requant_v(Vc, BT, ng, bt_stride, BS, sVb, sVt, sVh, qv, h, G: tl.constexpr, D: tl.constexpr):
    """V side of vllm121._fq_group_kv (line for line)."""
    for g in range(0, ng):
        t = g * G + tl.arange(0, G)
        blk = tl.load(BT + t // BS).to(tl.int64)
        off = (t % BS).to(tl.int64)
        HD: tl.constexpr = D // G
        for c in tl.static_range(HD):
            dc = c * G + tl.arange(0, G)
            vp = Vc + blk[:, None] * sVb + off[:, None] * sVt + h * sVh + dc[None, :]
            v = tl.load(vp).to(tl.float32)
            vmn = tl.min(v, 1); vmx = tl.max(v, 1)
            vs = tl.maximum(libdevice.div_rn(vmx - vmn, qv), 1e-10)
            vq = tl.minimum(tl.maximum(libdevice.rint(libdevice.div_rn(v - vmn[:, None], vs[:, None])), 0.0), qv)
            tl.store(vp, (vq * vs[:, None] + vmn[:, None]).to(tl.bfloat16))


def _tables(nb, dev):
    if KV['QMT'] is None or nb > KV['nb']:                  # the profiling run and the real cache differ in block count: grow, never shrink (ids index into the table)
        new = torch.full((8, nb, 4, 2), 2.0 ** KV['start'] - 1.0, dtype=torch.float32, device=dev)
        if KV['QMT'] is not None: new[:, :KV['nb']] = KV['QMT']
        KV['QMT'] = new; KV['nb'] = nb


def kv_fq127(impl, kv_cache, md, mode, nkv, D):
    K, Vv = V.kv_views(impl, kv_cache, nkv, D)
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]; dev = kv_cache.device
    l = V._att_l(impl)
    KV.setdefault('views', {})[l] = (K, Vv)
    _tables(K.shape[0], dev)
    if dev not in V._CNT: V._CNT[dev] = (torch.zeros(3, dtype=torch.int64, device=dev), {})
    cnt, nrs = V._CNT[dev]
    if R not in nrs: nrs[R] = torch.tensor([R], dtype=torch.int32, device=dev)
    _kvq_mixr[(R, nkv)](K, Vv, bt, qsl, sl, nrs[R], bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2),
                        cnt, KV['QMT'][l], MODE=mode, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
    V121.STATS['mix_post' if mode else 'mix_pre'] += 1


# ------------------------------------------------------------------------------------------------ host-called cuts
@torch.inference_mode()
def kv_cut(l, b0, h, kk, w_new, blocks, n_coded_groups):
    """unit (layer l, KV head h, kk 0 = K / 1 = V) of the request whose first attention block is b0: new width, re-quantize the coded groups from stored values."""
    q = float(2 ** w_new - 1)
    KV['QMT'][l, b0, h, kk] = q
    STATS['kv_cuts'] += 1
    if n_coded_groups > 0:
        K, Vv = KV['views'][l]; D = K.shape[-1]
        bt = torch.tensor([blocks], dtype=torch.int32, device=K.device)
        if kk == 0: _requant_k[(1,)](K, bt, n_coded_groups, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), q, h, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
        else: _requant_v[(1,)](Vv, bt, n_coded_groups, bt.stride(0), K.shape[1], Vv.stride(0), Vv.stride(1), Vv.stride(2), q, h, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
        STATS['kv_requant_calls'] += 1


def _fit():
    if STATE['fit'] is None:
        import statecodecs
        STATE['fit'] = statecodecs.fit_codes
    return STATE['fit']


def _state_tabs(nb, dev):
    if STATE['WST'] is None or nb > STATE['nb']:
        new = torch.full((24, nb, 32), 32, dtype=torch.int8, device=dev)
        if STATE['WST'] is not None: new[:, :STATE['nb']] = STATE['WST']
        STATE['WST'] = new; STATE['nb'] = nb


def state_fq(j, slots, heads, bits, count_cut=False):
    """STEP fake quant of the fp32 states ssm[slots[i], heads[i]] at width bits[i] (all long / int tensors on device), written back in place."""
    ssm = STATE['ssm'][j]
    x = ssm[slots, heads].transpose(-1, -2).float()[None]              # [1, P, K, V]   (vLLM [H, V, K] -> codec [H, K, V])
    w = STATE['WI'][j][heads]                                         # [P, K]
    out = _fit()(x, bits, w, 32)[0][0]                                # recon [P, K, V]
    ssm[slots, heads] = out.transpose(-1, -2).to(ssm.dtype)
    if count_cut: STATS['cut_reencode'] += int(slots.numel())
    else: STATS['wb_pairs'] += int(slots.numel())


@torch.inference_mode()
def state_cut(j, items):
    """items: list of (slot, head, w_new) of ONE layer j. Writes the widths and re-encodes each (slot, head) once at its final width."""
    final = {}
    for s, h, w in items: final[(s, h)] = w
    dev = STATE['ssm'][j].device
    _state_tabs(STATE['ssm'][j].shape[0], dev)
    sl = torch.tensor([k[0] for k in final], dtype=torch.long, device=dev); hd = torch.tensor([k[1] for k in final], dtype=torch.long, device=dev)
    bt = torch.tensor(list(final.values()), dtype=torch.long, device=dev)
    chk = os.environ.get('E127_CHECK', '0') == '1'
    if chk:
        us = sl.unique(); before = STATE['ssm'][j][us].clone()
    STATE['WST'][j][sl, hd] = bt.to(torch.int8)
    STATE['active'] = True
    state_fq(j, sl, hd, bt, count_cut=True)
    if chk:                                     # (d) exactly one re-encode: heads not in the cut set bit-identical, cut heads changed, a second fq of the same state differs from the first only by refit
        after = STATE['ssm'][j][us]; m = torch.zeros(len(us), 32, dtype=torch.bool, device=sl.device)
        m[torch.searchsorted(us, sl), hd] = True
        STATS['chk_other_equal'] = STATS.get('chk_other_equal', 0) + int(torch.equal(before[~m], after[~m]))
        STATS['chk_other_total'] = STATS.get('chk_other_total', 0) + 1
        STATS['chk_cut_changed'] = STATS.get('chk_cut_changed', 0) + int((before[m] != after[m]).flatten(1).any(1).sum())
        STATS['chk_cut_total'] = STATS.get('chk_cut_total', 0) + int(m.sum())
    STATS['state_cuts'] += len(items)


def install(start_kv=4, calib='calib118.pt', state_start=32):
    """after vllm121.install(...) (which installs vllm113's attention hook + rotation); start_kv in {2,3,4} or 0 (= vllm111 'NONE' path, no KV quantization)."""
    KV['start'] = start_kv
    if start_kv:
        V.kv_fq = kv_fq127
    C = torch.load(calib, weights_only=False)
    STATE['names'] = C['names']; STATE['WI0'] = C['w']
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    Cl = QG.QwenGatedDeltaNetAttention
    if not getattr(Cl, '_e127', False):
        ofc = Cl._forward_core
        def core(self, mixed_qkv, b, a, core_attn_out):
            from vllm.forward_context import get_forward_context
            r = ofc(self, mixed_qkv, b, a, core_attn_out)
            md = get_forward_context().attn_metadata
            md = md.get(self.prefix) if isinstance(md, dict) else None
            if md is None: return r
            j = V._layer_j(self.prefix)
            if j not in STATE['ssm']:
                STATE['ssm'][j] = self.kv_cache[1]
                STATE['WI'][j] = STATE['WI0'][STATE['names'][j]].to(mixed_qkv.device).float()
            if STATE['active'] and (md.num_decodes > 0 or md.num_prefills > 0):
                _state_tabs(self.kv_cache[1].shape[0], mixed_qkv.device)
                rows = []
                if md.num_decodes > 0: rows.append(md.non_spec_state_indices_tensor[:md.num_decodes])
                if md.num_prefills > 0 and md.prefill_state_indices is not None: rows.append(md.prefill_state_indices)
                sl = torch.cat(rows).long()
                m = STATE['WST'][j][sl] < 32                            # [n, 32]
                rr, hh = m.nonzero(as_tuple=True)                       # one host sync per layer step once any state cut exists
                if rr.numel():
                    s = sl[rr]; state_fq(j, s, hh, STATE['WST'][j][s, hh].long()); STATS['wb_calls'] += 1
            return r
        Cl._forward_core = core; Cl._e127 = True
    _hook_free()
    print(f'[vllm127] start_kv {start_kv} state_start {state_start}', flush=True)


def _hook_free():
    from vllm.v1.core.block_pool import BlockPool
    if getattr(BlockPool, '_e127_free', False): return
    of = BlockPool.free_blocks
    def free_blocks(self, ordered_blocks, *a, **kw):
        bl = list(ordered_blocks); r = of(self, bl, *a, **kw)
        ids = [int(b.block_id) for b in bl if not b.is_null and b.ref_cnt == 0]
        if ids and (KV['QMT'] is not None or STATE['WST'] is not None):
          with torch.inference_mode():
            ix = torch.tensor(ids, dtype=torch.long, device=(KV['QMT'] if KV['QMT'] is not None else STATE['WST']).device)
            if KV['QMT'] is not None: KV['QMT'][:, ix] = 2.0 ** KV['start'] - 1.0
            if STATE['WST'] is not None: STATE['WST'][:, ix] = 32
            STATS['table_resets'] += len(ids)
        return r
    BlockPool.free_blocks = free_blocks; BlockPool._e127_free = True
