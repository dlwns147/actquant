"""E-0156 p3: PACE-4/8 state update in vLLM's scored path (fake quant on vLLM's own fp32 ssm_state, same hook points as fq125).

PACE-4/8 as in the public repository StateQuant @71d6db6 (src/statequant: presets.pace48 + patch._Carry + quantizer.Quantizer), the cell of
E-0054 / E-0063 pace48_int8buf (paper cell with an INT8 k/v write buffer, 6.4375 b/value by the paper's Eq. 6):
  state codec  : per head, 4-bit affine (min/max, integer zero point snapped to the scale grid, fp32 scale as in the paper harness), groups of
                 32 key rows within one value column; the 8 heads per layer in results/pace48_masks.json (a quarter) are rotated along the key
                 axis by the normalised 128 x 128 Hadamard matrix, rounded 8-bit affine with the same groups, and rotated back.
  schedule     : the working state S is fp32 (= rounded state + buffered writes); after every sequence position that is a multiple of d_P = 8
                 the state is replaced by its rounded copy (reads between roundings use S, i.e. include the buffered writes).
  buffer       : k and v of every decoded token are rounded to INT8 (absmax per head vector, scale = max(|x|, 1e-8) / 127) BEFORE the delta-rule
                 step (patch._round_activation), so the buffered writes are the INT8 ones.
Deviations from the repository reference (stated in p3.md): (1) the prompt is rounded ONCE at its end (the repository's documented deployment
  convention Schedule(prompt_end=True)), not every 256 prompt tokens, and the prompt's k / v are not INT8-rounded (buffer_in_prefill=False);
  vLLM runs the whole prompt in one chunked kernel call (enable_chunked_prefill=False, prompt < 2048). (2) fp32 scales (as the paper harness), the
  byte formula prices 16-bit scales. (3) Storage is not packed: the stored values equal the codec's decoded values.
Row position: seq_lens of the attention metadata (row length after this step; state slots move, so no per-slot counters), rows = batch order,
  decodes first (as fq129._row_phase).
usage: fqpace.install(masks_json) BEFORE vllm.LLM(...) (VLLM_ENABLE_V1_MULTIPROCESSING=0). PACE_OFF=1 = no rounding at all (state fp32, equals the fp32 arm).
"""
import json
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

STATS = dict(dec_launch=0, pre_launch=0, chunk_launch=0, kv_round_calls=0, pp_kv_calls=0)
S = dict(masks=None, lay={}, cur=None, lens=None, nw=int(os.environ.get('PACE_NW', '8')), period=8, off=os.environ.get('PACE_OFF', '0') == '1', hm={}, ofs=None, sdt={'fp32': 0, 'fp16': 1, 'bf16': 2}[os.environ.get('PACE_SCALE', 'fp32')])


def hadamard128(device):
    """quantizer.hadamard(128): normalised Sylvester matrix, built exactly as the repository does (fp32 ones, H / n ** 0.5)."""
    H = torch.ones(1, 1, device=device, dtype=torch.float32)
    while H.shape[0] < 128:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / 128 ** 0.5).contiguous()


@triton.jit
def _pace_round(SSM, s_n, s_h, IDX, LEN, HIM, HM, PERIOD, H: tl.constexpr, K: tl.constexpr, VB: tl.constexpr, FORCE: tl.constexpr, SDT: tl.constexpr = 0):
    pid = tl.program_id(0); n = pid // H; h = pid % H; vb = tl.program_id(1)   # value rows are independent: VB rows per program (shared memory of the dot)
    slot = tl.load(IDX + n).to(tl.int64)
    hit = slot > 0
    if not FORCE:
        ln = tl.load(LEN + n).to(tl.int64)
        hit = hit & ((ln % PERIOD) == 0)
    if hit:
        vv = vb * VB + tl.arange(0, VB); kk = tl.arange(0, K)
        off = vv[:, None] * K + kk[None, :]                                    # vLLM layout [V, K] (K contiguous): groups of 32 run along K
        base = slot * s_n + h * s_h
        x = tl.load(SSM + base + off)
        isHi = tl.load(HIM + h) != 0
        if isHi:
            hm = tl.load(HM + kk[:, None] * K + kk[None, :])
            x = tl.dot(x, hm, input_precision="ieee")
        qmax = tl.where(isHi, 255.0, 15.0)
        X = tl.reshape(x, [VB, K // 32, 32])
        lo = tl.min(X, 2); hi = tl.max(X, 2)
        sc = tl.maximum((hi - lo) * tl.div_rn(1.0, qmax), 1e-12)   # torch: tensor / python scalar = multiply by fp32 reciprocal
        if SDT == 1:
            sc = tl.maximum(sc.to(tl.float16).to(tl.float32), 5.960464477539063e-08)   # repository scale_dtype='fp16'
        elif SDT == 2:
            sc = tl.maximum(sc.to(tl.bfloat16).to(tl.float32), 5.960464477539063e-08)
        z = libdevice.rint(tl.div_rn(lo, sc)) * sc
        sc3 = sc[:, :, None]; z3 = z[:, :, None]
        qv = libdevice.rint(tl.div_rn(X - z3, sc3))
        qv = tl.minimum(tl.maximum(qv, 0.0), qmax)
        y = tl.reshape(qv * sc3 + z3, [VB, K])
        if isHi:
            hm2 = tl.load(HM + kk[:, None] * K + kk[None, :])
            y = tl.dot(y, hm2, input_precision="ieee")                          # Hm is symmetric: X @ Hm.t() == X @ Hm
        tl.store(SSM + base + off, y)


def _layer(j, dev):
    L = S['lay'].get(j)
    if L is None or L['dev'] != dev:
        m = torch.tensor(S['masks'][j], dtype=torch.int32, device=dev)
        if dev not in S['hm']: S['hm'][dev] = hadamard128(dev)
        L = dict(dev=dev, HIM=m, H=m.numel())
        S['lay'][j] = L
    return L


def round_rows(ssm, idx, lens, j, force=False, period=None):
    """round the state of rows idx (state slots; <= 0 skipped) in place: rows with lens % 8 == 0 (decode) or all (force: prompt end)."""
    L = _layer(j, ssm.device); period = period or S['period']
    NS, H, V, K = ssm.shape
    assert ssm.dtype == torch.float32 and ssm.stride(3) == 1 and ssm.stride(2) == K and H == L['H'] and K == 128 and V == 128
    n = idx.shape[0]
    if n == 0: return
    lens_ = lens if lens is not None else idx
    chk = S.get('chk')
    if chk is not None:                                   # PACE_CHECK=1: compare with the repository codec on the REAL pre-rounding state
        hit = (idx > 0) if force else ((idx > 0) & ((lens_.long() % period) == 0))
        rows = idx[hit].long(); pre = ssm[rows].clone()
    _pace_round[(n * H, V // 16)](ssm, ssm.stride(0), ssm.stride(1), idx, lens_, L['HIM'], S['hm'][ssm.device], period, H=H, K=K, VB=16, FORCE=force, SDT=S['sdt'],
                          num_warps=S['nw'], enable_fp_fusion=False)
    STATS['pre_launch' if force else ('chunk_launch' if period != S['period'] else 'dec_launch')] += 1
    if chk is not None and not force and period != S['period']:
        h_ = chk['acc'].setdefault('chunk_lens', dict(multiple_of_period=0, other=0)); ll = lens_[idx > 0]
        h_['multiple_of_period'] += int((ll % period == 0).sum()); h_['other'] += int((ll % period != 0).sum())
    if chk is not None and rows.numel() > 0:
        ref = chk['meth'].quantize(pre.transpose(-1, -2), chk['j'](ssm, j)).transpose(-1, -2)
        post = ssm[rows]
        d = (post - ref).abs().reshape(rows.numel(), H, -1).amax(-1); m = ref.abs().reshape(rows.numel(), H, -1).amax(-1).clamp_min(1e-30)
        rel = d / m
        c = chk['acc'].setdefault('force' if force else ('chunk' if period != S['period'] else 'dec'), dict(rows=0, max_rel=0.0, n_unequal_heads=0, heads=0, max_abs=0.0))
        c['rows'] += rows.numel(); c['heads'] += rel.numel(); c['max_rel'] = max(c['max_rel'], float(rel.max())); c['max_abs'] = max(c['max_abs'], float(d.max()))
        c['n_unequal_heads'] += int((d > 0).sum())


def int8_round(x):
    """statequant.patch._round_activation(x.float(), 8).to(x.dtype): absmax per vector over the last dim."""
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    return (torch.round(xf / sc).clamp(-127, 127) * sc).to(x.dtype)


def _row_len(dev):
    from vllm.forward_context import get_forward_context
    for m in get_forward_context().attn_metadata.values():
        if hasattr(m, 'seq_lens') and hasattr(m, 'query_start_loc') and m.seq_lens is not None:
            return m.seq_lens.long().contiguous()
    return None


def _layer_j(prefix):
    i = int(prefix.split('layers.')[1].split('.')[0]); assert i % 4 != 3, prefix
    return i - i // 4


def load_masks(path):
    d = json.load(open(path))['masks']
    S['masks'] = {int(k): v for k, v in d.items()}
    assert sorted(S['masks']) == list(range(24)) and all(len(v) == 32 and sum(v) == 8 for v in S['masks'].values())


def install(masks_path):
    load_masks(masks_path)
    if os.environ.get('PACE_CHECK') == '1':
        import statequant as sq, atexit
        meth = sq.pace48(); meth.masks = {j: torch.tensor(S['masks'][j], dtype=torch.bool) for j in range(24)}
        S['chk'] = dict(meth=meth, acc={}, j=lambda ssm, j: j)
        atexit.register(lambda: print('[fqpace] PACE_CHECK codec vs repository on real states:', json.dumps(S['chk']['acc']), flush=True))
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention
    assert not getattr(C, '_e98', False) and not getattr(C, '_e125', False), 'another state patch is installed'
    if getattr(C, '_e156p', False): return
    ofs = QG.fused_sigmoid_gating_delta_rule_update; S['ofs'] = ofs

    def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
            num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
        j = S['cur']
        if j is None or num_accepted_tokens is not None or S['off']:
            return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                       cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens,
                       use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
        assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1 and inplace_final_state, (use_qk_l2norm_in_kernel, beta_scale, q.shape)
        r = ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=int8_round(k), v=int8_round(v), initial_state=initial_state, inplace_final_state=inplace_final_state,
                cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
        STATS['kv_round_calls'] += 1
        N = q.shape[1]
        round_rows(initial_state, ssm_state_indices[:N], S['lens'][:N], j)
        return r
    QG.fused_sigmoid_gating_delta_rule_update = fsg
    ofp = QG.fused_post_conv_prep
    from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd

    def fpp(*a, **kw):
        if S['cur'] is None or S['off'] or not kw.get('apply_l2norm', False):
            return ofp(*a, **kw)
        q, k1, v1, g, beta = ofp(*a, **kw)            # stock call: q normalised once (fp32 -> bf16), g, beta
        kw2 = dict(kw); kw2['apply_l2norm'] = False
        _, k, v, _, _ = ofp(*a, **kw2)                # raw k, v (bf16 conv output)
        STATS['pp_kv_calls'] += 1
        return q, l2norm_fwd(int8_round(k)), int8_round(v), g, beta
    QG.fused_post_conv_prep = fpp
    ofc = C._forward_core

    def core(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None: return ofc(self, mixed_qkv, b, a, core_attn_out)
        assert not (self.use_replayssm or self.enable_packed_recurrent_decode or self.enable_fused_gdn_spec_decode), 'unsupported GDN path'
        assert md.spec_sequence_masks is None
        j = _layer_j(self.prefix); S['cur'] = j; S['lens'] = _row_len(self.kv_cache[1].device)
        try: r = ofc(self, mixed_qkv, b, a, core_attn_out)
        finally: S['cur'] = None
        if md.num_prefills > 0:
            nd = md.num_decodes; lp = S['lens'][nd: nd + md.num_prefills]
            assert lp.shape[0] == md.prefill_state_indices.shape[0], (lp.shape, md.prefill_state_indices.shape)
            if not S['off']:
                round_rows(self.kv_cache[1], md.prefill_state_indices, lp, j, force=False, period=int(os.environ.get('E160_CHUNK', '256')))
            if os.environ.get('E160_DUMP'):      # diagnostic: dump the state of rows whose length is in E160_DUMP_LENS (their last prompt call), for the chunked-vs-whole comparison
                want = [int(x) for x in os.environ['E160_DUMP_LENS'].split(',')]
                for i_, ln_ in enumerate(lp.tolist()):
                    if ln_ in want:
                        os.makedirs(os.environ['E160_DUMP'], exist_ok=True)
                        torch.save(self.kv_cache[1][int(md.prefill_state_indices[i_])].clone().cpu(), f"{os.environ['E160_DUMP']}/st_L{j}_n{ln_}.pt")
        return r
    C._forward_core = core; C._e156p = True
    print(f'[fqpace] PACE-4/8 (E-0160 repaired prompt schedule) fake quant installed: masks {masks_path} period {S["period"]} off {S["off"]} nw {S["nw"]}', flush=True)
