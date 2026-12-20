"""E-0113 exec_1: decode-time KV eviction (SnapKV-D / R-KV scorer) + KIVI g128 fake quant of the retained KV, fp32 GDN state, inside the vLLM 0.35
fake-quant runner (lineage E-0111 vllm111: Hadamard rotation, _fq_group KIVI arithmetic; vllm111 is IMPORTED, never edited).

Eviction removes tokens from attention by per-row COMPACTION of the paged cache (TRITON_ATTN layout [nb, h, bs, 2d]):
  - every row (request) keeps a compact length c (GPU table indexed by the row's first physical block id, stable for the request's life);
    positions [0, c) of the row's own block chain hold exactly the tokens attention may read; the attention call gets a metadata copy whose
    seq_lens = c (+ the new token), so evicted tokens are never read (their slots are overwritten by later compaction / new tokens).
  - vLLM still writes each new token at its TRUE position p (slot_mapping); the pre-hook copies it to compact position c - 1 (all heads, K and V).
    RoPE was applied at the true position before the cache write, so moved keys keep their original positional encoding (as SnapKV / R-KV).
  - scoring round when c - P == B_b + 128 (P = prompt length, never evicted; B_b retained decoded tokens incl. the 128-token recent window;
    i.e. every 128 decode steps once full): per attention layer and KV head, candidates = decoded tokens outside the recent 128;
    keep top (B_b - 128) by score, in original order, + the window -> written to [P, P + B_b). Per-head selection (each KV head compacts its own
    tokens; all heads keep the same count so one seq_len serves all).
  - scores: obs = the last OBS (32) decode queries of this row and layer (bf16 ring per GDN state slot, rotated q as attention sees it);
    SnapKV-D: softmax(q k^T / sqrt d) over all c keys, summed over obs queries, mean over the 4 q heads of a KV group, max-pool 7 over positions;
    R-KV (2505.24133): imp = that pooled attention normalized to sum 1 over candidates; red = softmax over candidates of the mean cosine similarity
    of a key to the other candidates of its head (closed form (k_i . S - 1) / (n - 1), S = sum of normalized keys); score = 0.1 imp - 0.9 red.
  - KIVI on the compact layout: group g of compact positions is coded once (g + 2) 128 <= position (vllm98 rule on compact positions; prompt groups
    at prefill as before); after a compaction, every group from P // 128 with (g + 2) 128 <= new position is RE-coded from its stored values
    (moved tokens form new groups; PK / E-0078 precedent: requantization reads stored values). b = 16: no coding.
Preemption (recompute) would re-prefill evicted tokens: counted in STATS / PREEMPTED and flagged by the runner (rows must be excluded)."""
import dataclasses, math, os
import torch
import triton
import triton.language as tl
import vllm111 as V
from vllm111 import _fq_group_rt

E = dict(bits=None, scorer='snap', lut=None, obs=32, win=128, pool=7, lam=0.1, check=os.environ.get('E113_CHECK', '0') == '1')
STATS = dict(steps=0, evict_rounds=0, evict_rows=0, moved=0, regroup=0, max_c_minus_p=0, slot_mismatch=0, prefill_rows=0, check_fail=0, check_ok=0)
T = dict(C=None, P=None, SLOT=None, ring={}, step=None)


@triton.jit
def _regroup(Kc, Vc, BT, r, lo, hi, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qmax, G: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    rr = h * 0 + r                                                       # r == 1 is specialized to a constexpr by Triton: make it a tensor
    for g in range(lo, hi):
        _fq_group_rt(Kc, Vc, BT, rr, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qmax, G, D)


def _gdn_slots(R):
    """GDN state slot per row (same batch order as attention; decodes first) from the forward context."""
    from vllm.forward_context import get_forward_context
    mds = get_forward_context().attn_metadata
    for k, m in mds.items():
        t = getattr(m, 'non_spec_state_indices_tensor', None)
        if t is not None:
            if 'ns' not in T: T['ns'] = int(get_forward_context().no_compile_layers[k].kv_cache[1].shape[0])
            return t[:R].long()
    return None                                                          # engine warm-up / profiling / graph capture runs


def _step(md, nb, dev):
    """once per model step (first attention layer): compact lengths for every row -> md2 (attention metadata with compact seq_lens)."""
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]
    if T['C'] is None:
        T['C'] = torch.zeros(nb, dtype=torch.int64, device=dev); T['P'] = torch.zeros(nb, dtype=torch.int64, device=dev)
        T['SLOT'] = torch.full((nb,), -1, dtype=torch.int64, device=dev)
    key = bt[:R, 0].long(); ql = (qsl[1:R + 1] - qsl[:R]).long(); dec = ql == 1; e = sl[:R].long()
    slot = _gdn_slots(R)
    if slot is None:
        STATS['no_gdn_steps'] = STATS.get('no_gdn_steps', 0) + 1; slot = torch.full_like(key, -1)
    pre = ~dec
    T['P'][key] = torch.where(pre, e, T['P'][key]); T['C'][key] = torch.where(pre, e, T['C'][key])
    # slot consistency check (attention row order == GDN row order): a live request keeps its slot
    old = T['SLOT'][key]
    STATS['slot_mismatch'] += int(((old != slot) & dec & (old >= 0)).sum()) if E['check'] else 0
    T['SLOT'][key] = slot
    cprev = T['C'][key]; P = T['P'][key]
    if E['lut'] is not None:
        Bb = E['lut'][P.clamp_max(E['lut'].shape[0] - 1)]
        ev = dec & (cprev - P >= Bb + E['win'])
    else:
        Bb = torch.zeros_like(P); ev = torch.zeros_like(dec)
    cnew = torch.where(ev, P + Bb, cprev) + 1
    seqc = torch.where(dec, cnew, e)
    T['C'][key] = torch.where(dec, cnew, T['C'][key])
    nev = int(ev.sum()) if E['lut'] is not None else 0
    md2 = dataclasses.replace(md, seq_lens=seqc.to(sl.dtype))
    st = dict(md2=md2, R=R, key=key, dec=dec, e=e, cnew=cnew, cprev=cprev, P=P, Bb=Bb, slot=slot, ql=ql, qsl=qsl[:R].long(), nev=nev,
              evr=(torch.nonzero(ev).flatten().tolist() if nev else []))
    STATS['steps'] += 1; STATS['prefill_rows'] += int(pre.sum()) if E['check'] else 0
    if nev: STATS['evict_rounds'] += 1; STATS['evict_rows'] += nev
    T['step'] = st
    return st


def _phys(bt_row, pos, BS):
    return bt_row[pos // BS].long(), (pos % BS).long()


def _scores(Kr, Q, P, c, nkv):
    """Kr [c, nkv, D] (bf16, compact order), Q [OBS, HQ, D] -> per-head candidate scores [nkv, n_cand], candidates [P, c - win)."""
    win = E['win']; D = Kr.shape[-1]; HQ = Q.shape[1]; rep = HQ // nkv
    kf = Kr.float()                                                    # [c, nkv, D]
    qf = Q.float().view(Q.shape[0], nkv, rep, D)                      # [OBS, nkv, rep, D]
    lg = torch.einsum('ogrd,cgd->groc', qf, kf) / math.sqrt(D)         # [nkv, rep, OBS, c]
    att = torch.softmax(lg, -1).sum(2).mean(1)                         # [nkv, c]
    a = att[:, P:c - win]
    if E['pool'] > 1:
        a = torch.nn.functional.max_pool1d(a[:, None], E['pool'], stride=1, padding=E['pool'] // 2)[:, 0]
    if E['scorer'] == 'snap': return a
    imp = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
    kn = torch.nn.functional.normalize(kf[P:c - win].transpose(0, 1), dim=-1)   # [nkv, n, D]
    n = kn.shape[1]; S = kn.sum(1, keepdim=True)
    red = ((kn * S).sum(-1) - 1.0) / max(n - 1, 1)
    red = torch.softmax(red, -1)
    return E['lam'] * imp - (1 - E['lam']) * red


def _evict_layer(kv_cache, K, V_, l, st, nkv, D):
    bt = st['md2'].block_table; BS = K.shape[1]; ring = T['ring'][l]; win = E['win']
    for r in st['evr']:
        c = int(st['cprev'][r]); P = int(st['P'][r]); Bb = int(st['Bb'][r]); keep = Bb - win
        pos = torch.arange(c, device=K.device); blk, off = _phys(bt[r], pos, BS)
        Kr = K[blk, off]; Vr = V_[blk, off]                             # [c, nkv, D] copies (simulation buffer)
        Q = ring[int(st['slot'][r])]                                    # [OBS, HQ, D]
        sc = _scores(Kr, Q, P, c, nkv)                                  # [nkv, c - win - P]
        top = sc.topk(keep, dim=-1).indices.sort(-1).values + P         # [nkv, keep]
        newp = torch.cat([top, torch.arange(c - win, c, device=K.device)[None].expand(nkv, win)], 1)   # [nkv, Bb]
        hh = torch.arange(nkv, device=K.device)[:, None]
        Kn = Kr[newp, hh].transpose(0, 1); Vn = Vr[newp, hh].transpose(0, 1)                         # [Bb, nkv, D]
        db, do = _phys(bt[r], torch.arange(P, P + Bb, device=K.device), BS)
        K[db, do] = Kn; V_[db, do] = Vn
        if E['check']:
            K2 = K[db, do]; ok = bool(torch.equal(K2, Kn)) and bool(torch.equal(V_[db, do], Vn))
            # the kept set must be exactly the per-head top-k + window, and prompt untouched
            pb, po = _phys(bt[r], torch.arange(P, device=K.device), BS)
            ok = ok and bool(torch.equal(K[pb, po], Kr[:P]))
            STATS['check_ok' if ok else 'check_fail'] += 1
        if E['bits'] is not None:
            s = P + Bb                                                   # position of this step's new token
            lo = P // 128; hi = (s // 128) - 1                           # (g + 2) 128 <= s
            if s % 128 == 0: hi -= 1                                     # that group is coded by the mode-0 kernel below
            if hi > lo:
                _regroup[(nkv,)](K, V_, bt, r, lo, hi, bt.stride(0), BS, K.stride(0), K.stride(1), K.stride(2), V_.stride(0), V_.stride(1), V_.stride(2),
                                 float(2 ** E['bits'] - 1), G=128, D=D, num_warps=8, enable_fp_fusion=False)
                STATS['regroup'] += hi - lo
        if l == 0: STATS['max_c_minus_p'] = max(STATS['max_c_minus_p'], c - P)


def _pre(impl, query, kv_cache, md, nkv, D):
    l = impl._e111l
    K, V_ = V.kv_views(impl, kv_cache, nkv, D)
    st = _step(md, K.shape[0], kv_cache.device) if (l == 0 or T['step'] is None) else T['step']
    bt = st['md2'].block_table; BS = K.shape[1]; R = st['R']
    if 'ns' not in T:                                                    # warm-up: no GDN metadata yet, nothing to score
        assert not st['nev']; return st['md2']
    if l not in T['ring']:
        NS = T['ns']
        T['ring'][l] = torch.zeros(NS + 1, E['obs'], query.shape[1], D, dtype=query.dtype, device=query.device)
    if st['nev']: _evict_layer(kv_cache, K, V_, l, st, nkv, D)
    # move this step's token from its true slot (e - 1) to its compact slot (cnew - 1); prefill rows copy onto themselves
    src = st['e'] - 1; dst = torch.where(st['dec'], st['cnew'] - 1, src)
    _lim = bt.shape[1] * BS - 1                                           # E-0178 p5 shadow: identity for every real token (dst <= T+8 < max_model_len); only the warm-up dummy decode (stale C = max_model_len) exceeded the block table
    src = src.clamp_max(_lim); dst = dst.clamp_max(_lim)
    rows = torch.arange(R, device=K.device)
    sb = bt[rows, src // BS].long(); so = src % BS; db = bt[rows, dst // BS].long(); do = dst % BS
    K[db, do] = K[sb, so]; V_[db, do] = V_[sb, so]
    # obs ring: decode rows' query at ring position (cnew - 1) % OBS of their GDN slot (prefill rows -> dummy last slot)
    ring = T['ring'][l]
    sl_ = torch.where(st['dec'] & (st['slot'] >= 0), st['slot'].clamp(0, ring.shape[0] - 2), torch.full_like(st['slot'], ring.shape[0] - 1))
    ring[sl_, (st['cnew'] - 1) % E['obs']] = query[st['qsl']]
    return st['md2']


def install(bits, scorer, lut, ns=1024):
    """bits in {2, 3, 4, 8, 16}; lut: tensor [Pmax] of B_b per prompt length (None = evict nothing)."""
    E.update(bits=None if bits == 16 else bits, scorer=scorer, lut=lut)
    V.CFG.update(kv_bits=E['bits'], state=None, rot=True, arm=f'EV{bits}')
    os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
    from vllm.model_executor.layers.attention import Attention
    if not getattr(Attention, '_e98', False):                           # = vllm111.install's rotation patch
        of = Attention.forward
        def fwd(self, query, key, value, output_shape=None, output_dtype=None):
            D = self.head_size; H = getattr(self, '_e98H', None)
            if H is None or key is None: return of(self, query, key, value, output_shape=output_shape, output_dtype=output_dtype)
            dt = query.dtype
            q = (query.reshape(-1, D).float() @ H).to(dt).view(query.shape)
            k = (key.reshape(-1, D).float() @ H).to(dt).view(key.shape)
            v = (value.reshape(-1, D).float() @ H).to(dt).view(value.shape)
            out = of(self, q, k, v, output_shape=output_shape, output_dtype=output_dtype)
            return (out.reshape(-1, D).float() @ H.t()).to(out.dtype).view(out.shape)
        oi = Attention.__init__
        def init(self, *a, **kw):
            oi(self, *a, **kw)
            if self.head_size == 256: self._e98H = V.hadamard(256, torch.device('cuda', torch.cuda.current_device()))
        Attention.forward = fwd; Attention.__init__ = init; Attention._e98 = True
    V._patch_sched()
    import importlib
    C = getattr(importlib.import_module('vllm.v1.attention.backends.triton_attn'), 'TritonAttentionImpl')
    if getattr(C, '_e113', False): return
    of2 = C.forward
    def fwd2(self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None, **kw):
        if attn_metadata is None or kv_cache.numel() == 0:
            return of2(self, layer, query, key, value, kv_cache, attn_metadata, output=output, output_scale=output_scale, output_block_scale=output_block_scale, **kw)
        D = self.head_size; nkv = self.num_kv_heads
        if getattr(self, '_e111l', None) is None: self._e111l = V._att_index(layer)
        md2 = _pre(self, query, kv_cache, attn_metadata, nkv, D)
        if E['bits'] is not None: V.kv_fq(self, kv_cache, md2, 0, nkv, D)
        r = of2(self, layer, query, key, value, kv_cache, md2, output=output, output_scale=output_scale, output_block_scale=output_block_scale, **kw)
        if E['bits'] is not None: V.kv_fq(self, kv_cache, md2, 1, nkv, D)
        return r
    C.forward = fwd2; C._e113 = True
    print(f'[vllm113] patched TritonAttentionImpl bits {bits} scorer {scorer} lut {None if lut is None else (int(lut[128]), int(lut[-1]))}', flush=True)
