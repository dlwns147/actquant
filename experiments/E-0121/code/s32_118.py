"""E-0118 p1 (2): fp32 heads (plan width 32) in the vLLM GGA+PW codec path (vllm111 LSP / SPK), without touching the codec kernels.
  - The codec kernels get the KERNEL plan (32 -> 16: those heads run as fp16 pivots inside the store; their outputs are then replaced).
  - Each GDN layer with fp32 heads keeps a shadow fp32 state [ROWS, n32, V, K] (vLLM layout); a slot gets a compact row the first time it is
    prefilled (slot -> row map, reused when vLLM reuses the slot; ROWS = env E118_S32_ROWS, asserted) (simulation memory; the byte ledger
    counts 4 d_k d_v per fp32 head by the extended statecodecs formula, and the unused fp16 copy is not counted).
  - Prompt end (gdn_prefill_encode): shadow[slot] = vLLM's own fp32 prompt-end state of those heads (copied BEFORE the codes overwrite the slot).
  - Decode: after the codec step, those heads run vLLM's own fused_sigmoid_gating_delta_rule_update (the fp32 path's kernel, captured before
    vllm111 patches the module global) on the shadow with the row's raw A_log / a / b / dt_bias, the v-head slices and their k-heads
    (h // REP, duplicated so the sliced call maps head to head), and their outputs replace the codec's.
  - CHECK (E118_S32_CHECK=1): every decode call also runs the same kernel on a FULL-head fp32 state whose fp32-head slices equal the shadow
    (other heads zero) and asserts the fp32 heads' outputs and new states are bitwise equal to the sliced run (= "fp32 heads are bit-identical
    to the fp32 path"). Counts in STATS. STATUS (p1): this per-call harness DISAGREES on almost every call (huge values in the full-head
    call; cause not found) while the sliced outputs match the codec's fp16-pivot outputs to <= 3e-5; it is NOT used as evidence. The end-to-end
    check used instead: plan_ALL32 (every head 32) through this path vs arm PK (vLLM fp32 path), 20 items x 2,048 tokens.
p3: env E118_S32_SKIPINIT=1 -> S['live'] = False until run118 sets it True after LLM() is built: vLLM's init dummy runs (profile / capture,
  max-seqs dummy slots each, outputs discarded) then neither take shadow rows nor run the sliced fp32 call (with plan_ALL32 at max-seqs 96 they
  took > 256 rows = 12.9 GB before the first real request). Default (unset) = the p2 behaviour, unchanged.
p3 (0) FOUND: vLLM's fused_sigmoid_gating kernel treats state index 0 as NULL_BLOCK_ID (no load = zero initial state, no store), and the
  compact row map gives row 0 to the first slot seen -> the request owning shadow row 0 runs its fp32 heads (in the layers of that slot's GDN
  layer group) from a zero state at every decode step. Env E118_S32_ROW0FIX=1 starts the compact rows at 1 (row 0 never used); default (unset)
  = the p2 path, unchanged.
E-0121 p1d: env E121_S32_RECLAIM selects how rows come back when the 'ROWS' fresh rows run out:
  'p1c' (default, the p1c rule, kept for reproduction) = rows whose slot was not in the last decode step (found WRONG in p1d: the step counter
  moves at the first fp32-head layer, so the rows of the other GDN groups of LIVE requests look stale inside a forward).
  'dead' = only rows whose slot vLLM's BlockPool.free_blocks returned (ref_cnt 0: request finished / preempted; prefix caching is off) and
  that no prefill has taken again since. Until the fresh rows run out both rules leave the p1 / E-0118 row map unchanged.
  Owner check (always on): STATS dec_unmapped = decode slots (>= 0) with no shadow row, dec_dead = decode slots vLLM had freed (only with
  E121_S32_OWNERCHK=1, costs a host sync); E121_S32_OWNERCHK=abort raises at the first unmapped decode slot (prints j, step, counts).
usage: s32_118.install(plan_path) after vllm118.install('SPK', lut) and with E67 pointing at a dir whose results/gga_plan.pt is the kernel plan."""
import os
import torch
import vllm111 as V

STATS = dict(pre_rows=0, dec_calls=0, dec_rows=0, check_ok=0, check_fail=0, max_abs_diff=0.0)
S = dict(h32={}, shadow={}, ctx=None, ofs=None, check=os.environ.get('E118_S32_CHECK', '0') == '1', rowmap=None, nrows=int(os.environ.get('E118_S32_ROW0FIX', '0') == '1'), cap=int(os.environ.get('E118_S32_ROWS', '160')), step=0,
         live=os.environ.get('E118_S32_SKIPINIT', '0') != '1', reclaim=os.environ.get('E121_S32_RECLAIM', 'p1c'), dead=set(),
         ownerchk=os.environ.get('E121_S32_OWNERCHK', '0'))


def _hook_free():
    """p1d: mark GDN state slots that vLLM frees (BlockPool.free_blocks, block ref_cnt -> 0). Single process (VLLM_ENABLE_V1_MULTIPROCESSING=0)."""
    from vllm.v1.core.block_pool import BlockPool
    if getattr(BlockPool, '_e121_free', False): return
    of = BlockPool.free_blocks
    def free_blocks(self, ordered_blocks, *a, **kw):
        bl = list(ordered_blocks); r = of(self, bl, *a, **kw)
        for b in bl:
            if not b.is_null and b.ref_cnt == 0: S['dead'].add(int(b.block_id))
        STATS['freed_blocks'] = STATS.get('freed_blocks', 0) + len(bl)
        return r
    BlockPool.free_blocks = free_blocks; BlockPool._e121_free = True


def _rows(ix):
    """vLLM state slot -> compact shadow row (padding slot < 0 -> -1)."""
    return torch.where(ix >= 0, S['rowmap'][ix.clamp_min(0)], torch.full_like(ix, -1))


def kernel_plan(plan_path, out_path):
    d = torch.load(plan_path, map_location='cpu'); p = {}
    for k, (b, w) in d['plan'].items(): p[k] = (torch.where(b == 32, torch.full_like(b, 16), b), w)
    d2 = dict(d); d2['plan'] = p; d2['candidates'] = [2, 4, 6, 8]; torch.save(d2, out_path); return out_path


def install(plan_path):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    d = torch.load(plan_path, map_location='cpu')
    keys = sorted(d['plan'])
    for j, k in enumerate(keys):
        h = torch.nonzero(d['plan'][k][0] == 32).flatten()
        if h.numel(): S['h32'][j] = h
    S['ofs'] = getattr(QG, '_e118_ofs', None)
    assert S['ofs'] is not None, 'capture the original kernel first (capture())'
    old_ls, old_dec, old_pre = V._ls_decode, V.gdn_decode, V.gdn_prefill_encode

    def ls_decode(ofs, j, A_log, a, b, dt_bias, q, k, v, initial_state, inplace_final_state, cu_seqlens, ssm_state_indices, qkn, beta_scale, kw):
        N = q.shape[1]; S['ctx'] = dict(A_log=A_log, a=a[:N], b=b[:N], dt_bias=dt_bias, slot=ssm_state_indices[:N].long(), j=j)
        try: return old_ls(ofs, j, A_log, a, b, dt_bias, q, k, v, initial_state, inplace_final_state, cu_seqlens, ssm_state_indices, qkn, beta_scale, kw)
        finally: S['ctx'] = None

    def gdn_decode(q, k, v, g, beta, idx, j):
        if j not in S['h32'] or not S['live']: return old_dec(q, k, v, g, beta, idx, j)
        q0, k0, v0 = q.clone(), k.clone(), v.clone()                     # the fp32 heads read the inputs as the model gave them
        o = old_dec(q, k, v, g, beta, idx, j)
        STATS['inputs_changed_by_codec'] = STATS.get('inputs_changed_by_codec', 0) + int(not (torch.equal(q, q0) and torch.equal(k, k0) and torch.equal(v, v0)))
        q, k, v = q0, k0, v0
        c = S['ctx']; assert c is not None and c['j'] == j
        ix = idx.long(); m = torch.isin(c['slot'], ix); assert torch.equal(c['slot'][m], ix)
        h = S['h32'][j].to(q.device); Hv, Hk = v.shape[1], k.shape[1]; rep = Hv // Hk; kh = h // rep; N = ix.numel()
        sh = S['shadow'][j]; rix = _rows(ix)
        nu = int(((ix > 0) & (rix < 0)).sum())                             # p1d owner check (slot 0 = vLLM's null block / padding)
        if nu:
            STATS['dec_unmapped'] = STATS.get('dec_unmapped', 0) + nu; STATS.setdefault('dec_unmapped_first', dict(j=j, step=S['step'], n=nu, N=int(ix.numel())))
            if S['ownerchk'] == 'abort':
                us = ix[(ix > 0) & (rix < 0)].tolist()
                raise AssertionError(('p1d owner check: live decode slots without a shadow row', dict(j=j, step=S['step'], n=nu, N=int(ix.numel()),
                                      slots_dead=sum(s in S['dead'] for s in us), recycles=STATS.get('recycles'), rows_recycled=STATS.get('rows_recycled'),
                                      rows_hwm=STATS.get('rows_hwm'), pre_rows=STATS['pre_rows'])))
        if S['ownerchk'] in ('1', 'abort'):
            dd = sum(s in S['dead'] for s in ix.tolist() if s > 0)
            if dd: STATS['dec_dead'] = STATS.get('dec_dead', 0) + dd
        if j == min(S['h32']): S['step'] += 1
        S['last'][rix[rix >= 0]] = S['step']
        q32 = q[:, kh].contiguous()[None]; k32 = k[:, kh].contiguous()[None]; v32 = v[:, h].contiguous()[None]
        a32 = c['a'][m][:, h].contiguous(); b32 = c['b'][m][:, h].contiguous()
        cu = torch.arange(N + 1, dtype=torch.int32, device=q.device)
        chk = S['check']
        if chk:
            val = (ix >= 0) & (rix >= 0); vix = rix[val]
            if vix.numel() == 0 or vix.unique().numel() != vix.numel(): chk = False; STATS['check_skipped'] = STATS.get('check_skipped', 0) + 1   # padding / dummy rows
        if chk:
            full = torch.zeros(N, Hv, *sh.shape[2:], dtype=sh.dtype, device=sh.device); full[val] = full[val].index_copy(1, h, sh.index_select(0, vix))
            fidx = torch.where(val, torch.arange(N, device=q.device), torch.full_like(ix, -1)).to(torch.int32)
        o32, _ = S['ofs'](A_log=c['A_log'][h].contiguous(), a=a32, b=b32, dt_bias=c['dt_bias'][h].contiguous(), q=q32, k=k32, v=v32, initial_state=sh,
                          inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=rix.to(torch.int32), num_accepted_tokens=None,
                          use_qk_l2norm_in_kernel=True, beta_scale=1.0)
        if chk:
            of, _ = S['ofs'](A_log=c['A_log'], a=c['a'][m].contiguous(), b=c['b'][m].contiguous(), dt_bias=c['dt_bias'], q=q[None], k=k[None], v=v[None],
                             initial_state=full, inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=fidx,
                             num_accepted_tokens=None, use_qk_l2norm_in_kernel=True, beta_scale=1.0)
            of = of.reshape(N, Hv, -1); ok = torch.equal(of[val][:, h], o32.reshape(N, h.numel(), -1)[val]) and torch.equal(full[val][:, h], sh.index_select(0, vix))
            STATS['check_ok' if ok else 'check_fail'] += 1
            if not ok and os.environ.get('E118_S32_DIAG') and STATS.get('diag', 0) < 2:
                STATS['diag'] = STATS.get('diag', 0) + 1; o3 = o32.reshape(N, h.numel(), -1)[val].float(); f3 = of[val][:, h].float(); c3 = o.reshape(N, Hv, -1)[val][:, h].float()
                print('[s32_118] DIAG j', j, 'N', N, 'nval', int(val.sum()), 'h', h.tolist(), 'sliced-vs-codec', float((o3 - c3).abs().max()), 'full-vs-codec', float((f3 - c3).abs().max()),
                      'codec_max', float(c3.abs().max()), 'sh_max', float(sh.index_select(0, vix).abs().max()), 'st_eq', torch.equal(full[val][:, h], sh.index_select(0, vix)),
                      'idx', ix.tolist()[:8], 'a_shape', tuple(c['a'].shape), 'm_sum', int(m.sum()), flush=True)
            if not ok: STATS['max_abs_diff'] = max(STATS['max_abs_diff'], float((of[val][:, h].float() - o32.reshape(N, h.numel(), -1)[val].float()).abs().max()))
        o = o.clone(); o[:, h] = o32.reshape(N, h.numel(), -1).to(o.dtype)          # kernel output [1, 1, N, n32, V]
        STATS['dec_calls'] += 1; STATS['dec_rows'] += N
        return o

    def prefill_encode(ssm_state, idx, j):
        if j in S['h32'] and S['live']:
            ix = idx.long(); h = S['h32'][j].to(ssm_state.device)
            if S['rowmap'] is None:
                S['cap'] = int(S['cap']); dv = ssm_state.device
                S['rowmap'] = torch.full((ssm_state.shape[0],), -1, dtype=torch.long, device=dv)
                S['rowslot'] = torch.full((S['cap'],), -1, dtype=torch.long, device=dv); S['last'] = torch.full((S['cap'],), -1, dtype=torch.long, device=dv)
                S['free'] = []                                              # p1c: rows given back by finished / preempted requests
            if S['dead']: S['dead'].difference_update(ix.tolist())         # p1d: slots prefilled now are live again
            new = ix[S['rowmap'][ix] < 0].unique()
            if new.numel():
                n = int(new.numel()); take = []
                while S['free'] and len(take) < n: take.append(S['free'].pop())
                fresh = min(n - len(take), S['cap'] - S['nrows'])
                if len(take) + fresh < n:
                    if S['reclaim'] == 'dead':                              # p1d: rows of slots vLLM freed and nobody prefilled again
                        dl = torch.tensor(sorted(S['dead']), dtype=torch.long, device=ix.device); dl = dl[(dl >= 0) & (dl < S['rowmap'].numel())]
                        dr = S['rowmap'][dl]; stale = dr[dr >= 0]
                    else:                                                   # p1c recycle: a row whose slot was not in the last decode step (WRONG, see header)
                        stale = torch.nonzero((S['rowslot'] >= 0) & (S['last'] < S['step'])).flatten()
                    STATS['recycles'] = STATS.get('recycles', 0) + 1
                    if stale.numel(): S['rowmap'][S['rowslot'][stale]] = -1; S['rowslot'][stale] = -1; S['free'] += stale.tolist(); STATS['rows_recycled'] = STATS.get('rows_recycled', 0) + int(stale.numel())
                    while S['free'] and len(take) < n: take.append(S['free'].pop())
                    fresh = min(n - len(take), S['cap'] - S['nrows'])
                assert len(take) + fresh == n, ('E118_S32_ROWS too small even after recycling', S['nrows'], S['cap'], n)
                rows = take + list(range(S['nrows'], S['nrows'] + fresh)); S['nrows'] += fresh
                rr = torch.tensor(rows, dtype=torch.long, device=ix.device)
                S['rowmap'][new] = rr; S['rowslot'][rr] = new; S['last'][rr] = S['step']
                STATS['rows_hwm'] = max(STATS.get('rows_hwm', 0), S['nrows'] - len(S['free'])); STATS['rows_cap'] = S['cap']
            S['last'][S['rowmap'][ix]] = S['step']                          # p1c: rows prefilled now are live (also a reused slot that still maps to its old row)
            if j not in S['shadow']:
                S['shadow'][j] = torch.zeros(S['cap'], h.numel(), *ssm_state.shape[2:], dtype=torch.float32, device=ssm_state.device)
            S['shadow'][j].index_copy_(0, S['rowmap'][ix], ssm_state.index_select(0, ix)[:, h].float())
            z = int((S['rowmap'][ix] == 0).sum())                          # p3: count only (prefill rows of fp32-head layers whose slot owns shadow row 0)
            if z: STATS['row0_layer_prefills'] = STATS.get('row0_layer_prefills', 0) + z; r0 = STATS.setdefault('row0_layers', {}); r0[j] = r0.get(j, 0) + z
            if j == min(S['h32']): STATS['pre_rows'] += int(ix.numel())
        return old_pre(ssm_state, idx, j)

    V._ls_decode = ls_decode; V.gdn_decode = gdn_decode; V.gdn_prefill_encode = prefill_encode
    _hook_free(); STATS['reclaim'] = S['reclaim']
    print(f'[s32_118] fp32 heads per layer { {j: int(h.numel()) for j, h in S["h32"].items()} } check {S["check"]} reclaim {S["reclaim"]} ownerchk {S["ownerchk"]} rows {S["cap"]}', flush=True)


def capture():
    """call BEFORE vllm111._patch_gdn (vllm118.install): keep vLLM's own fp32 decode kernel."""
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    if not hasattr(QG, '_e118_ofs'): QG._e118_ofs = QG.fused_sigmoid_gating_delta_rule_update
