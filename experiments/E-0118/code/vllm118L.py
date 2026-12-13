"""E-0118 p4: long-input fallback = vllm118 (PK schedule + SnapKV-D cap-hit fallback) with PROMPT PROTECTION OFF.
vllm113 / vllm118 are imported unchanged; two of vllm113's module functions are replaced at install time (fwd2 / _pre look them up by name):
  - _step: = vllm113._step except that the protected length P is 0 for every row (vllm113 sets P = prompt length at prefill). Then
    B_b = lut[0] = N is ONE total budget (sched118.Sched.Bb(0): the bytes116 ledger at the compaction step with nothing protected), a compaction
    happens at a decode step whose compact length c >= N + 128 and keeps N tokens: per KV head the top (N - 128) SnapKV-D scores among ALL
    positions [0, c - 128) (prompt included) + the recent 128-token window; groups from 0 are re-coded at 2 bits (vllm113 rule with P = 0).
    Counts STATS['evicted_tokens'] (sum of c - N over compaction rows) and STATS['evict_rows'].
  - _pre: = vllm113._pre, then for every PREFILL row the last min(32, prompt) queries of this layer are written into the row's obs ring at
    positions (p % 32) of its GDN slot (vllm113 sends prefill queries to a dummy slot because its compaction only scores decode queries).
    So a compaction at the first decode step (c = P >= N + 128: the prompt itself does not fit) is classic SnapKV: obs = the last 32 prompt
    queries. Later rounds see decode queries as in vllm113.
Prefill is one forward over the whole prompt (chunked prefill off, as p1-p3 / E-0106): the prompt attends to itself in bf16 before any
eviction, and the full prompt sits in vLLM's bf16 blocks until the first decode step (harness memory, not ledger memory; see feas118p4).
sched118 guarantees eviction only at width 2: N > T3 + 128 is asserted at install."""
import torch
import vllm113 as E113
import vllm118 as V118

STATS = dict(evicted_tokens=0, evict_rows=0, prefill_ring_rows=0)


def _step(md, nb, dev):
    """= vllm113._step with P = 0 (no protected prompt)."""
    T, E = E113.T, E113.E
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]
    if T['C'] is None:
        T['C'] = torch.zeros(nb, dtype=torch.int64, device=dev); T['P'] = torch.zeros(nb, dtype=torch.int64, device=dev)
        T['SLOT'] = torch.full((nb,), -1, dtype=torch.int64, device=dev)
    key = bt[:R, 0].long(); ql = (qsl[1:R + 1] - qsl[:R]).long(); dec = ql == 1; e = sl[:R].long()
    slot = E113._gdn_slots(R)
    if slot is None:
        E113.STATS['no_gdn_steps'] = E113.STATS.get('no_gdn_steps', 0) + 1; slot = torch.full_like(key, -1)
    pre = ~dec
    T['P'][key] = torch.where(pre, torch.zeros_like(e), T['P'][key]); T['C'][key] = torch.where(pre, e, T['C'][key])   # p4: P = 0
    old = T['SLOT'][key]
    E113.STATS['slot_mismatch'] += int(((old != slot) & dec & (old >= 0)).sum()) if E['check'] else 0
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
    md2 = E113.dataclasses.replace(md, seq_lens=seqc.to(sl.dtype))
    st = dict(md2=md2, R=R, key=key, dec=dec, e=e, cnew=cnew, cprev=cprev, P=P, Bb=Bb, slot=slot, ql=ql, qsl=qsl[:R].long(), nev=nev,
              evr=(torch.nonzero(ev).flatten().tolist() if nev else []))
    E113.STATS['steps'] += 1; E113.STATS['prefill_rows'] += int(pre.sum()) if E['check'] else 0
    if nev:
        E113.STATS['evict_rounds'] += 1; E113.STATS['evict_rows'] += nev
        STATS['evict_rows'] += nev; STATS['evicted_tokens'] += int((cprev - P - Bb)[ev].sum())
        if E['check']:                                                   # known-answer: the evicting row's obs ring (its GDN slot) was written
            for r in st['evr']:
                s_ = min(int(slot[r]), max(T['ns'] - 1, 0)) if 'ns' in T else -1
                for l, ring in T['ring'].items():
                    z = int((ring[s_].abs().amax(dim=(-1, -2)) == 0).sum()) if s_ >= 0 else -1
                    STATS['ring_zero_rows' if z else 'ring_ok_rows'] = STATS.get('ring_zero_rows' if z else 'ring_ok_rows', 0) + 1
    T['step'] = st
    return st


def install(arm, N, T3):
    assert N > T3 + 128, ('eviction must happen at width 2 only', N, T3)
    E113._step = _step                                                   # before vllm118 wraps E113._step with its over-cap check
    lut = torch.full((2048,), N, dtype=torch.int64, device='cuda')
    V118.install(arm, lut)
    opre = E113._pre

    def pre(impl, query, kv_cache, md, nkv, D):
        md2 = opre(impl, query, kv_cache, md, nkv, D)
        T = E113.T; st = T['step']; l = impl._e111l
        if 'ns' in T and l in T['ring'] and bool((~st['dec']).any()):
            ring = T['ring'][l]; OBS = E113.E['obs']
            for r in torch.nonzero((~st['dec']) & (st['slot'] >= 0)).flatten().tolist():
                q0 = int(st['qsl'][r]); ql = int(st['ql'][r]); e = int(st['e'][r]); n = min(ql, OBS)
                pos = torch.arange(e - n, e, device=query.device) % OBS
                ring[min(int(st['slot'][r]), ring.shape[0] - 2), pos] = query[q0 + ql - n:q0 + ql]
                if l == 0: STATS['prefill_ring_rows'] += 1
        return md2
    E113._pre = pre
    print(f'[vllm118L] arm {arm} prompt protection OFF, N {N} T3 {T3}', flush=True)
