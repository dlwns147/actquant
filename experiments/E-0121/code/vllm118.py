"""E-0118 p1: PK (vllm111 progressive KV, per-layer thresholds E111_PK) + SnapKV-D cap-hit fallback (vllm113 compaction / scorer), fp32 state (arm PK)
or GGA@4+PW state from the prompt end (arm SPK = vllm111 'LSP' path with LSTAR = 0). vllm111 / vllm113 are E-0118 COPIES, imported unchanged.
How the two are joined (no kernel is new):
  - vllm113.install(2, 'snap', lut) patches TritonAttentionImpl: per step compact lengths (md2), obs-query ring, compaction at c - P == B_b + 128,
    re-coding of the moved groups at E['bits'] = 2 (sched118 guarantees eviction only happens at the lowest width: P + B_b > T3).
  - V.CFG is then set to kv_bits 'P', so vllm113's kv_fq calls (pre: decode due group / stage crossing; post: prompt groups) run vllm111's
    _kvq_prog on the COMPACT lengths (the stage follows the retained length, which is what occupies memory).
  - SPK: vllm111._patch_gdn with CFG arm 'LSP' and LSTAR 0 (env E111_LSTAR=0 before import): the prompt-end state is encoded, decode = codec.
  - lut = None (or B_b >= cap): nothing is evicted; md2.seq_lens == seq_lens and the token copy is onto itself (E-0113 bit-exact check).
Run-time check (CHECK): after every step's compaction, no decode row holds more than P + B_b + 128 + 1 tokens -> STATS['over_rows']."""
import os
import torch
import vllm111 as V
import vllm113 as E113

STATS = dict(over_rows=0, max_excess=-10 ** 9, checked_steps=0)


def install(arm, lut):
    assert arm in ('PK', 'SPK')
    assert 'E111_PK' in os.environ and os.environ.get('E111_LSTAR', '0') == '0'
    E113.install(2, 'snap', lut)
    V.CFG.update(kv_bits='P', state='S2_GGA_PW' if arm == 'SPK' else None, rot=True, arm='LSP' if arm == 'SPK' else 'PK')
    if arm == 'SPK':
        V._patch_gdn()
    if lut is not None:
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
    print(f'[vllm118] arm {arm} PK {os.environ["E111_PK"][:200]} lut {None if lut is None else (int(lut[100]), int(lut[-1]))}', flush=True)
