"""E-0127 p1: host-side controller of the online ladder: per-request byte ledger, cut decisions, application through vllm127.
Ledger of a request holding L cached tokens (bytes): KV = RING + up128(L) x sum_u (32 w_u + 8) (bytes116 / sched121 conventions; the bf16 ring is charged from token 0)
  + state = sum_h head_bytes(w_h) (fp32 head 4 d_k d_v = 65,536) + conv 1,179,648 + (once any head is cut: codec scratch 2,162,688 + per cut head PW queue 8 (d_k + d_v + 8)
  = 2,112 B + 4 B per layer that has a cut head)  + QRING 2 MiB + STAGE 1 MiB.   (the PW queue / scratch are charged although the fake-quant state has no queue: the ledger is the
  one a real codec holds, as plan118 / plan121 count it.)
Rule (per request, before each engine step): L_next = tokens in the cache after this step; while ledger(L_next) > M and the ladder has cuts left: take the next cut (the request's own
pointer into the ladder). Cuts taken in one step are applied together (KV units one by one, in ladder order; state heads: one re-encode per (layer, head) at its final width).
If the ladder is exhausted and ledger(L_next + 1) > M the request is told to stop after this step (max_tokens = outputs + 1): flag 'exhausted'."""
import json
import numpy as np
import bytes116 as BY
import vllm127 as V127

D = 128; FP32_HEAD = 4 * D * D; CONV = 1179648; SCR = 2162688; QPH = 8 * (D + D + 8)
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)


class Ledger:
    def __init__(s, kv_start=4, state_start=32):
        s.kv_w = [kv_start] * 64; s.st_w = [state_start] * 768
        s.kvsum = sum(32 * w + 8 for w in s.kv_w); s.stb = sum(head_bytes(w) for w in s.st_w)
        s.ncut = sum(1 for w in s.st_w if w < 32); s.layers_cut = {i // 32 for i, w in enumerate(s.st_w) if w < 32}

    def bytes(s, L):
        st = s.stb + CONV + ((SCR + s.ncut * QPH + 4 * len(s.layers_cut)) if s.ncut else 0)
        return s.RING + BY.up(L) * s.kvsum + st + BY.QRING + BY.STAGE

    def cut(s, st):
        if st['kind'] == 'kv':
            u = st['idx']; s.kvsum -= 32 * (s.kv_w[u] - st['w_to']); s.kv_w[u] = st['w_to']
        else:
            i = st['idx']; s.stb += head_bytes(st['w_to']) - head_bytes(s.st_w[i]); s.st_w[i] = st['w_to']
            s.ncut = sum(1 for w in s.st_w if w < 32)
            if st['w_to'] < 32: s.layers_cut.add(i // 32)


Ledger.RING = 8388928


class Ctl:
    def __init__(s, eng, ladder, M, kv_start=4, state_start=32, log=None):
        s.sch = eng.engine_core.engine_core.scheduler; s.steps = ladder['steps']; s.M = int(M); s.kv_start = kv_start; s.state_start = state_start
        s.R = {}; s.log = log; s.force_at = 0; s.force_n = 10 ** 9
        s.gatt, s.gst = {}, {}
        for g, grp in enumerate(s.sch.kv_cache_config.kv_cache_groups):
            for nm in grp.layer_names:
                i = int(nm.split('layers.')[1].split('.')[0])
                if i % 4 == 3: s.gatt[i // 4] = g
                else: s.gst[i - i // 4] = g
        assert len(s.gatt) == 8 and len(s.gst) == 24, (len(s.gatt), len(s.gst))
        s.S = dict(cuts_kv=0, cuts_state=0, exhausted=0, over_viol=0, max_over=-10 ** 12, audited=0, max_ledger=0, len_mismatch=0, steps_with_cuts=0, expected_reenc=0, len_delta={})

    def _st(s, rid):
        r = s.R.get(rid)
        if r is None: r = s.R[rid] = dict(led=Ledger(s.kv_start, s.state_start), ptr=0, nkv=0, nst=0, exhausted=False, peak=0, first_cut_len=None, last_len=0)
        return r

    def before_step(s):
        todo = []
        for req in list(s.sch.running):
            if req.num_computed_tokens < req.num_prompt_tokens: continue
            rid = req.request_id; r = s._st(rid)
            L = req.num_computed_tokens + 1; r['last_len'] = L
            d_ = req.num_computed_tokens - (req.num_tokens - 1)
            if d_: s.S['len_mismatch'] += 1
            s.S['len_delta'][d_] = s.S['len_delta'].get(d_, 0) + 1
            led = r['led']; batch = []
            while (led.bytes(L) > s.M or (s.force_at and L >= s.force_at and r['ptr'] < s.force_n)) and r['ptr'] < len(s.steps):
                st = s.steps[r['ptr']]; r['ptr'] += 1; led.cut(st); batch.append(st)
            if batch:
                if r['first_cut_len'] is None: r['first_cut_len'] = L
                s._apply(req, batch, L - 1); s.S['steps_with_cuts'] += 1
            b = led.bytes(L); r['peak'] = max(r['peak'], b); s.S['audited'] += 1; s.S['max_ledger'] = max(s.S['max_ledger'], b)
            if b > s.M: s.S['over_viol'] += 1; s.S['max_over'] = max(s.S['max_over'], b - s.M)
            if r['ptr'] >= len(s.steps) and led.bytes(L + 1) > s.M and not r['exhausted']:
                r['exhausted'] = True; s.S['exhausted'] += 1; req.max_tokens = req.num_output_tokens + 1

    def _apply(s, req, batch, n_cached):
        ids = s.sch.kv_cache_manager.get_block_ids(req.request_id); r = s.R[req.request_id]
        ncg = max(0, (n_cached - 1) // 128 - 1)
        stitems = {}
        for st in batch:
            if st['kind'] == 'kv':
                u = st['idx']; l, h, kk = u // 8, (u % 8) // 2, u % 2
                blocks = [int(b) for b in ids[s.gatt[l]]]
                V127.kv_cut(l, blocks[0], h, kk, st['w_to'], blocks, ncg); r['nkv'] += 1; s.S['cuts_kv'] += 1
            else:
                i = st['idx']; j, h = i // 32, i % 32
                slot = int(ids[s.gst[j]][0]); stitems.setdefault(j, []).append((slot, h, st['w_to'])); r['nst'] += 1; s.S['cuts_state'] += 1
        for j, it in stitems.items():
            s.S['expected_reenc'] += len({(a_, b_) for a_, b_, _ in it}); V127.state_cut(j, it)
