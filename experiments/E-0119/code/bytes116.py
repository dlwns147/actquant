"""E-0116 exec_1 byte ledger = COPY of E-0113 bytes113.py (functions tok_bytes / kv_bytes / ws_bytes / peak / solve kept verbatim: they define the B_b
the runner actually uses, run113 --Bb audit) + ONE ledger for PK and every eviction arm at the binding step, including live transients.

Unified ledger (same conventions for every arm; PK's are E-0111 pm111.py / reservation.json 'model'):
  KV(b, n)   = b < 16: ring 8,388,928 (engine98x bf16 ring, pm111 value) + per_tok[b] * up128(n)  (codes + fp16 scale/min, g128; allocation granule 128)
               b = 16: 32,768 * n                                                         (pm111 kvl, no granule)
  fixed      = fp32 GDN state 50,331,648 + conv state 1,179,648 (E-0111 R = PK arena + fixed; dec_scratch / conv_ws = model activations, outside R for
               every arm, as in E-0111)
  PK         : per layer j, width by stage(L) = #{T_k < L} -> [16, 8, 4, 2]; peak over L <= P + 16384 (+ one g128 staging group, 1 MiB, at a stage
               crossing, when the stored groups are re-quantized in place from their stored values)
  eviction arm (SnapKV-D / R-KV, width b), at a compaction step (the binding step: the cache is fullest and the scorer runs):
     live tokens n = P + B_b + 128 (eviction buffer) + 1 (this step's token, written before compaction)
     + persistent obs-query ring 32 x 16 q-heads x 256 x bf16 x 8 layers = 2,097,152
     + one layer's scorer transient: fp32 logits 16 x 32 x n x 4 (softmax in place), head scores 4 n 4, pooled 4 n 4, top-k idx 4 B_b 8
       (R-KV + importance 4 n 4, redundancy 4 n 4, key-sum 4 x 256 x 4)
     + compaction staging (b < 16): one re-coded g128 group of one layer dequantized in fp32 (128 x 4 heads x 256 x K,V x 4 B = 1 MiB); the
       in-place compaction is order-preserving (destination <= source), so no second copy of the retained KV is needed.
  simulator extras (fake-quant harness only, NOT in the budget; the harness keeps vLLM's bf16 blocks anyway): gathered bf16 K/V copy of the row
     (4096 n), fp32 key copy (4096 n), second logits buffer (softmax output 2048 n), q fp32 (524,288), new K/V gather (4096 B_b), R-KV normalized
     keys + product (2 x 4096 n_cand).
usage: python bytes116.py <reservation_pm.json> <mem111.json> <reservation.json (model)> <P_min> <P_max> <out json>"""
import json, sys

NL, NKV, D, HQ = 8, 4, 256, 16
TOK_BF16 = NL * NKV * D * 2 * 2                  # K + V bytes per token, all attention layers, bf16 = 32768
RING = 256 * TOK_BF16                            # engine98x bf16 ring (intercept of the measured slice)
WIN, BUF, OBS = 128, 128, 32


def tok_bytes(b): return TOK_BF16 if b == 16 else NL * NKV * D * 2 * b // 8 + NL * NKV * D * 4 // 128 + NL * NKV * 4 * (D // 128)


def kv_bytes(b, c): return c * tok_bytes(b) + (0 if b == 16 else RING)


def ws_bytes(c, Bb, scorer):
    ring = OBS * HQ * D * 2 * NL
    tr = HQ * OBS * c * 4 + NKV * c * 4 + NKV * Bb * 8
    if scorer == 'rkv': tr += NKV * D * 4 + NKV * c * 4
    return ring + tr


def peak(b, P, Bb, scorer, fixed):
    c = P + Bb + BUF
    return dict(kv=kv_bytes(b, c), ws=ws_bytes(c, Bb, scorer), fixed=fixed, total=kv_bytes(b, c) + ws_bytes(c, Bb, scorer) + fixed, c=c)


def solve(b, P, scorer, R, fixed):
    lo, hi = 0, 1 << 20
    while lo < hi:
        m = (lo + hi + 1) // 2
        if peak(b, P, m, scorer, fixed)['total'] <= R: lo = m
        else: hi = m - 1
    return lo


# ============================================================================================ E-0116 unified ledger
CAP = 16384
STAGE = 128 * NKV * D * 2 * 4                    # one g128 group of one layer, K + V, fp32 = 1 MiB
QRING = OBS * HQ * D * 2 * NL                    # 2 MiB


def up(x, g=128): return (x + g - 1) // g * g


class Ledger:
    def __init__(s, model):
        s.PT = {int(b): v for b, v in model['per_tok'].items()}; s.RING = model['ring']
        s.fixed = model['fp32_state'] + model['conv_state']

    def kv(s, b, n):
        return 32768 * n if b == 16 else s.RING + s.PT[b] * up(n)

    def evict(s, b, P, Bb, scorer):
        """components at the compaction step (bytes)."""
        n = P + Bb + BUF + 1
        comp = dict(kv_codes=(up(n) * NL * NKV * D * 2 * b // 8) if b < 16 else 0, kv_scales=(up(n) * 512) if b < 16 else 0,
                    kv_bf16_ring=s.RING if b < 16 else 0, kv_bf16_all=32768 * n if b == 16 else 0,
                    state_fp32=None, conv=None, query_ring=QRING,
                    logits=HQ * OBS * n * 4, head_scores=2 * NKV * n * 4, topk_idx=NKV * Bb * 8,
                    rkv=(2 * NKV * n * 4 + NKV * D * 4) if scorer == 'rkv' else 0, staging=STAGE if b < 16 else 0)
        assert b == 16 or comp['kv_codes'] + comp['kv_scales'] + comp['kv_bf16_ring'] == s.kv(b, n), (b, n)
        comp['state_fp32'] = 50331648; comp['conv'] = s.fixed - 50331648
        tot = sum(comp.values())
        nc = max(n - P - WIN, 0)
        sim = dict(gather_kv_bf16=4096 * (n - 1), key_fp32=4096 * (n - 1), softmax_out=HQ * OBS * (n - 1) * 4, q_fp32=OBS * HQ * D * 4,
                   new_kv=4096 * Bb, rkv_norm=(2 * 4096 * nc) if scorer == 'rkv' else 0)
        return dict(n_live=n, comp=comp, total=tot, sim_extra=sum(sim.values()), sim=sim)

    def solve(s, b, P, scorer, R):
        lo, hi = 0, 1 << 16
        while lo < hi:
            m = (lo + hi + 1) // 2
            if s.evict(b, P, m, scorer)['total'] <= R: lo = m
            else: hi = m - 1
        return lo

    def pk(s, T, bits, F, P):
        """PK peak over L in [P, P + CAP]: max of KV(stage widths, L) (+ staging at a crossing step)."""
        W = [16] + list(bits[:-1]) + [None]                              # [16, 8, 4, F_j]
        def kvL(L):
            tot = 0
            for j in range(NL):
                st = sum(1 for t in T[j] if t < L); b = [16, bits[0], bits[1], F[j]][st]
                tot += (32768 * L if b == 16 else s.RING + s.PT[b] * up(L)) / NL
            return tot
        best = (0, None, None)
        cross = sorted(set(t + 1 for j in range(NL) for t in T[j]))
        for L in list(range(P, P + CAP + 1, 128)) + [P + CAP] + [c for c in cross if P <= c <= P + CAP]:
            v = kvL(L) + (STAGE if L in cross else 0)
            if v > best[0]: best = (v, L, L in cross)
        return dict(peak=best[0] + s.fixed, L=best[1], at_crossing=best[2], kv=best[0])


if __name__ == '__main__':
    res, mem, resmodel, pmin, pmax, out = sys.argv[1:7]; pmin, pmax = int(pmin), int(pmax)
    RP = json.load(open(res))['math']; R = RP['R']
    M = json.load(open(mem)); fixed113 = M['fp32_state']['bytes'] + M['conv_state_bf16']
    L = Ledger(json.load(open(resmodel))['model'])
    assert L.fixed == fixed113
    pk = RP['arms']['PK']; T = [pk['T'][str(j)] for j in range(NL)]; F = pk['F']
    arms = [('PK', None, None)] + [(f'snap_b{b}', b, 'snap') for b in (2, 3, 4, 8, 16)] + [('rkv_b3', 3, 'rkv')]
    J = dict(R=R, P_range=[pmin, pmax], conventions=__doc__.split('usage:')[0], arms={})
    for name, b, sc in arms:
        rows = []
        for P in range(pmin, pmax + 1):
            if b is None:
                q = L.pk(T, pk['bits'], F, P)
                rows.append(dict(P=P, peak=q['peak'], over=q['peak'] - R, L_at_peak=q['L'], at_crossing=q['at_crossing']))
                continue
            Bb_run = solve(b, P, sc, R, fixed113)                         # what run113 --Bb audit uses
            e = L.evict(b, P, Bb_run, sc); Bb_fix = L.solve(b, P, sc, R)
            Bb_pkreal = L.solve(b, P, sc, L.pk(T, pk['bits'], F, P)['peak'])
            rows.append(dict(P=P, B_b_run=Bb_run, peak=e['total'], over=e['total'] - R, over_pct=100 * (e['total'] - R) / R, B_b_fix=Bb_fix,
                             B_b_match_pk_realized=Bb_pkreal, sim_extra=e['sim_extra'], peak_with_sim=e['total'] + e['sim_extra'],
                             comp=e['comp']))
        worst = max(rows, key=lambda r: r['over'])
        summ = dict(worst_P=worst['P'], worst_over=worst['over'], n_over=sum(r['over'] > 0 for r in rows), max_over_pct=100 * worst['over'] / R)
        if b is not None:
            summ.update(B_b_run_range=[min(r['B_b_run'] for r in rows), max(r['B_b_run'] for r in rows)],
                        fix_delta_tokens=[min(r['B_b_run'] - r['B_b_fix'] for r in rows), max(r['B_b_run'] - r['B_b_fix'] for r in rows)],
                        worst_comp=worst['comp'], worst_B_b_run=worst['B_b_run'], worst_B_b_fix=worst['B_b_fix'],
                        sim_extra_max=max(r['sim_extra'] for r in rows), peak_with_sim_max=max(r['peak_with_sim'] for r in rows),
                        pk_realized_gap_tokens=[min(r['B_b_fix'] - r['B_b_match_pk_realized'] for r in rows), max(r['B_b_fix'] - r['B_b_match_pk_realized'] for r in rows)])
        J['arms'][name] = dict(summary=summ, rows=rows)
        print(name, json.dumps(summ if b is None else {k: v for k, v in summ.items() if k != 'worst_comp'}))
    json.dump(J, open(out, 'w'))
