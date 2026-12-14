"""E-0111 exec_2: PM-KVQ (2505.18610) block allocation + calibration for arms 3 (PK) and 5 (LSP), on exec_1's measured byte model.
  python pm111.py results/mem111.json code/reservation.json <E-0098 sens.json> results/reservation_pm.json
Components (paper section -> here; repo github.com/thu-nics/PM-KVQ was read for E-0098 exec_2, the port is E-0098 rows98 / sens98):
  calibration (§4.3): first-order Taylor sensitivity per attention block and width, mean |(Q_w(x) - x) * dL/dx| over K and V, on calibration windows
      with positional interpolation (PI 4: 2,048 tokens carry positions to 8,192). REUSED, not re-measured: E-0098 results/sens/sens.json (sens98.py,
      46 windows of the E-0097 calib48 fp traces, Qwen3.5-4B W4 awqclipstd, the 8 attention layers 3, 7, ..., 31 = vllm111 layers 0..7).
      Deviation: that pass used E-0098's codec (Hadamard + KIVI groups of 32); the runner here codes groups of 128 (vllm111 KVG).
  block allocation (§4.2, Eq 6-8; repo allocation.py, cvxpy IP): one final width F_j in {2, 4} per attention block (K and V share it), minimising the
      summed sensitivity s.t. the blocks' arenas fit the KV budget; arena_j(F) = the block's F-bit bytes for T_res tokens. Solved EXACTLY (enumeration of
      all 2^8 assignments; ties -> more bytes, then lexicographic); checked against an independent multiple-choice knapsack in test_pm111.py.
  progressive storage (§4.1): each block stores at the highest width in 16 -> 8 -> 4 -> F_j whose bytes for the current length fit its arena, and
      shrinks (re-quantize the stored values; the paper's Equivalent Right Shift is integer-exact, here dequantize-then-requantize as exec_1) when full.
Budgets (exec_1's accounting, res111.py; per block = 1 / 8 of the 8-layer measured slice, ring split evenly):
  PK : fp32 state all the time -> KV budget B3 = R - fp32 - conv.
  LSP: before the switch the state is fp32 (budget B3, and at the switch fp32 + codes + workspace must fit); after it B5 = R - codes - scratch - conv.
       PM-KVQ's arenas are sized for the post-switch budget B5 (the allocation the switch buys); before the switch every block runs the stage schedule
       of the B3 budget (16 -> 8 -> 4, uniform, as exec_1, since only the all-F=2 arenas fit B3) and the switch happens at the largest L at which the
       pre-switch KV + fp32 + codes + ws + conv fits R; after it block j holds 4 b while its 4-bit bytes fit arena_j(F_j), then F_j.
  Every arm's peak over L = 1 .. T_res is recomputed from the per-block schedule and asserted <= R."""
import itertools, json, sys
M = json.load(open(sys.argv[1])); RES = json.load(open(sys.argv[2])); SENS = json.load(open(sys.argv[3])); OUT = sys.argv[4]
NL = 8; INF = 10 ** 9
mdl = RES['model']; PT = {int(b): v for b, v in mdl['per_tok'].items()}; RING = mdl['ring']
FP32, COD, SCR, WS, CONV = mdl['fp32_state'], mdl['codes'], mdl['dec_scratch'], mdl['conv_ws'], mdl['conv_state']
up = lambda x, g=128: (x + g - 1) // g * g
def kvl(b, L):                      # one block's bytes (K + V) holding L tokens at width b (exec_1 KV(b, L) / 8)
    return PT[16] * L / NL if b == 16 else RING / NL + PT[b] / NL * up(L)
def sens_of(j, w):
    t = SENS['taylor'][str(j)][str(w)]; return t['K'] + t['V']
def ip(budget, T, widths=(2, 4)):
    """exact PM-KVQ block allocation: argmin sum_j sens(j, F_j) s.t. sum_j arena_j(F_j) <= budget; arena_j(F) = kvl(F, T)."""
    best = None
    for F in itertools.product(widths, repeat=NL):
        by = sum(kvl(f, T) for f in F)
        if by > budget: continue
        c = sum(sens_of(j, f) for j, f in enumerate(F)); key = (round(c, 18), -by, F)
        if best is None or key < best[0]: best = (key, F, c, by)
    if best is None: return None
    return dict(F=list(best[1]), cost=best[2], arena_bytes=best[3])
def last_fit(f, lo, hi):
    best = None
    for L in range(up(lo), hi + 1, 128):
        if f(L): best = L
        else: break
    return best
def width_at(Tj, L):                # vllm111 stage rule: stage = #{T_k < L}, bits [16, 8, 4, 2 or F]
    st = sum(1 for t in Tj if t < L); return st
def kv_total(T, F, L):
    tot = 0
    for j in range(NL):
        st = width_at(T[j], L); b = [16, 8, 4, F[j]][st]; tot += kvl(b, L)
    return tot
def contest(c):
    r = RES[c]; R, Tres = r['R'], r['T_res']; B3 = R - FP32 - CONV; B5 = R - COD - SCR - CONV
    out = dict(T_res=Tres, R=R, budgets=dict(B3=B3, B5=B5))
    # ---- arm 3 PK: arenas under B3
    a3 = ip(B3, Tres); F3 = a3['F']
    T3 = {}
    for j in range(NL):
        arena = kvl(F3[j], Tres); th = []
        for b in (16, 8, 4):
            if b <= F3[j]: th.append(INF); continue
            L = last_fit(lambda L: kvl(b, L) <= arena, 128, Tres); th.append(L if L is not None else 0)
        T3[j] = th
    pk_peak = max(kv_total(T3, F3, L) for L in range(1, Tres + 1)) + FP32 + CONV
    # ---- arm 5 LSP: pre-switch uniform B3 stages (16 -> 8 -> 4), switch, post-switch arenas under B5
    a5 = ip(B5, Tres); F5 = a5['F']
    t16 = last_fit(lambda L: kvl(16, L) * NL <= B3, 128, Tres); t8 = last_fit(lambda L: kvl(8, L) * NL <= B3, 128, Tres)
    sw = last_fit(lambda L: kvl(4, L) * NL + FP32 + COD + WS + CONV <= R, 128, Tres)
    T5 = {}
    for j in range(NL):
        arena = kvl(F5[j], Tres)
        if F5[j] == 4: t4 = INF
        else:
            t4 = last_fit(lambda L: kvl(4, L) <= arena, 128, Tres); t4 = max(t4 or 0, sw)
        T5[j] = [t16, t8, t4]
    def lsp_bytes(L):
        kvb = kv_total(T5, F5, L)
        if L <= sw: return kvb + FP32 + CONV + (COD + WS if L == sw else 0)
        return kvb + COD + SCR + CONV
    lsp_peak = max(lsp_bytes(L) for L in range(1, Tres + 1))
    uni = RES[c]['arms']
    out['arms'] = dict(
        PK=dict(arm=3, bits=[8, 4, 2], F=F3, alloc=a3, T={str(j): T3[j] for j in range(NL)}, peak=pk_peak, slack=R - pk_peak,
                equals_uniform_exec1=all(T3[j] == uni['PK']['thresholds'] for j in range(NL))),
        LSP=dict(arm=5, bits=[8, 4, 2], F=F5, alloc=a5, lstar=sw, T={str(j): T5[j] for j in range(NL)}, peak=lsp_peak, slack=R - lsp_peak,
                 exec1_uniform=dict(thresholds=uni['LSP']['thresholds'], lstar=uni['LSP']['lstar'])))
    assert pk_peak <= R and lsp_peak <= R, (c, pk_peak, lsp_peak, R)
    return out
res = dict(source='pm111.py: exec_1 byte model (reservation.json) + E-0098 sens.json (PM-KVQ Taylor, PI 4)', sens=dict(n_samples=SENS['n_samples'], win=SENS['win'], pi=SENS['pi'],
           att=SENS['att'], per_block={str(j): {str(w): sens_of(j, w) for w in (2, 3, 4)} for j in range(NL)}), math=contest('math'))
json.dump(res, open(OUT, 'w'), indent=1)
for a, d in res['math']['arms'].items(): print(a, 'F', d['F'], 'lstar', d.get('lstar'), 'T', d['T'], 'peak', d['peak'], 'slack', d['slack'])
