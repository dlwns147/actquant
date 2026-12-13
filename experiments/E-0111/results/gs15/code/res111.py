"""E-0111 exec_1: reservation + schedules from the PACKED measurements (results/mem111.json, engine98x allocator deltas).
usage: python res111.py results/mem111.json results/reservation.json
Byte model (all terms measured on engine98x, nothing from the prereg's estimates):
  KV_b(L) = ring + per_tok_b * up(L, 128)     b = 2 / 3 / 4: per_tok and ring = slope / intercept of the measured U2 / U3 / U4 slices (exact
            linear fit, residual reported); b = 8: the same packed layout (codes b / 8 bytes + the 8 B of fp16 scale / min per 128-token group
            row, i.e. per_tok = 64 (32 b + 8) = 16,896 at 8 b), checked against the 2 / 3 / 4-bit fit; b = 16: bf16, 64 x 512 B per token, no ring.
  fp32 state 50,331,648 B (24 GDN layers x 32 x 128 x 128 x 4); GGA+PW store 9,088,000 B (codes + aux + PW queue, measured slice);
  per-row decode scratch 2,162,688 B (pre-encode block SS + ps of the class kernel); conversion workspace 12,089,344 B (peak extra allocation
  of ONE row's fp32 -> codes encode, the largest GDN layer; layers are encoded one at a time); conv state 1,179,648 B (all arms).
Per-arm peak over the sequence's life (prompt KV included: L counts prompt + generated tokens):
  codec-state arms hold the fp32 state until their conversion (prompt end for K3S5; L* for the switch arms), plus codes + workspace AT the
  conversion; after it codes + decode scratch.
Reservation: one per contest = max over the two STATIC arms (K3S5, KV2 + fp32) of their peak at T_res (MATH: prompt < 2,048 + cap 16,384 =
  18,432, the runner's max_model_len; RULER: max(n_in + cap) of that length's items). The schedules (arms 3-5) are derived to fill it:
  arm 4 LS:  KV3 throughout; L* = largest L (128-granular) with KV3(L) + fp32 + codes + ws + conv <= R.
  arm 3 PK:  fp32 state; KV budget R - fp32 - conv; PM-KVQ halving 16 -> 8 -> 4 -> 2: stage k holds while KV_bk(L) <= budget.
  arm 5 LSP: 16 -> 8 -> 4 under R - fp32 - conv; the state switch when KV4 no longer fits under R - fp32 - codes - ws - conv (switch charge);
             then KV4 under R - codes - scratch - conv; then 2-bit.
  Block allocation (PM-KVQ): per-layer budgets; here UNIFORM across the 8 attention layers (same thresholds) until the calibration is run."""
import json, sys
M = json.load(open(sys.argv[1])); OUT = sys.argv[2]
up = lambda x, g: (x + g - 1) // g * g
kv = M['kv']; fit = {}
for c, b in (('U2', 2), ('U3', 3), ('U4', 4)):
    T = sorted(int(t) for t in kv[c]); y = {t: kv[c][str(t)]['slice_per_row'] for t in T}
    s = (y[T[-1]] - y[T[0]]) / (T[-1] - T[0]); i = y[T[0]] - s * T[0]
    fit[b] = dict(per_tok=s, ring=i, max_resid=max(abs(y[t] - (i + s * t)) for t in T))
RING = round(fit[2]['ring'])
PT = {b: round(fit[b]['per_tok']) for b in (2, 3, 4)}
PT[8] = 64 * (32 * 8 + 8); PT[16] = 64 * 512
chk = {b: 64 * (32 * b + 8) for b in (2, 3, 4)}
assert all(chk[b] == PT[b] for b in (2, 3, 4)), (chk, PT)
def KV(b, L):
    return PT[16] * L if b == 16 else RING + PT[b] * up(L, 128)
FP32 = M['fp32_state']['bytes']; COD = M['state_codes']['bytes_per_seq']; SCR = int(M['dec_scratch']['per_row']); WS = M['conv_ws']['peak_one_layer']; CONV = M['conv_state_bf16']
def peak_static(b, state, T, Lp):
    if state == 'fp32': return KV(b, T) + FP32 + CONV
    return max(KV(b, Lp) + FP32 + COD + WS + CONV, KV(b, T) + COD + SCR + CONV)
def last_fit(f, lo, hi):           # largest 128-granular L in [lo, hi] with f(L) True (monotone), else None
    best = None
    for L in range(up(lo, 128), hi + 1, 128):
        if f(L): best = L
        else: break
    return best
def stage_T(budget, bits, T):       # PM-KVQ halving: thresholds (total length) at which stage k stops fitting
    out = []
    for b in bits:
        L = last_fit(lambda L: KV(b, L) <= budget, 128, T)
        out.append(L if L is not None else 0)
    return out
def contest(T, Lp_max, name):
    p1 = peak_static(3, 'codec', T, Lp_max); p2 = peak_static(2, 'fp32', T, Lp_max)
    R = max(p1, p2)
    Ls = last_fit(lambda L: KV(3, L) + FP32 + COD + WS + CONV <= R, 128, T)
    ls_peak = max(KV(3, Ls) + FP32 + COD + WS + CONV, KV(3, T) + COD + SCR + CONV) if Ls else None
    bud3 = R - FP32 - CONV
    t3 = stage_T(bud3, (16, 8, 4), T)                    # T1: last L at bf16, T2: last at 8 b, T3: last at 4 b; then 2 b
    pk_peak = max(KV(16, t3[0]), KV(8, t3[1]), KV(4, t3[2]), KV(2, T)) + FP32 + CONV
    # arm 5
    t5a = stage_T(bud3, (16, 8), T)
    sw = last_fit(lambda L: KV(4, L) + FP32 + COD + WS + CONV <= R, 128, T)
    bud5 = R - COD - SCR - CONV
    t5c = last_fit(lambda L: KV(4, L) <= bud5, 128, T)
    lsp_peak = max(KV(16, t5a[0]) + FP32 + CONV, KV(8, t5a[1]) + FP32 + CONV, KV(4, sw) + FP32 + COD + WS + CONV, KV(4, t5c) + COD + SCR + CONV, KV(2, T) + COD + SCR + CONV)
    rec = dict(T_res=T, prompt_max=Lp_max, R=R, R_MB=R / 1e6, binding='K3S5' if p1 >= p2 else 'KV2+fp32',
               arms={'K3S5': dict(arm=1, peak=p1, slack=R - p1), 'K2': dict(arm=2, peak=p2, slack=R - p2),
                     'PK': dict(arm=3, thresholds=t3, bits=[8, 4, 2], kv_budget=bud3, peak=pk_peak, slack=R - pk_peak),
                     'LS': dict(arm=4, lstar=Ls, peak=ls_peak, slack=R - ls_peak if ls_peak else None),
                     'LSP': dict(arm=5, thresholds=[t5a[0], t5a[1], t5c], bits=[8, 4, 2], lstar=sw, peak=lsp_peak, slack=R - lsp_peak)})
    # a switch that falls inside the prompt happens at the prompt end (= K3S5 for LS); flagged
    rec['note'] = 'LS L* <= prompt length -> the switch happens at the prompt end (LS = K3S5 for those items)' if Ls is not None and Ls < Lp_max else ''
    print(name, json.dumps({k: (v if k != 'arms' else {a: {kk: vv for kk, vv in d.items()} for a, d in v.items()}) for k, v in rec.items()}))
    return rec
res = dict(source='results/mem111.json (engine98x, E-0111-mem-1, gs15 GPU 5)', model=dict(ring=RING, per_tok=PT, fit=fit, fp32_state=FP32, codes=COD, dec_scratch=SCR,
           conv_ws=WS, conv_state=CONV, kv_granule=128), block_allocation='uniform (same thresholds for all 8 attention layers)')
res['math'] = contest(18432, 2048, 'math')
RU = {'8k': (8240, 8240 - 0), '16k': (16437, 16437), '32k': (32893, 32893)}
for k, (T, Lp) in RU.items(): res['ruler_' + k] = contest(T, Lp, 'ruler_' + k)
json.dump(res, open(OUT, 'w'), indent=1)
