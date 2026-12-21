"""E-0187 step 1 (CPU): reachable packed layouts of the deferred-commit pending buffer, exact bytes, and the funded width allocation.
Ledger = lib157 (E-0172; the ledger that gives HX1017 = 6,997,856 B): sum_h hb(b_h) + FIX, FIX = QPH * 768 + 96, QPH = 8 * (128 + 128 + 8) (PW-S8 queue).
GDN geometry (Qwen3.5-4B): 24 layers x 32 value heads (K = V = 128) x 16 key heads (one k per 2 value heads); per write the kernel reads
k (bf16, per key head), v (bf16), g (fp32 log-decay, a = exp g) and beta (bf16) per value head.
Layouts (per value head and pending write; arrays per (row, layer), each padded to 4 B):
 naive  : k, v bf16 per value head + a, b bf16                                   516 B (consultation number)
 D      : PW queue KEPT; pending = (k shared per key head bf16, g fp32, beta bf16) for the matrix transition A_i + the queue entry that rolled
          into the matrix at that write (fp8 key factor + fp32 scale, fp8 value + fp32 scale = 264 B, the deployed queue-slot format) ->
          exact replay of the deployed recurrence minus the intermediate matrix quantisations.
 Q      : PW queue RE-PURPOSED (ideas i1 outside): no propagated branches; slot = (k shared bf16 128, v fp8 128 + fp16 scale 2, g fp32 4,
          beta bf16 2) = 264 B = one PW slot; 8 slots -> up to 8 pending writes (commit period 9) at zero added bytes.
Metadata: the pending count is derivable from the sequence position (KV length, already held) when commits are aligned to position mod p;
the quad phase of the checkpoint = the frozen per-row encode count TT (already held, 4 B/row in d170 bookkeeping). Counted 0 B; a 4 B
explicit counter per row is reported as the alternative.
usage: python3 bytes187.py OUT.json"""
import sys, json, numpy as np
D = 128; n = 768; NL = 24; HV = 32; HK = 16; MENU = [2, 3, 4, 6, 8]
def hb(b): return b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
QPH = 8 * (D + D + 8); FIX = QPH * n + 96; BUDGET = 6997856
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
pad4 = lambda x: (x + 3) // 4 * 4
HX = np.load('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/results/p73/bits_HX1017.npy').astype(int)
assert by(HX) == BUDGET, by(HX)

def layer_bytes(kind, slots):
    """bytes per (row, layer) for `slots` pending writes, arrays padded to 4 B"""
    if slots == 0: return 0
    arr = []
    if kind == 'naive': arr = [slots * HV * 2 * D, slots * HV * 2 * D, slots * HV * 2, slots * HV * 2]
    elif kind == 'D':  arr = [slots * HK * 2 * D, slots * HV * 4, slots * HV * 2, slots * HV * D, slots * HV * 4, slots * HV * D, slots * HV * 4]
    elif kind == 'Q':  arr = [slots * HK * 2 * D, slots * HV * D, slots * HV * 2, slots * HV * 4, slots * HV * 2]
    return sum(pad4(a) for a in arr)

res = dict(ledger=dict(FIX=FIX, QPH=QPH, queue_bytes=QPH * n, HX1017=by(HX), hist_HX={w: int((HX == w).sum()) for w in MENU}), layouts={})
for kind in ('naive', 'D', 'Q'):
    for p in (2, 4, 8, 9):
        s = p - 1; lb = layer_bytes(kind, s) * NL
        res['layouts'][f'{kind}_p{p}'] = dict(pending_slots=s, bytes_per_row=lb, per_value_head_per_write=lb / (n * s), counter_alt_bytes=4,
                                              total_unfunded=by(HX) + lb if kind != 'Q' else by(HX) + lb - (QPH * n if s <= 8 else 0))
# Q replaces the queue: Q with 8 slots = exactly the queue bytes
assert layer_bytes('Q', 8) * NL == QPH * n, (layer_bytes('Q', 8) * NL, QPH * n)
res['Q8_equal_bytes'] = dict(total=by(HX) - QPH * n + layer_bytes('Q', 8) * NL)

# funded allocation: HX1017's own allocator (E-0128 p73 mkp73hyb: greedy on the clipped isotonic p69 head costs; downgrade by min cost increase per
# byte saved, then upgrade while it fits by max cost decrease per byte) with ALL 768 heads free (no layer list), budget = BUDGET - buffer bytes.
Z = np.load('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/results/p69/costs69.npz'); c = np.maximum(Z['mean'], 0)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
def greedy(b0, ref):
    b = b0.copy(); cur = by(b)
    while cur > ref:
        best = None
        for h in range(n):
            i = MENU.index(int(b[h]))
            if i == 0: continue
            r = (c[h, i - 1] - c[h, i]) / (hb(MENU[i]) - hb(MENU[i - 1]))
            if best is None or r < best[0]: best = (r, h, i - 1)
        if best is None: raise RuntimeError('infeasible')
        cur -= hb(MENU[best[2] + 1]) - hb(MENU[best[2]]); b[best[1]] = MENU[best[2]]
    while True:
        best = None
        for h in range(n):
            i = MENU.index(int(b[h]))
            if i == 4: continue
            s = hb(MENU[i + 1]) - hb(MENU[i])
            if cur + s > ref: continue
            r = (c[h, i] - c[h, i + 1]) / s
            if best is None or r > best[0]: best = (r, h, i + 1)
        if best is None or best[0] <= 0: break
        cur += hb(MENU[best[2]]) - hb(MENU[best[2] - 1]); b[best[1]] = MENU[best[2]]
    assert cur == by(b)
    return b
tot = lambda b: float(sum(c[h, MENU.index(int(b[h]))] for h in range(n)))
plans = {}
WB = greedy(HX, BUDGET); plans['WB'] = WB
res['WB'] = dict(bytes=by(WB), equals_HX=bool((WB == HX).all()), heads_changed=int((WB != HX).sum()))
for kind, p in (('D', 4), ('D', 2)):
    buf = layer_bytes(kind, p - 1) * NL
    b = greedy(HX, BUDGET - buf); plans[f'{kind}{p}F'] = b
    ch = np.nonzero(b != HX)[0]
    res[f'{kind}{p}F'] = dict(buffer=buf, width_bytes=by(b), total=by(b) + buf, slack=BUDGET - by(b) - buf, heads_changed=int(ch.size),
                             hist={w: int((b == w).sum()) for w in MENU}, layers_changed=sorted({int(h) // 32 for h in ch}),
                             per_layer_mean_bits=[round(float(b[j * 32:(j + 1) * 32].mean()), 3) for j in range(NL)],
                             p69_cost_e6=tot(b) * 1e6, p69_cost_HX_e6=tot(HX) * 1e6, moves={f'{a}->{z}': int(((HX == a) & (b == z)).sum()) for a in MENU for z in MENU if a != z and ((HX == a) & (b == z)).any()})
np.savez(sys.argv[1].replace('.json', '_bits.npz'), HX=HX, **plans)
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
