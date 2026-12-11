"""E-0098 exec_2: byte model and allocation rules of the published rows (CPU only, no model needed).
Byte model = E-0097 picks97.py (checked to 0 bytes against mem97.json). Tc constants from E-0097 results/tiers.json.
Rows: A2 KVTuner (2502.04420), A3 PM-KVQ (2505.18610), A5 MultiAlloc (2610.18642), S4 HybridQuant (2611.38968); A6 SealKV is a codec (score98.py).
Each allocator takes the measured profile as an input dict (written by sens98.py on a GPU) and returns a pick; none reads a verdict item."""
import json, itertools, math
X = '/SSD/actquant_rloop/work/rloop/experiments/E-0097/results'; GiB = 2 ** 30
B, TCAP, NKV, D, G, W, NL = 16, 34816, 4, 256, 32, 64, 8
mem = json.load(open(f'{X}/mem/mem97.json')); tiers = json.load(open(f'{X}/tiers.json'))
def kvpart(b): return B * NKV * (D * TCAP * b // 8 + D * (TCAP // G) * 4)          # one of K, V, one layer
RING = B * NKV * 2 * W * D * 2
def kvbytes(K, V): return sum(kvpart(k) + kvpart(v) + RING for k, v in zip(K, V))
_rows = {r['cfg']: r for r in mem['rows']}
for c, b in (('kv2', 2), ('kv3', 3), ('kv4', 4)): assert kvbytes([b] * NL, [b] * NL) == _rows[c]['kv_alloc_gib'] * GiB, c
CONST = _rows['kv2']['model_peak_gib'] * GiB - _rows['kv2']['kv_alloc_gib'] * GiB
CAP, KVCAP, TC = tiers['cap_bytes_incl_1pct'], tiers['kv_budget_bytes'], tiers['Tc_bytes']
assert abs(CONST + KVCAP - CAP) < 1
def peak(kv, extra=0): return CONST + kv + extra
# ---- state bytes (E-0067 report: bits per value of the codecs; fp32 state = 24 GDN layers x 32 heads x 128 x 128 values per sequence, mem97 state_alloc 0.7734 GiB incl. conv)
NSTATE_VALS = 24 * 32 * 128 * 128
STATE_FP32 = B * NSTATE_VALS * 4
STATE_BITS = {'fp32': 32.0, 'S1_PACE48': 6.4375, 'S2_GGA_PW': 5.778, 'S3_GGA44': 4.747}   # E-0067 report (bytes_formula; PACE48 formula incl. int8 k/v buffer)
def state_bytes(name): return B * NSTATE_VALS * STATE_BITS[name] / 8
def kv_budget_with_state(name): return KVCAP + (STATE_FP32 - state_bytes(name))        # formula-charged (the engine stores fake-quant state in fp32: not measured)

# ---- exact multiple-choice knapsack (unit 1 MiB, every part cost is a multiple); ties -> more bytes
def mckp(options, budget, U=2 ** 20, fixed=0):
    """options[j] = list of (label, cost, bytes); one per j; min sum cost s.t. fixed + sum bytes <= budget."""
    cap = int((budget - fixed) // U); best = {0: (0.0, ())}
    for opts in options:
        new = {}
        for u, (v, ch) in best.items():
            for lab, c, by in opts:
                assert by % U == 0; u2 = u + by // U
                if u2 > cap: continue
                cand = (v + c, ch + (lab,)); old = new.get(u2)
                if old is None or cand[0] < old[0] - 1e-15: new[u2] = cand
        best = new
    u = min(best, key=lambda k: (round(best[k][0], 12), -k)); return list(best[u][1]), best[u][0], u * U + fixed

# ---- A3 PM-KVQ: block-wise allocation (Eq 6-8; repo allocation.py): one final width F_j per attention block (K and V share it), min sum of Taylor sensitivities (K + V) s.t. memory budget.
def pm_kvq_alloc(sens, widths=(2, 4), budget=None):
    """sens[j][w] = K sens + V sens (mean |(Q_w(x) - x) * dL/dx| over calibration samples, PM-KVQ sensitivity.py). Budget = KV budget of Tc."""
    opts = [[(w, sens[j][w], 2 * kvpart(w) + RING) for w in widths] for j in range(NL)]
    F, v, by = mckp(opts, KVCAP if budget is None else budget); return F, v, by
def bytes_per_token(w, part_bits_scale=True):   # per layer, per K or V, per token position (B 16): payload + 2 x bf16 scale / 32 values (16-bit: no scales)
    return B * NKV * (D * 2 if w == 16 else D * w // 8 + D // G * 4)
def pm_schedule(F, stages=(16, 8, 4)):
    """PM-KVQ progressive rule (3.1): layer memory M = bytes of F-bit storage of Tcap tokens; store at the highest stage width that fits, shrink (16 -> 8 -> 4 -> F) when full.
    Returns [(width, last sequence length held at it)]; the F stage runs to Tcap."""
    M = bytes_per_token(F) * TCAP; out = []
    for w in [s for s in stages if s > F]:
        out.append((w, min(TCAP, M // bytes_per_token(w))))
    out.append((F, TCAP)); return out
def pm_packed_cost(F, s_gen_by_layer, T4s):
    """packed-engine (engine97pg, buffers NOT aliased) bytes of a PM-KVQ pick: F=4 layers static KV4 (T4 = Tcap); F=2 layers hold a 4-bit set of capacity T4 and a 2-bit set of Tcap."""
    tot = 0
    for j, f in enumerate(F):
        if f == 4: tot += 2 * kvpart(4) + RING
        else: tot += 2 * B * NKV * (D * T4s[j] * 4 // 8 + D * (T4s[j] // G) * 4) + 2 * kvpart(2) + RING
    return tot

def pm_packed_alloc(sens, MAXP=1414, EXTRA=105 * 2 ** 20):
    """PM-KVQ allocation re-run on the PACKED byte model (non-aliased buffers, engine97pg): a layer with final width 2 also holds a 4-bit set of capacity T4(s); a layer with final width 4 holds only its 4-bit set (no switch).
    Largest switch point s (generated tokens at 4 bit, step 128, as picks97) for which the knapsack has a feasible solution; returns (F, s, T4, bytes) or None."""
    for s in range(32640, 0, -128):
        T4 = ((MAXP + s + 128 + 1023) // 1024) * 1024
        if T4 >= TCAP: continue
        k4set = 2 * B * NKV * (D * T4 * 4 // 8 + D * (T4 // G) * 4)
        opts = [[(2, sens[j][2], 2 * kvpart(2) + k4set + RING), (4, sens[j][4], 2 * kvpart(4) + RING)] for j in range(NL)]
        try: F, v, by = mckp(opts, KVCAP - EXTRA)
        except (ValueError, KeyError): continue
        if F: return F, s, T4, by + EXTRA, v
    return None

# ---- A2 KVTuner: Pareto pruning of (K, V) pairs per layer, clustering of layers, search over cluster pairs (exhaustive; the paper runs NSGA-II over the same space).
PAIRS = [(k, v) for k in (2, 3, 4) for v in (2, 3, 4)]
def kvtuner_prune(err):
    """err[j][(k,v)] = relative attention-output error of layer j at the pair. Keep the pairs not dominated in (mean bits, error); ties keep both."""
    out = []
    for j in range(NL):
        keep = []
        for p in PAIRS:
            dom = any((q[0] + q[1]) <= (p[0] + p[1]) and err[j][q] <= err[j][p] and ((q[0] + q[1]) < (p[0] + p[1]) or err[j][q] < err[j][p]) for q in PAIRS if q != p)
            if not dom: keep.append(p)
        out.append(tuple(keep))
    return out
def kvtuner_cluster(err, pruned, n_clusters):
    """layers with the same pruned set are candidates for one group (paper); inside a set, 1-D split of the layer sensitivity (error at the lowest pair) into contiguous groups, total <= n_clusters groups."""
    sens = [err[j][(2, 2)] for j in range(NL)]; sets = {}
    for j in range(NL): sets.setdefault(pruned[j], []).append(j)
    groups = [sorted(v, key=lambda j: sens[j]) for v in sets.values()]
    while len(groups) < n_clusters:                 # split the group with the widest sensitivity range at its largest gap
        cand = [(max(sens[g[i + 1]] - sens[g[i]] for i in range(len(g) - 1)), gi) for gi, g in enumerate(groups) if len(g) > 1]
        if not cand: break
        gap, gi = max(cand); g = groups[gi]; i = max(range(len(g) - 1), key=lambda i: sens[g[i + 1]] - sens[g[i]]); groups[gi:gi + 1] = [g[:i + 1], g[i + 1:]]
    while len(groups) > n_clusters:                 # merge the two closest groups sharing a candidate set (intersection) - falls back to union
        pairs = [(abs(sum(sens[j] for j in a) / len(a) - sum(sens[j] for j in b) / len(b)), i, k) for i, a in enumerate(groups) for k, b in enumerate(groups) if i < k]
        _, i, k = min(pairs); groups[i] = groups[i] + groups[k]; del groups[k]
    return groups
def kvtuner_configs(groups, pruned, budget=None):
    """all per-cluster pair assignments that fit the KV budget -> list of (K, V, bytes)."""
    cands = [sorted(set.union(*(set(pruned[j]) for j in g))) for g in groups]; out = []
    for ch in itertools.product(*cands):
        K, V = [0] * NL, [0] * NL
        for g, p in zip(groups, ch):
            for j in g: K[j], V[j] = p
        kv = kvbytes(K, V)
        if kv <= (KVCAP if budget is None else budget): out.append((K, V, kv))
    return out

# ---- A5 MultiAlloc: layer-wise DP (same exact MCKP as PM-KVQ, K = V per layer) + top-k tokens per group of 128 kept in fp16 (+ 4 B index + 1 B meta each), split by the 'exchange' objective of joint.py.
MA_GROUP, MA_RES = 128, 128
def ma_token_bytes(k, nl=NL):
    """fp16 K+V of k tokens per 128-token group per layer, all kv heads, B 16 sequences; + 4 B index + 1 B metadata per kept token (estimate_outlier_memory_mb)."""
    ngroups = -(-TCAP // MA_GROUP); toks = ngroups * k * nl
    return int(toks * (NKV * D * 2 * 2) * B + toks * 5 * B)
def ma_exchange(cands, lw=2.5, ow=1.0, tie=0.03, margin=0.0):
    """cands = [dict(k=, layer_bits=, layer_loss=, outlier_loss=, outlier_mb=)]; port of dynamic_split_budget (split_objective='exchange'), selection loop included."""
    minb = min(min(c['layer_bits']) for c in cands)
    core = [c for c in cands if min(c['layer_bits']) > minb]; pool = core if len(core) >= 2 else cands
    lmin, lmax = min(c['layer_loss'] for c in pool), max(c['layer_loss'] for c in pool); omin, omax = min(c['outlier_loss'] for c in pool), max(c['outlier_loss'] for c in pool)
    nrm = lambda v, a, b: 0.0 if b <= a else min(max((v - a) / (b - a), 0.0), 1.0)
    zero = [c for c in cands if c['k'] == 0]; anchor = min(zero or cands, key=lambda c: (c['layer_loss'], c['outlier_loss']))
    aL, aO = nrm(anchor['layer_loss'], lmin, lmax), nrm(anchor['outlier_loss'], omin, omax); best = None
    for c in cands:
        ln, on = nrm(c['layer_loss'], lmin, lmax), nrm(c['outlier_loss'], omin, omax)
        dc, pg = max(ln - aL, 0.0), max(aO - on, 0.0); net = ow * pg - lw * dc; gpm = net / max(c['outlier_mb'] - anchor['outlier_mb'], 1e-9)
        c.update(layer_norm=ln, outlier_norm=on, net_gain=net, gain_per_mb=gpm, objective=-net)
        if best is None: best = c; continue
        m = max(tie, 0.0) * max(abs(best['objective']), 1e-12)
        if c['objective'] < best['objective'] - m: best = c
        elif abs(c['objective'] - best['objective']) <= m and (ln < best['layer_norm'] or (ln == best['layer_norm'] and gpm > best['gain_per_mb'])): best = c
    la = min(cands, key=lambda c: (c['layer_loss'], c['objective']))
    if la['k'] != best['k'] and margin > 0 and best['objective'] > la['objective'] * (1.0 - margin): best = la
    return best
def ma_alloc(demand, outlier_curve, ks=(0, 1, 2, 4, 8), widths=(2, 3, 4)):
    """demand[j][w] (layer Taylor demand, K + V), outlier_curve[k] (importance mass lost with k kept tokens per group, summed over layers). For each k that fits: DP of the layer bits on the remaining bytes."""
    cands = []
    for k in ks:
        tb = ma_token_bytes(k)
        if tb + NL * RING >= KVCAP: continue
        opts = [[(w, demand[j][w], 2 * kvpart(w)) for w in widths] for j in range(NL)]
        try: bits, v, by = mckp(opts, KVCAP - tb - NL * RING)
        except (ValueError, KeyError): continue
        cands.append(dict(k=k, layer_bits=bits, layer_loss=v, outlier_loss=outlier_curve[k], outlier_mb=tb / 2 ** 20, kv_bytes=by + NL * RING + tb))
    return ma_exchange(cands), cands

# ---- S4 HybridQuant: uniform (KV bits, state bits) grid, state RTN group 128 + error feedback (fp residual charged), picked by the lowest calibration dNLL among cells that fit Tc bytes.
HQ_GROUP = 128
def hq_state_bytes(sb, ef=True):
    """RTN state codes sb bits + bf16 scale/zero per 128 values; the EF residual is an fp copy of the state per ACTIVE request (HybridQuant 6.2: charged at runtime = fp32 here)."""
    q = B * NSTATE_VALS * (sb / 8 + 4 / HQ_GROUP)
    return q + (STATE_FP32 if ef and sb < 16 else 0)
def hq_cells():
    out = []
    for kb in (2, 3, 4):
        for sb in (16, 8, 6, 5, 4):
            for ef in ((False,) if sb == 16 else (False, True)):
                sbytes = STATE_FP32 if sb == 16 else hq_state_bytes(sb, ef); kv = kvbytes([kb] * NL, [kb] * NL)
                out.append(dict(kv_bits=kb, state_bits=sb, ef=ef, kv_bytes=kv, state_bytes=sbytes, peak_bytes=CONST - STATE_FP32 + sbytes + kv, fits=CONST - STATE_FP32 + sbytes + kv <= CAP))
    return out

# ---- A6 SealKV (2612.02036 App. H, head_dim 256 here): per token and kv head: payload bits b * D / 8 B + 2 bf16 residual scales (4 B) for each of K and V; per 16-token block and role: INT4 block mean D / 2 B + one bf16 scale (2 B), the K and V
# records of a block padded together to a multiple of 16 B (paper: 132 B -> 144 B at D = 128); sink 128 tokens and the last 256 (+ the open block, < 16) tokens stay bf16 (K and V).
SEAL_SINK, SEAL_WIN, SEAL_BLK = 128, 256, 16
def seal_bytes_layer(bk, bv):
    rec = 2 * (D // 2 + 2); rec = -(-rec // 16) * 16                                  # K + V mean records of one block, padded
    sealed = TCAP - SEAL_SINK - SEAL_WIN - (SEAL_BLK - 1)
    codes = sealed * (bk * D // 8 + bv * D // 8 + 4)                                  # payload + one bf16 residual scale per role (K, V) per token and head (paper App. H: "two BF16 residual scales")
    means = (sealed // SEAL_BLK) * rec
    fp = (SEAL_SINK + SEAL_WIN + SEAL_BLK - 1) * 2 * D * 2                           # bf16 K + V
    return B * NKV * (codes + means + fp)
def seal_bytes(K, V): return sum(seal_bytes_layer(k, v) for k, v in zip(K, V))
def seal_fit():
    out = []
    for bk in (2, 3, 4):
        for bv in (2, 3, 4):
            by = seal_bytes([bk] * NL, [bv] * NL); out.append(dict(K=bk, V=bv, kv_gib=by / GiB, fits=by <= KVCAP, slack_gib=(KVCAP - by) / GiB))
    return out

def table():
    """what each row costs and whether it fits Tc; written to results/rows/rows.json."""
    kv2, kv3, kv4 = (kvbytes([w] * NL, [w] * NL) for w in (2, 3, 4)); r = {}
    r['tc'] = dict(Tc_gib=TC / GiB, cap_gib=CAP / GiB, kv_budget_gib=KVCAP / GiB, const_gib=CONST / GiB, kv2_gib=kv2 / GiB, kv3_gib=kv3 / GiB, kv4_gib=kv4 / GiB, state_fp32_gib=STATE_FP32 / GiB)
    r['state'] = {k: dict(bits=STATE_BITS[k], bytes_gib=state_bytes(k) / GiB, freed_gib=(STATE_FP32 - state_bytes(k)) / GiB, kv_budget_gib=kv_budget_with_state(k) / GiB, uniform_kv3_fits=kvbytes([3] * NL, [3] * NL) <= kv_budget_with_state(k), uniform_kv4_fits=kv4 <= kv_budget_with_state(k)) for k in STATE_BITS if k != 'fp32'}
    r['pm_schedule'] = {f: pm_schedule(f) for f in (2, 4)}
    r['ma_token_bytes_gib'] = {k: ma_token_bytes(k) / GiB for k in (1, 2, 4, 8)}
    r['hq_cells'] = hq_cells(); r['seal'] = seal_fit()
    return r
if __name__ == '__main__':
    import os; os.makedirs('experiments/E-0098/results/rows', exist_ok=True); t = table(); json.dump(t, open('experiments/E-0098/results/rows/rows.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in t.items() if k != 'hq_cells'}, indent=1)); print('seal uniform (K,V) fitting:', [(c['K'], c['V'], round(c['kv_gib'], 3)) for c in t['seal'] if c['fits']]); print('hq cells fitting Tc:', [(c['kv_bits'], c['state_bits'], c['ef']) for c in t['hq_cells'] if c['fits']])
