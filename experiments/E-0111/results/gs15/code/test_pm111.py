"""E-0111 exec_2 CPU unit test of pm111 (PM-KVQ block allocation + progressive schedule).  python test_pm111.py results/reservation_pm.json code/reservation.json
1. the IP (pm111.ip, enumeration) = an independent multiple-choice knapsack DP (E-0098 rows98.mckp form, exact on integer byte units) on 200 random
   sensitivity tables x budgets (objective equal to 1e-15 relative; the DP's pick also feasible).
2. a sensitivity table with known answer: block j's 2->4 gain = j -> with room for m F=4 blocks the IP picks the m largest j.
3. arm 3 schedule = exec_1's uniform PK thresholds (the IP gives all F = 2 at B3, so PM-KVQ = exec_1 PK on this reservation).
4. the per-block schedule's byte trace (vllm111 stage rule: stage = #{T_k < L}) never exceeds R for L = 1..T_res, and is within 1 % of R at its peak;
   the LSP stage widths at L: <= 2,816 bf16, <= 4,992 8 b, then 4 b; after 9,728 the F = 2 blocks hold 2 b and the F = 4 blocks 4 b.
5. vllm111.kv_fq reads T per attention layer (source check: PK['T'][str(l)] with l = the layer's own index)."""
import importlib.util, itertools, json, random, sys, os
P = json.load(open(sys.argv[1])); RES = json.load(open(sys.argv[2])); HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['pm111', os.path.join(HERE, '../results/mem111.json'), sys.argv[2], os.path.join(HERE, '../../E-0098/results/sens/sens.json'), '/dev/null']
spec = importlib.util.spec_from_file_location('pm111', os.path.join(HERE, 'pm111.py')); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
ok = {}
def dp(sens, budget, T, widths=(2, 4)):
    U = 1                                                      # unit = 1/8 B: 8 x arena is an exact integer (ring / 8 is not)
    base = [{w: 8 * pm.kvl(w, T) for w in widths} for _ in range(8)]
    assert all(float(v).is_integer() for b in base for v in b.values())
    best = {0: (0.0, ())}; cap = int(8 * budget)
    for j in range(8):
        new = {}
        for u, (c, ch) in best.items():
            for w in widths:
                u2 = u + int(base[j][w] // U)
                if u2 > cap: continue
                cand = (c + sens[j][w], ch + (w,))
                if u2 not in new or cand[0] < new[u2][0] - 1e-30: new[u2] = cand
        best = new
    return min(best.values(), key=lambda x: x[0]) if best else None
rng = random.Random(111); T = RES['math']['T_res']; n_ok = 0
for it in range(200):
    S = [{2: rng.uniform(1, 10) * 1e-7, 4: rng.uniform(0, 1) * 1e-7} for _ in range(8)]
    pm.sens_of = lambda j, w, S=S: S[j][w]
    B = pm.kvl(2, T) * 8 + rng.randint(0, 9) * (pm.kvl(4, T) - pm.kvl(2, T)) + rng.randint(0, 10 ** 6)
    a = pm.ip(B, T); d = dp(S, B, T)
    if a is None and d is None: n_ok += 1; continue
    n_ok += abs(a['cost'] - d[0]) <= 1e-15 * max(1, d[0]) and a['arena_bytes'] <= B
ok['ip_equals_dp_200'] = n_ok == 200
S = [{2: 10.0 + j, 4: 10.0} for j in range(8)]; pm.sens_of = lambda j, w: S[j][w]
known = True
for m in range(9):
    B = pm.kvl(2, T) * 8 + m * (pm.kvl(4, T) - pm.kvl(2, T))
    F = pm.ip(B, T)['F']; known &= F == [2] * (8 - m) + [4] * m
ok['known_answer'] = known
A = P['math']['arms']; uni = RES['math']['arms']
ok['pk_equals_exec1_uniform'] = A['PK']['F'] == [2] * 8 and all(A['PK']['T'][str(j)] == uni['PK']['thresholds'] for j in range(8))
R = P['math']['R']; Tres = P['math']['T_res']
TT = {j: A['LSP']['T'][str(j)] for j in range(8)}; F5 = A['LSP']['F']; sw = A['LSP']['lstar']
def wid(j, L): return [16, 8, 4, F5[j]][sum(1 for t in TT[j] if t < L)]
mx = 0; shape = True
for L in range(1, Tres + 1):
    kvb = sum(pm.kvl(wid(j, L), L) for j in range(8))
    tot = kvb + pm.CONV + ((pm.FP32 + (pm.COD + pm.WS if L == sw else 0)) if L <= sw else (pm.COD + pm.SCR))
    mx = max(mx, tot)
    if L <= 2816: shape &= all(wid(j, L) == 16 for j in range(8))
    elif L <= 4992: shape &= all(wid(j, L) == 8 for j in range(8))
    elif L <= 9728: shape &= all(wid(j, L) == 4 for j in range(8))
    else: shape &= all(wid(j, L) == F5[j] for j in range(8))
ok['lsp_peak_le_R'] = mx <= R and mx >= 0.99 * R; ok['lsp_stage_shape'] = shape
ok['lsp_F_mix'] = sorted(F5) == [2, 2, 2, 2, 4, 4, 4, 4]
src = open(os.path.join(HERE, 'vllm111.py')).read()
ok['kv_fq_per_layer_T'] = "l = _att_l(impl); T = PK['T'][str(l)]" in src and 'self._e111l = _att_index(layer)' in src
print(json.dumps(dict(ok=ok, PASS=all(ok.values()), lsp_peak=mx, R=R)))
sys.exit(0 if all(ok.values()) else 1)
