"""E-0097 exec_7 (Q-045): decision tier Tc and the arm picks at Tc. CPU only. Run from the project root.
Memory function (exec_1, B 16, Tcap 34816): model peak = weights + state + c + KV allocated; weights + state + c = 4.0491 GiB (kv2 / kv3 / kv4 rows of mem97.json agree).
KV bytes per attention layer = B x nkv x (D Tcap bk / 8 + D (Tcap / 32) 4 + Tcap D bv / 8 + Tcap (D / 32) 4 + 2 x 64 x D x 2) (checked to 0 bytes against mem97.json).
Tc = midpoint of uniform KV2 and KV3 model peaks; a pick fits iff model peak <= 1.01 x Tc."""
import json, itertools, math
X = 'experiments/E-0097/results'; GiB = 2 ** 30
B, TCAP, NKV, D, G, W, NL = 16, 34816, 4, 256, 32, 64, 8
mem = json.load(open(f'{X}/mem/mem97.json')); pg = json.load(open(f'{X}/mem/mem97pg.json'))
def kvpart(b): return B * NKV * (D * TCAP * b // 8 + D * (TCAP // G) * 4)          # one of K, V, one layer (V has the same bytes)
RING = B * NKV * 2 * W * D * 2
def kvbytes(K, V): return sum(kvpart(k) + kvpart(v) + RING for k, v in zip(K, V))
rows = {r['cfg']: r for r in mem['rows']}
for c, b in (('kv2', 2), ('kv3', 3), ('kv4', 4)): assert kvbytes([b] * NL, [b] * NL) == rows[c]['kv_alloc_gib'] * GiB, c
CONST = rows['kv2']['model_peak_gib'] * GiB - rows['kv2']['kv_alloc_gib'] * GiB
assert abs(rows['kv3']['model_peak_gib'] * GiB - rows['kv3']['kv_alloc_gib'] * GiB - CONST) < 1e6   # kv4 row has base 0.03 GiB lower weights term (not used)
def peak(kv): return CONST + kv
P2, P3 = peak(kvbytes([2] * NL, [2] * NL)), peak(kvbytes([3] * NL, [3] * NL)); TC = (P2 + P3) / 2; CAP = 1.01 * TC; KVCAP = CAP - CONST
tiers = dict(tier='Tc', decision='Q-045', B=B, Tcap=TCAP, const_gib=CONST / GiB, uniform_kv2_peak_gib=P2 / GiB, uniform_kv3_peak_gib=P3 / GiB, uniform_kv4_peak_gib=peak(kvbytes([4] * NL, [4] * NL)) / GiB,
             Tc_gib=TC / GiB, Tc_bytes=TC, cap_bytes_incl_1pct=CAP, cap_gib=CAP / GiB, kv_budget_bytes=KVCAP, kv_budget_gib=KVCAP / GiB,
             how='Tc = (peak(uniform KV2) + peak(uniform KV3)) / 2 with peak = CONST + KV bytes of the exec_1 memory function (results/mem/mem97.json, residuals 0 bytes for KV); cap = 1.01 x Tc (D-056); KV budget = cap - CONST (CONST = weights + state + c = peak(kv2) - KV(kv2)).')
json.dump(tiers, open(f'{X}/tiers.json', 'w'), indent=1)
def rec(arm, name, K, V, extra=0, **kw):
    kv = kvbytes(K, V) if K else None
    return dict(arm=arm, name=name, K=K, V=V, modeled_peak_bytes=None if K is None else peak(kv + extra), modeled_peak_gib=None if K is None else peak(kv + extra) / GiB, cap_bytes=CAP,
                slack_bytes=None if K is None else CAP - peak(kv + extra), slack_gib=None if K is None else (CAP - peak(kv + extra)) / GiB, **kw)
# comps -> cost
def load(fn): return {(c['layer_j'], c['part'], c['w']): max(c['mean'], 0.0) for c in json.load(open(fn))['comps']}   # E-0094 / search_mckp rule: clamp marginal at 0
def load_raw(fn): return {(c['layer_j'], c['part'], c['w']): c['mean'] for c in json.load(open(fn))['comps']}
def knap(cost):
    """exact DP (unit = 1 MiB, every part cost is a multiple) over 16 modules (layer, K / V) x width {2,3,4}; min sum cost s.t. KV <= KVCAP; ties -> most bytes, then fewer total bits."""
    U = 2 ** 20; budget = int((KVCAP - NL * RING) // U); best = {0: (0.0, 0, ())}
    for j in range(NL):
        for part in 'KV':
            new = {}
            for u, (v, bits, ch) in best.items():
                for w in (2, 3, 4):
                    c = kvpart(w); assert c % U == 0; u2 = u + c // U
                    if u2 > budget: continue
                    cand = (v + cost[(j, part, w)], bits + w, ch + (w,))
                    old = new.get(u2)
                    if old is None or cand[0] < old[0] - 1e-15: new[u2] = cand
            best = new
    # choose min cost; tie (within 1e-12) -> more bytes used
    u_best = min(best, key=lambda u: (round(best[u][0], 12), -u)); v, _, ch = best[u_best]
    K = [ch[2 * j] for j in range(NL)]; V = [ch[2 * j + 1] for j in range(NL)]; return K, V, v
def grid(cost):
    """K-width x V-width split product: layers in groups of 2 (j 0-1, 2-3, 4-5, 6-7) share one K width and one V width; K-axis candidates 3^4, V-axis 3^4, product 6561; objective = same sum of costs; best fitting."""
    cands = []
    for kw in itertools.product((2, 3, 4), repeat=4):
        for vw in itertools.product((2, 3, 4), repeat=4):
            K = [w for w in kw for _ in range(2)]; V = [w for w in vw for _ in range(2)]
            kv = kvbytes(K, V)
            if kv <= KVCAP: cands.append((sum(cost[(j, 'K', K[j])] + cost[(j, 'V', V[j])] for j in range(NL)), -kv, K, V))
    cands.sort(key=lambda t: (round(t[0], 12), t[1])); return cands[0][2], cands[0][3], cands[0][0], len(cands)
short, long_ = load(f'{X}/scores/short_kl.json'), load(f'{X}/scores/long_dnll.json')
picks = {}
# arm 1 uniform: highest uniform width that fits
u = max(w for w in (2, 3, 4) if peak(kvbytes([w] * NL, [w] * NL)) <= CAP); picks['1_uniform'] = rec(1, 'uniform', [u] * NL, [u] * NL, rule=f'highest uniform width that fits: KV{u}')
K, V, v = knap(short); picks['2_knap_short_kl'] = rec(2, 'knapsack on short_kl', K, V, objective=v, cost='results/scores/short_kl.json mean KL, clamped at 0')
K, V, v, n = grid(short); picks['3_grid_short_kl'] = rec(3, 'grid on short_kl', K, V, objective=v, n_fitting_products=n, cost='short_kl, groups of 2 layers share (K width, V width)')
K, V, v = knap(long_); picks['4_knap_long'] = rec(4, 'knapsack on long_dnll', K, V, objective=v, cost='results/scores/long_dnll.json mean dNLL, clamped at 0')
K2, V2, v2 = knap(load_raw(f'{X}/scores/long_dnll.json')); picks['4_knap_long']['unclamped_alt'] = dict(K=K2, V=V2, objective=v2, same_as_pick=(K2, V2) == (K, V))
# arm 6 progressive: KV4(T4) + KV2(Tcap) from mem97pg (allocated, ring included once); extra = measured switch transient + pad transient
MAXP = 1414
def pgkv(s):
    T4 = ((MAXP + s + 128 + 1023) // 1024) * 1024
    if T4 >= TCAP: return None
    k4 = B * NKV * (D * T4 * 4 // 8 + D * (T4 // G) * 4) * 2 * NL; k2 = 2 * kvpart(2) * NL
    return T4, k4 + k2 + RING * NL
for r in pg['alloc']:                                                       # the model reproduces the measured allocation
    T4, kv = pgkv(r['s']); assert T4 == r['T4'] and abs(kv - r['kv_gib'] * GiB) < 1, (r['s'], kv / GiB, r['kv_gib'])
EXTRA = max(r['max_extra_peak_mib'] for r in pg['switch']) * 2 ** 20 + 16 * NKV * 1 * 0 + 36 * 2 ** 20      # measured switch transient (69.5 MiB, B 16, done 2,848) + ~35 MB Tref pad scores (exec_5, not measured)
fit = [(s, *pgkv(s)) for s in range(128, 32768, 128) if pgkv(s) and peak(pgkv(s)[1] + EXTRA) <= CAP]
s, T4, kv = fit[-1]; assert all(pgkv(t)[1] > 0 for t in (s,))
picks['6_progressive'] = rec(6, 'progressive KV4->KV2', None, None, s=s, T4=T4)
picks['6_progressive'].update(modeled_peak_bytes=peak(kv + EXTRA), modeled_peak_gib=peak(kv + EXTRA) / GiB, slack_bytes=CAP - peak(kv + EXTRA), slack_gib=(CAP - peak(kv + EXTRA)) / GiB, kv_bytes=kv, extra_bytes_charged=EXTRA,
    extra_basis='max measured switch transient 69.53 MiB (mem97pg, B 16, done 2,848) + 36 MiB for the Tref pad scores (35 MB per layer, exec_5, transient, not measured)', next_s_does_not_fit=s + 128,
    next_s_peak_gib=peak(pgkv(s + 128)[1] + EXTRA) / GiB)
for k, p in picks.items(): json.dump(p, open(f'{X}/picks/Tc_{k}.json', 'w'), indent=1)
print(f"Tc {TC / GiB:.4f} GiB cap {CAP / GiB:.4f} KV budget {KVCAP / GiB:.4f} GiB (const {CONST / GiB:.4f}; kv2 peak {P2 / GiB:.4f}, kv3 {P3 / GiB:.4f})")
for k, p in picks.items():
    print(f"{k:18s} K={p['K']} V={p['V']}" + (f" s={p['s']} T4={p['T4']}" if 's' in p else '') + f"  peak {p['modeled_peak_gib']:.4f} GiB slack {p['slack_gib']:.4f}" + (f"  obj {p['objective']:.3e}" if 'objective' in p else ''))
print('unclamped long alt:', picks['4_knap_long']['unclamped_alt'])
