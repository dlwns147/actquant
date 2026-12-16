"""E-0128 p51: head-level w2-JSD state DP. Same as mkp44 (AQ82 = state-only DP, K3 KIVI g128 KV, state bytes <= DG82's) and mkp46 (one-score joint DP, KV units of p47/costs9.npz, ledger target 82.18 MB = AQJ82s) except the state unit is ONE HEAD (768 items, bytes SU[w] each)
with the head cost table p51/costs_p51.npz jsd_h (same noise handling: clip >= 0, isotonic in width, cost(32) = 0; w16 = p47 group cost / 8).
usage (cwd p51/mk = copy of p47/mk with code/): python3 code/mkp51.py <costs_p51.npz> <costs9_p47.npz> <outdir>"""
import sys, os, json
out = sys.argv[3]; os.makedirs(out, exist_ok=True); cf, kf = sys.argv[1], sys.argv[2]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); n = M.n; SW = M.SW; KW = M.KW; SU = M.SU; KU = M.KU
gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z = np.load(cf); st = np.maximum(Z['jsd_h'], 0).copy(); st[:, 0] = 0                       # [768, 6] widths 32,16,8,6,4,2
for h in range(n):
    for j in range(2, 6): st[h, j] = max(st[h, j], st[h, j - 1])
stc = st[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]]                      # SW order (2,4,6,8,16,32)
K = np.load(kf); kvc = np.maximum(K['kv'][0], 0).copy()
for u in range(16):
    for j in (1, 2): kvc[u, j] = max(kvc[u, j], kvc[u, j - 1])
ref_bits = np.load('results/p12/plans/bits_K3D82.npy'); kvsrc = json.load(open('results/p12/plans/kv_K3D82.json')); Wk3 = np.array([kvsrc['W'][l][0][k] for l in range(8) for k in (0, 1)])
ref_sb = int(sum(M.hb(int(b)) for b in ref_bits) + M.QPH * n + 96); res = {}
dg = np.load('results/p27plans/bits_DG82.npy'); gw = lambda b: np.array([b[np.where(gid == g)[0][0]] for g in range(96)])
# AH82s: state-only, K3
best = None
for dec in range(0, 4000):
    bu = ref_sb // 128 - (M.QPH * n + 96) // 128 - dec
    ch, tt = M.dp(stc, np.tile(SU, (n, 1)), bu)
    bits = np.array([SW[c] for c in ch]); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
    if sb <= ref_sb: best = (bits, tt, sb, dec); break
bits, tt, sb, dec = best; mp, _ = M.peak_of(Wk3, bits)
np.save(f'{out}/bits_AH82s.npy', bits); json.dump(dict(W=kvsrc['W']), open(f'{out}/kv_AH82s.json', 'w'))
within = [len(set(bits[gid == g].tolist())) for g in range(96)]
res['AH82s'] = dict(state_bytes=sb, ref_bytes=ref_sb, rel=sb / ref_sb - 1, mean_peak=mp / 1e6, hist={int(w): int((bits == w).sum()) for w in SW}, heads_differ_vs_DG82=int((bits != dg).sum()), pooled_cost=float(tt), dec=dec,
                    groups_with_mixed_widths=int(sum(1 for x in within if x > 1)), pred_state_jsd=float(sum(stc[h, SW.index(int(bits[h]))] for h in range(n))))
# AHJ82s: one score, ledger target 82.18
T = 82.18; tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
for dec in range(0, 4000):
    cost = np.full((n + 16, 6), np.inf); units = np.zeros((n + 16, 6), dtype=np.int64)
    cost[:n] = stc; units[:n] = SU[None]; cost[n:, :3] = kvc; units[n:, :3] = KU[None]
    ch, tt = M.dp(cost, units, int(tot // 128) - dec)
    bits = np.array([SW[c] for c in ch[:n]]); Wk = np.array([KW[j] for j in ch[n:]]); mp, W = M.peak_of(Wk, bits)
    if mp <= T * 1e6: break
sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 4 * 24)
np.save(f'{out}/bits_AHJ82s.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_AHJ82s.json', 'w'))
pk = float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))); ps = float(sum(stc[h, SW.index(int(bits[h]))] for h in range(n)))
res['AHJ82s'] = dict(target=T, mean_peak=mp / 1e6, state_bytes=sb, state_MB=sb / 1e6, kv_widths=[int(x) for x in Wk], kv_hist={int(w): int((Wk == w).sum()) for w in KW}, state_hist={int(w): int((bits == w).sum()) for w in SW}, pred_jsd=pk + ps, pred_kv=pk, pred_state=ps, dec=dec)
b47s = np.load('../../p47/plans_s/bits_AQ.npy') if os.path.exists('../../p47/plans_s/bits_AQ.npy') else None
for k, v in res.items(): print(k, json.dumps(v))
json.dump(res, open(f'{out}/check51.json', 'w'), indent=1)
