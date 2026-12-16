"""E-0128 p44 (copy of mkp35/mkp43 structure): plan AQ82 = same pooled 96-group DP as mkp27/mkp35 on the actquant wt2 no-chat chunked-JSD group costs (p44/costs_p44.npz jsd_a, noise handling of mkp35 jsd_cost:
clip >= 0, cost(32) = 0, isotonic in width), K3 KIVI g128 KV (K3D82), state bytes <= DG82's. Reference tables: G_wiki (Eq. 8, DG82) and J_wiki (p35 empty-chat wiki JSD).
usage (cwd p44/mk, code/ = E-0128 code copy, results/ = needed result dirs): python3 code/mkp44.py <costs_p44.npz> <outdir>"""
import sys, os, json
out = sys.argv[2]; os.makedirs(out, exist_ok=True); cf = sys.argv[1]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); n = M.n; SW = M.SW
gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
def pool(cs):
    gc = np.zeros((96, 6))
    for h in range(n): gc[gid[h]] += cs[h]
    return gc
def jsd_cost(st):
    s = np.maximum(st, 0).copy(); s[:, 0] = 0
    for g in range(96):
        for j in range(2, 6): s[g, j] = max(s[g, j], s[g, j - 1])
    return s[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]]
A = 4.6e-4
Z = np.load(cf); Z35 = np.load('results/p35/costs_p35.npz')
costs = {'G_wiki': pool(np.load('results/calib118_cost.npz')['cost'] * A), 'J_wiki': jsd_cost(Z35['jsd_w']), 'AQ': jsd_cost(Z['jsd_a'])}
ref = 'results/p12/plans/bits_K3D82.npy'; kvsrc = 'results/p12/plans/kv_K3D82.json'
W = json.load(open(kvsrc))['W']; Wk = np.array([W[l][0][k] for l in range(8) for k in (0, 1)]); ref_bits = np.load(ref)
ref_sb = int(sum(M.hb(int(b)) for b in ref_bits) + M.QPH * n + 96); SU = M.SU
dg = np.load('results/p27plans/bits_DG82.npy'); dw = np.load('results/p26b/bits_DW82.npy'); jw = np.load('results/p35/plans/bits_J_wiki.npy')
gw = lambda bits: np.array([bits[np.where(gid == g)[0][0]] for g in range(96)])
res = {}
gc = costs['AQ']; best = None
for dec in range(0, 40):
    bu = ref_sb // 128 - (M.QPH * n + 96) // 128 - dec
    ch, tt = M.dp(gc, np.tile(8 * SU, (96, 1)), bu)
    bits = np.array([SW[ch[gid[h]]] for h in range(n)]); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
    if sb <= ref_sb: best = (bits, tt, sb); break
bits, tt, sb = best; mp, _ = M.peak_of(Wk, bits)
np.save(f'{out}/bits_AQ.npy', bits); np.save(f'{out}/bits_G_wiki.npy', dg); np.save(f'{out}/bits_J_wiki.npy', jw); json.dump(dict(W=W), open(f'{out}/kv_AQ.json', 'w'))
res['AQ'] = dict(state_bytes=sb, ref_bytes=ref_sb, rel=sb / ref_sb - 1, mean_peak=mp / 1e6, hist={int(w): int((bits == w).sum()) for w in SW}, groups_differ_vs_DG82=int((gw(bits) != gw(dg)).sum()), heads_differ_vs_DG82=int((bits != dg).sum()),
                 groups_differ_vs_J_wiki=int((gw(bits) != gw(jw)).sum()), groups_differ_vs_DW82=int((gw(bits) != gw(dw)).sum()), pooled_cost=float(tt))
for t, b in (('DG82', dg), ('J_wiki', jw)): res[t + '_hist'] = {int(w): int((b == w).sum()) for w in SW}
from scipy.stats import spearmanr
raw = {'G_wiki': costs['G_wiki'], 'J_wiki': np.maximum(Z35['jsd_w'], 0)[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]], 'AQ': np.maximum(Z['jsd_a'], 0)[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]]}
for w in (2, 4, 6, 8, 16):
    k = SW.index(w)
    res[f'spearman_w{w}'] = {f'{a}~{b}': float(spearmanr(costs[a][:, k], costs[b][:, k])[0]) for a, b in (('AQ', 'G_wiki'), ('AQ', 'J_wiki'), ('G_wiki', 'J_wiki'))}
    res[f'spearman_raw_w{w}'] = {f'{a}~{b}': float(spearmanr(raw[a][:, k], raw[b][:, k])[0]) for a, b in (('AQ', 'G_wiki'), ('AQ', 'J_wiki'), ('G_wiki', 'J_wiki'))}
for c, g in costs.items():
    res[f'top10_share_{c}'] = {w: float(np.sort(g[:, SW.index(w)])[::-1][:10].sum() / g[:, SW.index(w)].sum()) for w in (2, 4, 6, 8)}
    res[f'total_cost_{c}'] = {w: float(g[:, SW.index(w)].sum()) for w in (2, 4, 6, 8)}
res['AQ_noise'] = {f'w{w}': dict(frac_neg=float((Z['jsd_a'][:, {32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w]] < 0).mean()), median_se=float(np.median(Z['jsd_se_a'][:, {32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w]])), median_cost=float(np.median(Z['jsd_a'][:, {32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w]]))) for w in (2, 4, 6, 8, 16)}
json.dump(res, open(f'{out}/check44.json', 'w'), indent=1)
print(json.dumps(res['AQ']))
