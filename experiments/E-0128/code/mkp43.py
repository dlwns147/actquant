"""E-0128 p43 (copy of mkp40: plans G_mathhuman, G_wikigen; stats for all six cost tables). Original docstring: E-0128 p40 (COPY of mkp35.py; costs = G_wiki, G_wiki_s1, G_mathall, G_math(p35)): E-0128 p35 step 3 (login node, numpy): four state plans at DG82's KV (K3D82 KIVI g128 uniform 3) and DG82's state bytes, same pooled 96-group DP as mkp27.
 G_wiki: Eq. 8 (calib118_cost = wiki), G_math: Eq. 8 on the MATH-train corpus, J_wiki / J_math: p35 chunked-JSD group unit costs (noise handling as mkjoint24: clip >=0, cost(32)=0, isotonic in width).
usage (cwd E-0128): python3 code/mkp35.py <costs_p35.npz or -> <outdir>   ('-' = only G_wiki, as a reproduction check of DG82)
writes bits_<tag>.npy, kv_<tag>.json, check35.json (bytes, hist, group diffs vs DG82 / DW82, Spearman between score tables per width)"""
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
def jsd_cost(st):                                  # st [96,6] widths 32,16,8,6,4,2 -> [96,6] in SW order
    s = np.maximum(st, 0).copy(); s[:, 0] = 0
    for g in range(96):
        for j in range(2, 6): s[g, j] = max(s[g, j], s[g, j - 1])
    return s[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]]
A = 4.6e-4
import torch
Z = np.load('results/p35/costs_p35.npz'); ld = lambda f: torch.load(f, weights_only=False)['cost'].double().numpy()
c118 = np.load('results/calib118_cost.npz')['cost']; chm = ld('results/p43/calib_mh.pt'); chw = ld('results/p43/calib_wg.pt'); assert chm.shape == chw.shape == c118.shape
costs = {'G_wiki': pool(c118 * A), 'G_math': pool(Z['eq8_m'] * A), 'G_mathhuman': pool(chm * A), 'G_wikigen': pool(chw * A), 'G_wiki_s1': pool(np.load('results/p40/cost_wikis1.npy') * A), 'G_mathall': pool(np.load('results/p40/cost_mathall.npy') * A)}
ref = 'results/p12/plans/bits_K3D82.npy'; kvsrc = 'results/p12/plans/kv_K3D82.json'
W = json.load(open(kvsrc))['W']; Wk = np.array([W[l][0][k] for l in range(8) for k in (0, 1)]); ref_bits = np.load(ref)
ref_sb = int(sum(M.hb(int(b)) for b in ref_bits) + M.QPH * n + 96); SU = M.SU
dg = np.load('results/p27plans/bits_DG82.npy'); dw = np.load('results/p26b/bits_DW82.npy')
gw = lambda bits: np.array([bits[np.where(gid == g)[0][0]] for g in range(96)])
res = {}
PLAN = ('G_mathhuman', 'G_wikigen')
for tag, gc in costs.items():
    if tag not in PLAN: continue
    best = None
    for dec in range(0, 40):
        bu = ref_sb // 128 - (M.QPH * n + 96) // 128 - dec
        ch, tt = M.dp(gc, np.tile(8 * SU, (96, 1)), bu)
        bits = np.array([SW[ch[gid[h]]] for h in range(n)]); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
        if sb <= ref_sb: best = (bits, tt, sb); break
    bits, tt, sb = best; mp, _ = M.peak_of(Wk, bits)
    np.save(f'{out}/bits_{tag}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tag}.json', 'w'))
    res[tag] = dict(state_bytes=sb, ref_bytes=ref_sb, mean_peak=mp / 1e6, hist={int(w): int((bits == w).sum()) for w in SW}, groups_differ_vs_DG82=int((gw(bits) != gw(dg)).sum()), heads_differ_vs_DG82=int((bits != dg).sum()),
                    groups_differ_vs_DW82=int((gw(bits) != gw(dw)).sum()), heads_differ_vs_DW82=int((bits != dw).sum()), groups_differ_vs_G_math=int((gw(bits) != gw(np.load('results/p35/plans/bits_P35GM.npy'))).sum()), pooled_cost=float(tt))
    print(tag, json.dumps(res[tag]))
tags = list(PLAN) + ['G_wiki']; np.save(f'{out}/bits_G_wiki.npy', np.load('results/p27plans/bits_DG82.npy')); np.save(f'{out}/bits_G_math.npy', np.load('results/p35/plans/bits_P35GM.npy'))
for i in range(len(tags)):
    for j in range(i + 1, len(tags)): res[f'groups_differ_{tags[i]}_{tags[j]}'] = int((gw(np.load(f'{out}/bits_{tags[i]}.npy')) != gw(np.load(f'{out}/bits_{tags[j]}.npy'))).sum())
from scipy.stats import spearmanr
for w in (2, 4, 6, 8, 16):
    k = SW.index(w); res[f'spearman_w{w}'] = {f'{a}~{b}': float(spearmanr(costs[a][:, k], costs[b][:, k])[0]) for a in ('G_mathhuman', 'G_wikigen') for b in ('G_wiki', 'G_math', 'G_wiki_s1', 'G_mathall')}
    res[f'spearman_w{w}']['G_mathhuman~G_wikigen'] = float(spearmanr(costs['G_mathhuman'][:, k], costs['G_wikigen'][:, k])[0])
for c, gc in costs.items():
    res[f'top10_share_{c}'] = {w: float(np.sort(gc[:, SW.index(w)])[::-1][:10].sum() / gc[:, SW.index(w)].sum()) for w in (2, 4, 6, 8)}
    res[f'total_cost_{c}'] = {w: float(gc[:, SW.index(w)].sum()) for w in (2, 4, 6, 8)}
json.dump(res, open(f'{out}/check43.json', 'w'), indent=1)
