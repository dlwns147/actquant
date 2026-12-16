"""E-0128 p30 (from mkp27): state plans with gradient (Eq.8 x alpha) costs POOLED to the 96 head groups (sum of 8 heads per width), same DP, same KV, same budget as D82 / J72.
usage (cwd E-0128, login node, numpy): python3 code/mkp27.py <outdir>  -> bits_DG82.npy, bits_JG72.npy, kv_*.json, check27.json"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); n = M.n
gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
gc = np.zeros((96, 6))
for h in range(n): gc[gid[h]] += M.stc[h]
SU = M.SU
def pooled(T, kvfix):
    """state DP with 96 items, each = 8 heads sharing one width (cost = pooled stc, units = 8 x head units); same budget formula as mkjoint12.joint"""
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
    if kvfix is None: raise SystemExit('use J72 kv plan')
    return tot
res = {}
P='results/p24/plans_costs24w16/'
for tag, T, ref, kvsrc in (('JG82', 82.18, P+'bits_JOINT82.npy', P+'kv_JOINT82.json'), ('JG93', 93.10, P+'bits_JOINT93.npy', P+'kv_JOINT93.json'), ('DG93', 93.10, 'results/p12/plans/bits_K3D93.npy', 'results/p12/plans/kv_K3D93.json')):
    W = json.load(open(kvsrc))['W']; Wk = np.array([W[l][0][k] for l in range(8) for k in (0, 1)])
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
    kvb = M.slope * M.S.plan_tok(W) if hasattr(M.S, 'plan_tok') else None
    # budget: kv part from the exact slope model for the (possibly mixed) KV plan
    kvb = M.slope * M.S.plan_tok(W)
    # first reproduce the per-head DP reference from the same kv plan (ref check): joint DP for J72 is joint-opt, so reference is read from file, not recomputed
    ref_bits = np.load(ref); ref_sb = int(sum(M.hb(int(b)) for b in ref_bits) + M.QPH * n + 96)
    # pooled DP budget = units left for state under the same rule as the reference: bisect budget so that bytes <= reference bytes, take the max-bytes feasible
    best = None
    for dec in range(0, 40):
        bu = ref_sb // 128 - (M.QPH * n + 96) // 128 - dec
        ch, tt = M.dp(gc, np.tile(8 * SU, (96, 1)), bu)
        bits = np.array([M.SW[ch[gid[h]]] for h in range(n)]); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
        if sb <= ref_sb: best = (bits, tt, sb); break
    bits, tt, sb = best
    mp, Wn = M.peak_of(Wk, bits)
    np.save(f'{out}/bits_{tag}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tag}.json', 'w'))
    res[tag] = dict(state_bytes=sb, ref_bytes=ref_sb, rel=sb / ref_sb - 1, mean_peak=mp / 1e6, hist={int(w): int((bits == w).sum()) for w in M.SW}, ref_hist={int(w): int((ref_bits == w).sum()) for w in M.SW},
                    heads_differ_vs_ref=int((bits != ref_bits).sum()), pooled_cost=float(tt), pooled_cost_ref=float(sum(gc[gid[h], M.SW.index(int(ref_bits[h]))] for h in range(n)) if False else sum(M.stc[h, M.SW.index(int(ref_bits[h]))] for h in range(n))))
    print(tag, json.dumps(res[tag]))
json.dump(res, open(f'{out}/check27.json', 'w'), indent=1)
