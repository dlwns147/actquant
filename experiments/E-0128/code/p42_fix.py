"""p42 step 2b: byte-rebalance S1/S2/S1a by one-width-step changes to fewest non-C/N groups (prefer groups where all four plans agree). cwd E-0128."""
import sys, json, itertools, numpy as np
sys.argv = ['mkjoint24', 'results/p24/costs24w16.npz', 'results/p29_scratch']
sys.path.insert(0, 'code'); import mkjoint24 as M
hb = M.hb; SWs = [2, 4, 6, 8]
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + M.rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z = np.load('results/probes/p42/swap_raw.npz'); C, N, CN = Z['C'], Z['N'], Z['CN']
gw = lambda b: np.array([b[gid == g][0] for g in range(96)])
tobits = lambda g: np.array([g[gid[h]] for h in range(768)])
HB={w:hb(w) for w in SWs}
sb = lambda g: int(sum(8*HB[int(x)] for x in g) + M.QPH * 768 + 96)
ref = 9078880
B = {k: gw(np.load(p)) for k, p in dict(DG82='results/p27plans/bits_DG82.npy', J_wiki='results/p35/plans/bits_J_wiki.npy', G_math='results/p35/plans/bits_G_math.npy', DW82='results/p26b/bits_DW82.npy').items()}
agree = np.array([len({B[k][g] for k in B}) == 1 for g in range(96)])
out = {}; md = []
for name in ('S1', 'S2', 'S1a'):
    g = gw(Z[name + '_bits']); S = set(CN.tolist()) if name != 'S1a' else set(CN[CN // 4 < 12].tolist()); lock = set(CN.tolist())
    cand = [(i, d) for i in range(96) if i not in lock for d in (-1, 1) if 0 <= SWs.index(g[i]) + d < 4]
    best = None
    for r in (0, 1, 2, 3):
        for combo in itertools.combinations(cand, r):
            if len({i for i, _ in combo}) < r: continue
            h = g.copy()
            for i, d in combo: h[i] = SWs[SWs.index(h[i]) + d]
            s = sb(h); err = abs(s - ref) / ref
            if err <= 0.001 and s <= ref + ref * 0.001:
                key = (r, -sum(agree[i] for i, _ in combo), abs(s - ref))
                if best is None or key < best[0]: best = (key, h, combo, s)
        if best: break
    key, h, combo, s = best; out[name] = h
    md.append(f'{name}: adjusted non-C/N groups (group, step): {[(int(i), int(d), int(g[i]), int(h[i])) for i, d in combo]}; bytes {s:,} ({100*(s-ref)/ref:+.3f} %); groups differing from base: {int((h != B["DW82" if name != "S2" else "DG82"]).sum())}; vs DG82 {int((h != B["DG82"]).sum())}, vs DW82 {int((h != B["DW82"]).sum())}')
    np.save(f'results/probes/p42/bits_{name}.npy', tobits(h))
print('\n'.join(md)); open('results/probes/p42/fix.md', 'w').write('\n'.join(md))
