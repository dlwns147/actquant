import json, random, statistics as st
from scipy.stats import spearmanr
r = json.load(open('results/scores/short_kl.json')); C = r['comps']
key = lambda c: (c['layer_j'], c['part'], c['w'])
d = {key(c): c for c in C}; comps = [(j, p) for j in range(8) for p in 'KV']
out = {}
for a, b in ((2, 3), (2, 4), (3, 4)):
    out[f'spearman_w{a}_w{b}'] = spearmanr([d[(j, p, a)]['mean'] for j, p in comps], [d[(j, p, b)]['mean'] for j, p in comps])[0]
# layer-level (K+V summed) ranking per width
for w in (2, 3, 4):
    lay = [d[(j, 'K', w)]['mean'] + d[(j, 'V', w)]['mean'] for j in range(8)]; out[f'layer_sum_w{w}'] = lay
    out[f'layer_rank_w{w}'] = sorted(range(8), key=lambda j: -lay[j]); out[f'layer_max_over_min_w{w}'] = max(lay) / min(lay)
    out[f'share_top_layer_w{w}'] = max(lay) / sum(lay)
    out[f'median_over_windows_w{w}'] = {f'{j}{p}': st.median(d[(j, p, w)]['per_window']) for j, p in comps}
# bootstrap windows: how often layer 0 is rank 1 (sum K+V), and mean Spearman between bootstrap ranking and full-sample ranking
rng = random.Random(1); n = 32; top0 = {w: 0 for w in (2, 3, 4)}; rho = {w: [] for w in (2, 3, 4)}
for _ in range(1000):
    idx = [rng.randrange(n) for _ in range(n)]
    for w in (2, 3, 4):
        bs = [st.mean(d[(j, p, w)]['per_window'][i] for i in idx) for j, p in comps]; full = [d[(j, p, w)]['mean'] for j, p in comps]
        top0[w] += max(range(16), key=lambda k: bs[k]) in (0, 1, 2, 3); rho[w].append(spearmanr(bs, full)[0])
out['boot_top_is_layer0_or_1_frac'] = {w: top0[w] / 1000 for w in top0}; out['boot_spearman_mean'] = {w: st.mean(rho[w]) for w in rho}
# window heterogeneity: max window / median window for layer 0 K w2; share of the mean from the top window
for j, p in ((0, 'K'), (0, 'V'), (7, 'V')):
    pw = d[(j, p, 2)]['per_window']; out[f'top_window_share_{j}{p}_w2'] = max(pw) / sum(pw)
json.dump(out, open('results/scores/short_kl_summary.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:3500])
