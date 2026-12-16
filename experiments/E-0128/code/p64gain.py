"""p64: export head gains (stride 128, widths 3,4,6,8; all 768 heads) + SE to p64/gains128.npz. cwd /SSD/actquant_rloop/E-0128 in aqrl_main."""
import json, numpy as np
d = 'p64/cells128'; f = lambda t: f'{d}/PLAN_{t}_m1000_s128.json'
base = np.array(json.load(open(f('B2')))['per_item_whole']); G = np.zeros((768, 4)); S = np.zeros((768, 4))
for h in range(768):
    for i, w in enumerate((3, 4, 6, 8)):
        x = base - np.array(json.load(open(f(f'H_{h // 32}_{h % 32}_{w}')))['per_item_whole']); G[h, i] = x.mean(); S[h, i] = x.std(ddof=1) / len(x) ** .5
np.savez('p64/gains128.npz', gain=G, se=S, widths=np.array([3, 4, 6, 8])); print(G.shape, np.median(S))
