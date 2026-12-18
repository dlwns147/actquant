"""E-0154 breakdowns of the frozen scores (login node, light). Reads frozen scores + E-0153 accuracy differences (after the freeze). Writes results/p1_breakdown.json"""
import json, sys, os, numpy as np
from scipy.stats import spearmanr
ROOT = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'; FZ = json.load(open(f'{ROOT}/E-0154/results/p1_scores_frozen.json')); OUT = f'{ROOT}/E-0154/results/p1_breakdown.json'
os.chdir(f'{ROOT}/E-0153'); sys.path.insert(0, 'code')
from p4_common import build, item_means
d = build(); rule = json.load(open('results/p4_rule.json')); pairs = [tuple(p) for p in rule['pairs']]; U = rule['plans']; idx = {p: i for i, p in enumerate(U)}; NS = FZ['streams']
dc = np.array([item_means(d.cells[a], d.cells[b], d.C21, d.ii).mean() * 100 for a, b in pairs]); PA = np.array([idx[a] for a, b in pairs]); PB = np.array([idx[b] for a, b in pairs])
cost = lambda key: np.array([np.mean([FZ['plans'][p]['streams'][str(k)][key] for k in range(NS)]) for p in U]); c2 = np.array([FZ['plans'][p]['eq8_2k'] for p in U])
cw, cu, cf = cost('cw'), cost('cu'), cost('cf'); name = [FZ['plans'][p]['name'] for p in U]; sd = lambda c: c[PB] - c[PA]
out = {}
# pair groups by whether the plans were built from Eq. 8
b = np.array([d.eq8built(p) for p in U]); g = {'both Eq8-built': b[PA] & b[PB], 'one Eq8-built': b[PA] ^ b[PB], 'neither (45)': ~b[PA] & ~b[PB]}
out['pair_groups'] = {k: dict(n=int(m.sum()), **{nm: float(spearmanr(sd(c)[m], dc[m])[0]) for nm, c in (('C_w', cw), ('C', cu), ('C_w_full', cf), ('Eq8_2K', c2))}) for k, m in g.items()}
# by size of the accuracy gap
ad = np.abs(dc); bins = [(0, 2), (2, 6), (6, 15), (15, 100)]
out['by_abs_gap'] = {f'{lo}-{hi}': dict(n=int(((ad >= lo) & (ad < hi)).sum()), sign_agree_C_w=float((np.sign(sd(cw)) == np.sign(dc))[(ad >= lo) & (ad < hi)].mean()), sign_agree_Eq8_2K=float((np.sign(sd(c2)) == np.sign(dc))[(ad >= lo) & (ad < hi)].mean())) for lo, hi in bins}
# C_w wrong sign on pairs with |d| >= 10 points
bad = [(name[a], name[b_], float(dc[i]), float(sd(cw)[i]), float(sd(c2)[i])) for i, (a, b_) in enumerate(zip(PA, PB)) if abs(dc[i]) >= 10 and np.sign(sd(cw)[i]) != np.sign(dc[i])]
out['cw_wrong_sign_big_gap'] = dict(n=len(bad), of=int((ad >= 10).sum()), examples=sorted(bad, key=lambda x: -abs(x[2]))[:12], eq8_2k_also_wrong=int(sum(np.sign(x[4]) != np.sign(x[2]) for x in bad)))
# per plan table
out['plans'] = sorted([dict(name=name[i], acc_note='see E-0153', cw=float(cw[i]), cu=float(cu[i]), cf=float(cf[i]), eq8_2k=float(c2[i]), cw_by_stream=[FZ['plans'][U[i]]['streams'][str(k)]['cw'] for k in range(NS)]) for i in range(len(U))], key=lambda r: r['cw'])
# layer groups and token concentration
lg = np.zeros((4,)); lgu = np.zeros((4,)); top2 = []
for p in U:
    for k in range(NS):
        s = FZ['plans'][p]['streams'][str(k)]; a = np.array(s['cw_layer']); lg += np.array([a[i:i + 6].sum() for i in range(0, 24, 6)]) / a.sum() / (len(U) * NS)
        u = np.array(s['cu_layer']); lgu += np.array([u[i:i + 6].sum() for i in range(0, 24, 6)]) / u.sum() / (len(U) * NS); top2.append(s['cw_top2tok_share'])
out['layer_group_share_layers_0_5_6_11_12_17_18_23'] = dict(C_w=lg.tolist(), C=lgu.tolist()); out['cw_top2_token_share'] = dict(mean=float(np.mean(top2)), min=float(np.min(top2)), max=float(np.max(top2)))
# per-stream plan ranks agreement and per-stream Spearman with accuracy for C_w full list
out['rho_by_stream'] = {key: [float(spearmanr(sd(np.array([FZ['plans'][p]['streams'][str(k)][key] for p in U])), dc)[0]) for k in range(NS)] for key in ('cw', 'cu', 'cf', 'eq8_16k')}
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('plans',)}, indent=1)[:5000])
