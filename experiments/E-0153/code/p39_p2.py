"""E-0153 p2: p39 decisive trio DG82/DW82(DW16)/D82 on seeds k=6-9: acc gap = cap gap + W gap, item-cluster SE and bundle SD. usage: p39_p2.py arms2.json"""
import json, sys, numpy as np, itertools, collections
S = json.load(open(sys.argv[1])); sc = json.load(open('results/p1_scores.json'))['plans']
pid = {v['name']: k for k, v in sc.items() if v['name'] in ('DG82', 'DW16', 'D82')}
cells = {n: {} for n in pid}
for a in S:
    for n, k in pid.items():
        if a['pid'] == k and a['cap'] == 16384:
            for r in a['rows']:
                if 6 <= r[1] <= 9: cells[n].setdefault((r[0], r[1], r[2]), (r[3], r[4], a['key']))
def cl(d, ids):
    u, inv = np.unique(ids, return_inverse=True); Sg = np.bincount(inv, d); Ng = np.bincount(inv).astype(float); G = len(u); m = d.mean()
    return m * 100, np.sqrt(G / (G - 1) * ((Sg - m * Ng) ** 2).sum()) / len(d) * 100
for A, B in itertools.combinations(['DG82', 'DW16', 'D82'], 2):
    ks = sorted(set(cells[A]) & set(cells[B])); ids = np.array([k[0] for k in ks])
    va = np.array([cells[A][k][0] for k in ks]); vb = np.array([cells[B][k][0] for k in ks]); ca = np.array([cells[A][k][1] for k in ks], float); cb = np.array([cells[B][k][1] for k in ks], float)
    Wa = (1 - ca) * (1 - va); Wb = (1 - cb) * (1 - vb); fa = [cells[A][k][2] for k in ks]; fb = [cells[B][k][2] for k in ks]
    s = f'{A} - {B}: n={len(ks)} items={len(set(ids))}'
    for nm, d in (('acc', va - vb), ('cap gap (B-A)', cb - ca), ('W gap (B-A)', Wb - Wa)):
        m, se = cl(d, ids); s += f' | {nm} {m:+.2f} +- {se:.2f}'
    # bundle (job) level: per (fileA,fileB) means
    b = collections.defaultdict(list)
    for i in range(len(ks)): b[(fa[i], fb[i])].append(i)
    bm = [((va - vb)[ix].mean() * 100, (cb - ca)[ix].mean() * 100, (Wb - Wa)[ix].mean() * 100) for ix in map(np.array, b.values())]
    s += f' | bundles {len(b)}: acc/cap/W SD over bundles ' + '/'.join(f'{np.std([x[j] for x in bm], ddof=1):.2f}' for j in range(3)) if len(b) > 1 else ' | 1 bundle'
    print(s)
