"""E-0173 p4: nearest vs quad only (srq / b2 gate-retired, no rows).  Reuses analysis173.block with ARMS/CON restricted (locked file untouched).
usage: ana_p4.py NEAREST_SCOREDIR E173_SCOREDIR OUT.json"""
import sys, json, glob, re, collections
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import analysis173 as A
A.ARMS = ['nearest', 'quad']; A.CON = [('quad', 'nearest')]
DN, DE, RO = sys.argv[1:4]; rows = []
for D, pat in ((DN, 'HX1017'), (DE, 'quad')):
    for f in sorted(glob.glob(D + '/pu_%s_*.jsonl' % pat)):
        t = re.search(r'_(math|zebra)_', f).group(1); p = 'nearest' if pat == 'HX1017' else 'quad'
        for l in open(f):
            r = json.loads(l); rows.append(dict(task=t, plan=p, item=r['id'], seed=r['seed'], correct=0.0 if r['hit_cap'] else float(r['value']), capped=int(bool(r['hit_cap'])), n_tokens=r.get('n_tokens')))
out = {}
for task in ('math', 'zebra'):
    items, M, C, ns = A.load(rows, task); rng = np.random.default_rng(173); b = A.block(M, C, rng); b['seeds_per_item'] = ns
    fin = {p: 100 * float(M[i].sum() / max(1e-9, (1 - C[i]).sum())) for i, p in enumerate(A.ARMS)}; b['finished_acc'] = fin
    b['finished_n_cells_per_arm'] = {p: float((1 - C[i]).sum() * 2) for i, p in enumerate(A.ARMS)}
    q, n_ = M[1], M[0]; b['paired_cells'] = dict(quad_right_nearest_wrong=float(((q > n_)).sum()), nearest_right_quad_wrong=float(((n_ > q)).sum()))
    # finished-wrong transitions (item-level means): quad wrong & uncapped where nearest right
    b['quad_finished_wrong_where_nearest_right'] = float(((n_ > q) & (C[1] == 0)).sum()); b['nearest_finished_wrong_where_quad_right'] = float(((q > n_) & (C[0] == 0)).sum())
    if task == 'zebra':
        g = np.array([re.search(r'(\d+)x(\d+)', i).groups() for i in items], int); st = {}
        for key, mask in (('houses<=3', g[:, 0] <= 3), ('houses>=4', g[:, 0] >= 4)):
            st[key] = dict(n=int(mask.sum()), acc={p: 100 * float(M[i][mask].mean()) for i, p in enumerate(A.ARMS)}, cap={p: 100 * float(C[i][mask].mean()) for i, p in enumerate(A.ARMS)}, diff_pp=100 * float((M[1][mask] - M[0][mask]).mean()))
        b['grid_strata_first_number'] = st
    d = [k for k in range(len(items)) if M[0][k] != M[1][k]][:12]
    b['paired_12_discordant'] = [dict(item=items[k], nearest=float(M[0][k]), quad=float(M[1][k]), nearest_cap=float(C[0][k]), quad_cap=float(C[1][k])) for k in d]
    out[task] = b
json.dump(out, open(RO, 'w'), indent=1); print(json.dumps({t: {k: v for k, v in out[t].items() if k not in ('paired_12_discordant',)} for t in out}, indent=1))
