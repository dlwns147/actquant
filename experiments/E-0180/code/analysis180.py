"""E-0180 analysis: arms on the PoC items (MATH 200 = E-0178 PoC set, ZebraLogic 150 = seed-0 draw of the 546), seed 162001, HX1017, cap 16,384.
Accuracy counts a capped generation as wrong (score169 rule).  Paired by item, bootstrap over items, B = 4000, seed 180, 95 % percentile.
Reports per arm: accuracy, cap share, finished-item accuracy (uncapped rows only), Zebra 'solution' field retention (= tasks99.zebra_score 'parsed', among finished generations and among all rows).
Contrasts: weylsd - weyl (E-0175 rows, primary), weylsd - quad (E-0178 HX1017 rows for MATH, E-0173 rows for Zebra), weylsd - nearest (E-0173 rows via E-0175/p3/nearest; only when 'nearest_ok'), and the same against this experiment's own reruns.
usage: analysis180.py out.json"""
import json, sys, glob, os
import numpy as np
R = '/SSD/actquant_rloop'; E = R + '/E-0180'
def rows(files, ids):
    d = {}
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            r = json.loads(l)
            if r['id'] in ids: d[r['id']] = (float(r['value']), int(bool(r['hit_cap'])), r.get('parsed'))
    return d
ids = {'math': [x['id'] for x in json.load(open(E + '/poc/math200.json'))], 'zebra': [x['id'] for x in json.load(open(E + '/poc/zebra150.json'))]}
G = lambda p: sorted(glob.glob(p))
SRC = {
 'math': {'weylsd': G(E + '/p3/score/pu_weylsd_math_s162001.jsonl'), 'weyl_E175': G(R + '/E-0175/p3/score/pu_weyl_math_s162001_b*.jsonl'), 'quad_E178': G(E + '/p3/ref/pu_hx_math_s1.jsonl'),
          'quad_E173': G(R + '/E-0173/p3/score/pu_quad_math_s162001_b*.jsonl'), 'nearest_E173': G(R + '/E-0175/p3/nearest/pu_nearest_math_s162001_b*.jsonl'),
          'weyl_re': G(E + '/p3/score/pu_weyl_math_s162001.jsonl'), 'quad_re': G(E + '/p3/score/pu_quad_math_s162001.jsonl'), 'nearest_re': G(E + '/p3/score/pu_nearest_math_s162001.jsonl')},
 'zebra': {'weylsd': G(E + '/p3/score/pu_weylsd_zebra_s162001.jsonl'), 'weyl_E175': G(R + '/E-0175/p3/score/pu_weyl_zebra_s162001.jsonl'), 'quad_E173': G(R + '/E-0173/p3/score/pu_quad_zebra_s162001.jsonl'),
           'nearest_E173': G(R + '/E-0175/p3/nearest/pu_nearest_zebra_s162001.jsonl'),
           'weyl_re': G(E + '/p3/score/pu_weyl_zebra_s162001.jsonl'), 'quad_re': G(E + '/p3/score/pu_quad_zebra_s162001.jsonl'), 'nearest_re': G(E + '/p3/score/pu_nearest_zebra_s162001.jsonl')}}
CON = {'math': [('weylsd', 'weyl_E175'), ('weylsd', 'quad_E178'), ('weylsd', 'quad_E173'), ('weylsd', 'nearest_E173'), ('weylsd', 'weyl_re'), ('weylsd', 'quad_re'), ('weylsd', 'nearest_re'),
                ('weyl_E175', 'quad_E178'), ('weyl_re', 'weyl_E175'), ('quad_re', 'quad_E178'), ('quad_E173', 'quad_E178'), ('nearest_re', 'nearest_E173')],
       'zebra': [('weylsd', 'weyl_E175'), ('weylsd', 'quad_E173'), ('weylsd', 'nearest_E173'), ('weylsd', 'weyl_re'), ('weylsd', 'quad_re'), ('weylsd', 'nearest_re'),
                 ('weyl_E175', 'quad_E173'), ('weyl_re', 'weyl_E175'), ('quad_re', 'quad_E173'), ('nearest_re', 'nearest_E173')]}
NB = 4000
def boot(a, b, rng):
    d = a - b; n = len(d); idx = rng.integers(0, n, (NB, n)); bs = 100 * d[idx].mean(1)
    return dict(diff_pp=100 * float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
out = {}; rng = np.random.default_rng(180)
for task in ('math', 'zebra'):
    D = {k: rows(v, set(ids[task])) for k, v in SRC[task].items() if v}; o = dict(n_items=len(ids[task]), arms={}, contrasts={}, cap_contrasts={})
    for k, d in D.items():
        if len(d) != len(ids[task]): o['arms'][k] = dict(n=len(d), note='incomplete: arm not scored on all items'); continue
        v = np.array([d[i][0] for i in ids[task]]); c = np.array([d[i][1] for i in ids[task]]); fin = c == 0
        a = dict(n=len(d), acc=100 * float(v.mean()), cap=100 * float(c.mean()), finished_n=int(fin.sum()), finished_acc=100 * float(v[fin].mean()) if fin.any() else None)
        if task == 'zebra':
            p = np.array([bool(d[i][2]) for i in ids[task]]); a['solution_retention_finished'] = 100 * float(p[fin].mean()) if fin.any() else None; a['solution_retention_all'] = 100 * float(p.mean()); a['n_missing_solution_finished'] = int((~p[fin]).sum())
        o['arms'][k] = a
    for x, y in CON[task]:
        if x in D and y in D and len(D[x]) == len(ids[task]) == len(D[y]):
            ax = np.array([D[x][i][0] for i in ids[task]]); ay = np.array([D[y][i][0] for i in ids[task]]); o['contrasts'][f'{x} - {y}'] = boot(ax, ay, rng)
            cx = np.array([D[x][i][1] for i in ids[task]], float); cy = np.array([D[y][i][1] for i in ids[task]], float); o['cap_contrasts'][f'{x} - {y}'] = boot(cx, cy, rng)
    out[task] = o
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for task in out:
    print('==', task)
    for k, a in out[task]['arms'].items(): print(k, {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in a.items()})
    for k, c in out[task]['contrasts'].items(): print(f'{k}: {c["diff_pp"]:+.2f} [{c["ci95"][0]:+.2f}, {c["ci95"][1]:+.2f}]   cap {out[task]["cap_contrasts"][k]["diff_pp"]:+.2f} [{out[task]["cap_contrasts"][k]["ci95"][0]:+.2f}, {out[task]["cap_contrasts"][k]["ci95"][1]:+.2f}]')
