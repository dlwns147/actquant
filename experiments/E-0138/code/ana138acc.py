"""E-0138 p1 stage 2 analysis (container, numpy only): paired per-item accuracy of plan arms vs A on fresh120_p12 (seeds 6-9).
usage: python3 ana138acc.py <acc dir (E-0132/acc138)> <acc52 dir> <out.json>
Unit = item (mean over the 4 seeds); diff = arm - A per item; SE = sd(diff)/sqrt(n items). Strata = reference output length (mean n_gen of the fp32-state K3 run P60F32 over seeds 6-9): <4K, 4-8K, >=8K."""
import sys, json, numpy as np, os
a138, a52, out = sys.argv[1:4]
def load(p):
    R = {}
    for l in open(p):
        r = json.loads(l); R.setdefault(r['id'], {})[int(r['k'])] = (float(r['value']), bool(r['hit_cap']), int(r['n_gen']))
    return R
arms = {'A': f'{a138}/pu_P138A.jsonl', 'B': f'{a138}/pu_P138B.jsonl', 'C': f'{a138}/pu_P138C.jsonl', 'A_old(P52DB7)': f'{a52}/pu_P52DB7.jsonl', 'HG7(P69HG7)': f'{a52}/pu_P69HG7.jsonl', 'F32(P60F32)': f'{a52}/pu_P60F32.jsonl'}
D = {k: load(v) for k, v in arms.items() if os.path.exists(v)}
ids = sorted(set.intersection(*[set(d) for d in D.values()])); K = [6, 7, 8, 9]
ids = [i for i in ids if all(all(k in D[a][i] for k in K) for a in D)]
ref = np.array([np.mean([D['F32(P60F32)'][i][k][2] for k in K]) for i in ids]); st = np.where(ref < 4096, 0, np.where(ref < 8192, 1, 2)); SN = ['<4K', '4-8K', '>=8K']
M = lambda a, f: np.array([np.mean([f(D[a][i][k]) for k in K]) for i in ids])
acc = {a: M(a, lambda x: x[0]) for a in D}; cap = {a: M(a, lambda x: float(x[1])) for a in D}; wrong = {a: M(a, lambda x: float((x[0] == 0) and not x[1])) for a in D}
R = dict(n_items=len(ids), strata_n={SN[s]: int((st == s).sum()) for s in range(3)}, arms={})
for a in D:
    R['arms'][a] = dict(acc=float(acc[a].mean()), cap_hit=float(cap[a].mean()), wrong_completed=float(wrong[a].mean()), mean_gen=float(M(a, lambda x: x[2]).mean()),
                        by_stratum={SN[s]: dict(acc=float(acc[a][st == s].mean()), cap_hit=float(cap[a][st == s].mean()), wrong_completed=float(wrong[a][st == s].mean())) for s in range(3)})
def pair(x, y, msk=None):
    d = (x - y) if msk is None else (x - y)[msk]; n = len(d); se = d.std(ddof=1) / np.sqrt(n); return dict(diff=float(d.mean()), se=float(se), z=float(d.mean() / se) if se > 0 else None, n=int(n))
R['paired'] = {}
for a in ('B', 'C', 'A_old(P52DB7)', 'HG7(P69HG7)'):
    if a in D and 'A' in D:
        R['paired'][f'{a} - A'] = dict(acc=pair(acc[a], acc['A']), cap_hit=pair(cap[a], cap['A']), wrong_completed=pair(wrong[a], wrong['A']),
                                         by_stratum={SN[s]: pair(acc[a], acc['A'], st == s) for s in range(3)})
if 'B' in D and 'C' in D: R['paired']['C - B'] = dict(acc=pair(acc['C'], acc['B']), by_stratum={SN[s]: pair(acc['C'], acc['B'], st == s) for s in range(3)})
# seed-level view (arms share seeds 6-9 but generations diverge): per-seed accuracy
R['per_seed_acc'] = {a: {k: float(np.mean([D[a][i][k][0] for i in ids])) for k in K} for a in D}
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R, indent=1))
