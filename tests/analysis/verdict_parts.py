# 11-27 (zero GPU, DIAGNOSIS ONLY -- verdict data, upper bound; nothing here enters the method): across every arm already benchmarked
# (and the knapsack), at the same budget, does the 8-family verdict difference to s0le follow the part differences to s0le? Pools all
# budgets: correlation of d(verdict macro) with d(attention W), d(MLP W), d(K bits), d(V bits), d(K keep), d(V keep); config bootstrap.
import os, sys, json, csv, numpy as np, types
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/rashomon_verdict.py').read(); exec(src[:src.index('pts = {}')])
d_ = open('tests/analysis/dopt_design.py').read(); exec(d_[d_.index('cfg = json.load'):d_.index('key = lambda')].replace("cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]", "cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]"))
PN = ['attnW', 'mlpW', 'Kbits', 'Vbits', 'Kkeep', 'Vkeep']
ARMS2 = dict(ARMS); ARMS2['knapsack'] = KN
def arch_of(arm, i):
    D = ARMS2[arm]; idx = kf(i) if arm == 'knapsack' else i
    if arm == 'S0': D = S0P
    if not os.path.exists(D + '/archs.csv'): return None
    r = [x for x in csv.DictReader(open(D + '/archs.csv')) if int(x['idx']) == idx]
    return json.loads(r[0]['arch_json']) if r else None
for i, b in enumerate(B):
    base = rows('s0le', i); mb = macro(base); ab = arch_of('s0le', i)
    if mb is None or ab is None: continue
    pb = np.array(parts(ab)); seen = {json.dumps(ab, sort_keys=True)}
    for arm in list(ARMS) + ['knapsack']:
        x = load(KN, H, L, kf(i)) if arm == 'knapsack' else rows(arm, i); mx = macro(x); a = arch_of(arm, i)
        if mx is None or a is None or json.dumps(a, sort_keys=True) in seen: continue
        seen.add(json.dumps(a, sort_keys=True)); rows_l = (float(b), arm, mx - mb, np.array(parts(a)) - pb)
        globals().setdefault('R_', []).append(rows_l)
R_ = globals().get('R_', [])
import os as _o
if _o.environ.get('MID'): R_ = [r for r in R_ if r[0] >= sorted(set(float(x) for x in B))[3]]; print('(budgets from the 4th lowest up only)')
dv = np.array([r[2] for r in R_]); dP = np.array([r[3] for r in R_]); rg = np.random.default_rng(0)
print(f'== {m}: {len(R_)} distinct arm configs (vs s0le at the same budget, {len(B)} budgets); verdict macro difference vs part differences')
for j, p in enumerate(PN):
    c = np.corrcoef(dP[:, j], dv)[0, 1]; bs = []
    for _ in range(2000):
        k = rg.integers(0, len(dv), len(dv)); bs.append(np.corrcoef(dP[k, j], dv[k])[0, 1])
    print(f'  {p:6s} corr {c:+.2f} [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}] | mean |d part| {np.abs(dP[:, j]).mean():.2f}')
X = np.column_stack([np.ones(len(dv)), dP]); beta = np.linalg.lstsq(X, dv, rcond=None)[0]
print('  joint OLS (verdict points per unit part difference): ' + ' '.join(f'{p} {v:+.1f}' for p, v in zip(PN, beta[1:])))
