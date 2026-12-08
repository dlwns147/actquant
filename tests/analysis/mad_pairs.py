# 11-28 MAXIMUM-DIFFERENTIATION (MAD) PAIRS (Wang & Simoncelli 2008; gMAD Ma et al. 2018) for comparing search metrics with J:
# within each verdict budget, among plain-J archive candidates (memory within 1 % below b, J within 10 % of best; job 1620003 rows),
# find pairs that J calls equal (|ln J ratio| <= EPS, same memory band) but a challenger M separates most. Zero GPU; prints what the
# J-indifference set holds per challenger, in units of M's spread over the whole candidate set.
import os, sys, json, csv, types, itertools, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
EPS = float(os.environ.get('EPS', 0.02))
C = f'save/awq_table/2611270330_{m}_{T}_sgapcand'; R = {r['idx']: r for r in csv.DictReader(open(C + '/archs.csv'))}
X = {}
for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl')):
    g = x['src']['chat:gov_report']; a = json.loads(R[str(x['idx'])]['arch_json']); p = parts(a)
    X[str(x['idx'])] = dict(lnJ=float(np.log(np.mean(g['jsd']))), dH=float(np.mean(g['dH'])), rkl=float(np.mean(g['kl_qp'])),
                            attW=p[0], mlpW=p[1], Kb=p[2], Vb=p[3], mem=mem(a), who=R[str(x['idx'])]['who'], b=float(R[str(x['idx'])]['budget']))
CH = ['dH', 'attW', 'mlpW', 'Kb', 'Vb']
sd = {c: np.std([v[c] for v in X.values() if v['who'].startswith('cand')]) for c in CH}
print(f'== {m}: {len(X)} rows; EPS {EPS}; challenger sd over candidates ' + ' '.join(f'{c} {sd[c]:.3f}' for c in CH))
for i in range(10):
    ks = [k for k, v in X.items() if v['who'] == f'cand_b{i}' and v['mem'] <= v['b']]
    if len(ks) < 2: continue
    b = X[ks[0]]['b']; prs = [(k1, k2) for k1, k2 in itertools.combinations(ks, 2) if abs(X[k1]['lnJ'] - X[k2]['lnJ']) <= EPS]
    s = f'  b {b:.3f}: {len(ks)} cands, {len(prs)} J-tied pairs |'
    for c in CH:
        if not prs: break
        k1, k2 = max(prs, key=lambda p: abs(X[p[0]][c] - X[p[1]][c]))
        s += f' {c} {abs(X[k1][c]-X[k2][c])/sd[c]:.2f}sd ({k1},{k2})'
    print(s)
