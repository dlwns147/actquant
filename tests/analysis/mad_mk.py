# 11-28 MAD TESTBED DESIGN (registered in PROJECT.md 11-28 20:4x). Maximum-differentiation pairs (Wang & Simoncelli 2008; LLM eval: Feng et al.
# ACL 2025, 2404.08008): per verdict budget, among plain-J archive candidates measured in ONE run (job 1620003, memory within 1 % below b),
# the pair J calls equal (|ln J ratio| <= 0.02) that a direction separates most. Directions fixed before any benchmark value, from the
# zero-GPU read mad_pairs.py (mad_1644900): attention-W bits and K bits at 8 budgets (4.750-6.165, spread >= 1 sd), V bits at
# 5.559-6.165 (>= 2 sd), entropy gap at 4.750 / 4.953 (>= 1.27 sd). Writes save/awq_table/2611282040_<m>_<T>_mad/{archs.csv,design.json}.
import os, sys, json, csv, types, itertools, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
C = f'save/awq_table/2611270330_{m}_{T}_sgapcand'; R = {r['idx']: r for r in csv.DictReader(open(C + '/archs.csv'))}; X = {}
for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl')):
    g = x['src']['chat:gov_report']; a = json.loads(R[str(x['idx'])]['arch_json']); p = parts(a)
    X[str(x['idx'])] = dict(lnJ=float(np.log(np.mean(g['jsd']))), dH=float(np.mean(g['dH'])), attW=p[0], mlpW=p[1], Kb=p[2], Vb=p[3], Kk=p[4], Vk=p[5],
                            mem=mem(a), who=R[str(x['idx'])]['who'], b=float(R[str(x['idx'])]['budget']), a=key(a))
PLAN = {kv.split('=')[0]: [int(x) for x in kv.split('=')[1].split('.')] for kv in os.environ['PLAN'].split('/')} if os.environ.get('PLAN') else {'attW': range(1, 9), 'Kb': range(1, 9), 'Vb': range(5, 9), 'dH': (1, 2)}   # 11-29: Llama plan via env PLAN (fixed from its mad_pairs read)
rows, design, ix = [], [], {}
def add(k):
    if X[k]['a'] not in ix: ix[X[k]['a']] = len(rows); rows.append(dict(idx=len(rows), arch_json=X[k]['a'], budget=X[k]['b'], src_idx=k))
    return ix[X[k]['a']]
for d, bs in PLAN.items():
    for i in bs:
        ks = [k for k, v in X.items() if v['who'] == f'cand_b{i}' and v['mem'] <= v['b']]
        prs = [(k1, k2) for k1, k2 in itertools.combinations(ks, 2) if abs(X[k1]['lnJ'] - X[k2]['lnJ']) <= 0.02]
        k1, k2 = max(prs, key=lambda p: abs(X[p[0]][d] - X[p[1]][d])); hi, lo = (k1, k2) if X[k1][d] > X[k2][d] else (k2, k1)
        design.append(dict(direction=d, budget=X[hi]['b'], hi=add(hi), lo=add(lo), **{f'{f}_hi': round(X[hi][f], 4) for f in ('lnJ', 'dH', 'attW', 'mlpW', 'Kb', 'Vb', 'Kk', 'Vk', 'mem')},
                           **{f'{f}_lo': round(X[lo][f], 4) for f in ('lnJ', 'dH', 'attW', 'mlpW', 'Kb', 'Vb', 'Kk', 'Vk', 'mem')}))
        e = design[-1]; print(f"{d:5s} b {e['budget']:.3f}: hi {e['hi']} lo {e['lo']} | dlnJ {e['lnJ_hi']-e['lnJ_lo']:+.3f} | " + ' '.join(f"{f} {e[f+'_hi']:.2f}/{e[f+'_lo']:.2f}" for f in ('attW', 'mlpW', 'Kb', 'Vb', 'Kk', 'Vk', 'dH')))
O = f'save/awq_table/2611282040_{m}_{T}_mad'; os.makedirs(O, exist_ok=True)
with open(O + '/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(design, open(O + '/design.json', 'w'), indent=1); print(f'-> {O}: {len(rows)} configs, {len(design)} pairs')
