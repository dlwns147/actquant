import json, numpy as np
H = {}; R = {}
for l in open('/SSD/actquant_rloop/E-0178/conf/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'hx' and r['task'] == 'math' and r['seed'] == 172001: H[r['id']] = r['value']
for l in open('/SSD/actquant_rloop/E-0178/poc/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'hx': H[r['id']] = r['value']
for f in ('/SSD/actquant_rloop/E-0181/poc/scored.jsonl', '/SSD/actquant_rloop/E-0181/poc730/scored.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['arm'] == 'r2h': R[r['id']] = r['value']
ids = sorted(set(H) & set(R)); dv = np.array([R[i] - H[i] for i in ids]) * 100
se = dv.std(ddof=1) / np.sqrt(len(dv)); print('n', len(ids), 'mean diff pp', dv.mean(), 'sd of paired item difference pp', dv.std(ddof=1), 'SE pp', se, 'delta = 2 SE', 2 * se)
json.dump(dict(n=len(ids), mean=dv.mean(), sd=dv.std(ddof=1), se=se, delta=2 * se), open('/SSD/actquant_rloop/E-0181/se930.json', 'w'))
