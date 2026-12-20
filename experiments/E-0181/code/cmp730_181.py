import json, numpy as np
H = {}
for l in open('/SSD/actquant_rloop/E-0178/conf/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'hx' and r['task'] == 'math' and r['seed'] == 172001: H[r['id']] = (r['value'], r['hit_cap'], r['n_gen'])
R = {}
for l in open('/SSD/actquant_rloop/E-0181/poc730/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'r2h': R[r['id']] = (r['value'], r['hit_cap'], r['n_gen'])
ids = sorted(set(H) & set(R)); a = np.array([R[i][0] for i in ids]); b = np.array([H[i][0] for i in ids]); dv = a - b
rng = np.random.default_rng(0); bs = [dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(10000)]
out = dict(n=len(ids), r2h_acc=100 * a.mean(), hx_acc=100 * b.mean(), r2h_cap=100 * np.mean([R[i][1] for i in ids]), hx_cap=100 * np.mean([H[i][1] for i in ids]), diff=100 * dv.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), r2h_only=int(((a == 1) & (b == 0)).sum()), hx_only=int(((a == 0) & (b == 1)).sum()), same_ngen=sum(R[i][2] == H[i][2] for i in ids))
print('730 MATH seed 162001 (E-0178 conf hx rows):', out)
P = {}; Q = {}
for l in open('/SSD/actquant_rloop/E-0181/poc/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'r2h': P[r['id']] = r['value']
for l in open('/SSD/actquant_rloop/E-0178/poc/scored.jsonl'):
    r = json.loads(l)
    if r['arm'] == 'hx': Q[r['id']] = r['value']
x = np.concatenate([a, np.array([P[i] for i in sorted(P)])]); y = np.concatenate([b, np.array([Q[i] for i in sorted(P)])]); d = x - y
bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
out['pooled'] = dict(n=len(d), diff=100 * d.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5))
print('pooled 930:', out['pooled'])
json.dump(out, open('/SSD/actquant_rloop/E-0181/poc730/cmp730.json', 'w'), indent=1)
