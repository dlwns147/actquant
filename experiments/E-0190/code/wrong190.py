"""wrong190.py: what the finished-wrong Zebra answers look like (HG7, HX1017+RSR, DB7+RSR, EE where rows exist). repo root"""
import json, os, numpy as np
B = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; F = {'HG7': 'E-0190/results/s5/{}_HG7_n8_zebra.jsonl', 'RSR': 'E-0190/results/s2/{}_RSR_zebra.jsonl', 'DBR': 'E-0190/results/s3/{}_DBR_zebra.jsonl', 'EE': 'E-0187/results/{}_EE_zebra.jsonl', 'HX': 'E-0190/results/s2/{}_HX_zebra.jsonl'}
S = {}
for a, f in F.items():
    if not os.path.exists(B + f.format('rows')): print(a, 'no rows file'); continue
    P = {u['id']: u for u in map(json.loads, open(B + f.format('pu')))}; n = dict(wrong=0, no_think_close=0, no_json=0, json_wrong=0); ex = []; bad = set()
    for r in map(json.loads, open(B + f.format('rows'))):
        u = P[r['id']]
        if float(u['value']) or u['hit_cap']: continue
        n['wrong'] += 1; bad.add(r['id']); t = r['text']; ans = t.rsplit('</think>', 1)[-1]
        k = 'no_think_close' if '</think>' not in t else 'no_json' if '{' not in ans else 'json_wrong'; n[k] += 1
        if len(ex) < 60: ex.append((k, len(r['gen_ids']), len(ans), ans[-260:].replace('\n', ' ')))
    S[a] = bad; print(a, n); [print('    ', e) for e in ex[:(5 if a == 'HG7' else 1)]]
print('HG7 wrong shared with DBR', len(S['HG7'] & S.get('DBR', set())), 'RSR', len(S['HG7'] & S.get('RSR', set())))
g = lambda f: np.load('experiments/' + f).reshape(24, 32); H, G, D = g('E-0187/code/bits_HX1017.npy'), g('E-0190/code/bits_HG7.npy'), g('E-0189/code/bits_DB7.npy')
print('mean bits by layer'); [print(n, a.mean(1).round(1).tolist()) for n, a in (('HX', H), ('HG7', G), ('DB7', D))]; print('HX > HG7 heads by layer', (H > G).sum(1).tolist()); print('HX < HG7           ', (H < G).sum(1).tolist())
def objs(t):
    o = []; d = json.JSONDecoder(); i = 0
    while (j := t.find('{', i)) >= 0:
        try: x, e = d.raw_decode(t[j:]); o += [x] if isinstance(x, dict) else []; i = j + e
        except Exception: i = j + 1
    return o
low = lambda x: {str(k).lower().strip(): low(v) for k, v in x.items()} if isinstance(x, dict) else str(x).lower().strip()
def grid(g):
    g = json.loads(g) if isinstance(g, str) else g; g = g.get('solution', g) if isinstance(g, dict) else g
    return low({h: dict(zip(g['header'][1:], r[1:])) for h, r in zip([f'House {r[0]}' for r in g['rows']], g['rows'])}) if isinstance(g, dict) and 'header' in g else low(g)
for a in ('HG7', 'DBR', 'RSR'):
    c = dict(parse_fail=0, only_letter_case=0, keys_missing=0, values_wrong=0)
    for r in map(json.loads, open(B + F[a].format('rows'))):
        if r['id'] not in S[a]: continue
        G0 = grid(r['gold']); s = [low(o['solution']) for o in objs(r['text'].rsplit('</think>', 1)[-1]) if isinstance(o.get('solution'), dict)]
        if not s: c['parse_fail'] += 1; continue
        s = s[-1]; k = all(isinstance(s.get(h), dict) and set(G0[h]) <= set(s[h]) for h in G0)
        c['only_letter_case' if k and all(s[h][q] == G0[h][q] for h in G0 for q in G0[h]) else 'values_wrong' if k else 'keys_missing'] += 1
    print(a, c)
