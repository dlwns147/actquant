"""scoreans190.py: answer-phase rescue (plan.md, LETTER CASE). Official Zebra score (E-0099 tasks99) on the generated answer; failures sorted into key case / key whitespace / other. Cluster bootstrap over histories, rng 0. container, cwd D/E-0190. 12-23 fix (partner p14): text after </think> only, capped = wrong, as score169.py"""
import json, sys, numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code'); from tasks99 import zebra_score, last_json
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); A = ('R0', 'L0', 'L1_9', 'L10_17', 'ALL'); V = {}; K = {}; C = {}
for i in (0, 1):
    for r in map(json.loads, open(f'out/ans/ans_{i}_{i}.jsonl')):
        m = r['meta']; t = T.decode(r['gen'], skip_special_tokens=False).split('</think>')[-1]; v = float(r['stopped']) * zebra_score(t, m['gold'])['value']; V[r['group'], m['arm'], m['k']] = v; C[r['group']] = m['cohort']; k = 'right'
        if not v:
            p = last_json(t); s = p.get('solution') if isinstance(p, dict) else None; k = 'cap' if not r['stopped'] else 'unparsed'
            if isinstance(s, dict):
                def fix(f): return float(all(str({f(a): b for a, b in (({f(h): x for h, x in s.items()}).get(f(f'House {n + 1}')) or {}).items()}.get(f(q), '')).lower().strip() == w.lower().strip() for n, row in enumerate(m['gold']['rows']) for q, w in zip(m['gold']['header'][1:], row[1:]))) if all(isinstance(x, dict) for x in s.values()) else 0.
                k = 'key_case' if fix(str.lower) else 'key_space' if fix(lambda z: z.lower().strip()) else 'other'
        K[m['cohort'], m['arm'], k] = K.get((m['cohort'], m['arm'], k), 0) + 1
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(100 * float(x), 1) for x in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
o = {}
for c in ('fail', 'ok'):
    G = sorted(g for g in C if C[g] == c); M = {a: np.array([np.mean([V[g, a, k] for k in range(4)]) for g in G]) for a in A}; o[c] = dict(n=len(G), right={a: round(100 * float(M[a].mean()), 1) for a in A}, minus_R0={a: ci(M[a] - M['R0']) for a in A[1:]}, kinds={a: {k[2]: n for k, n in sorted(K.items()) if k[:2] == (c, a)} for a in A}); print(c, len(G)); [print('  ', k, v) for k, v in o[c].items()]
json.dump(o, open('results/ans190.json', 'w'), indent=1)
