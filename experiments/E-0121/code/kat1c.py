"""E-0121 p1c known-answer check: rows of a p1c cell (grid1c) vs the partial rows of the same cell from p1 (grid): compare gen_ids per (id, k). usage: kat1c.py <old _pm.jsonl> <new _pm.jsonl>"""
import json, sys
old = {(r['id'], r.get('k', 0)): r for r in map(json.loads, open(sys.argv[1]))}
new = {(r['id'], r.get('k', 0)): r for r in map(json.loads, open(sys.argv[2]))}
both = [k for k in old if k in new]; eq = [k for k in both if old[k]['gen_ids'] == new[k]['gen_ids']]
print(f'old rows {len(old)} new rows {len(new)} in both {len(both)} gen_ids bit-equal {len(eq)}  differing {len(both) - len(eq)}')
for k in both:
    if k not in eq: o, n = old[k]['gen_ids'], new[k]['gen_ids']; d = next((i for i, (a, b) in enumerate(zip(o, n)) if a != b), min(len(o), len(n))); print('diff', k, 'first diff token', d, 'len', len(o), len(n))
