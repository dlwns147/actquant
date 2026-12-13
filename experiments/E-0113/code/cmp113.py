"""E-0113 smoke (a) compare: token ids of run A vs run B per (id, k): identical?, first divergence, common-prefix length, lengths.
usage: python cmp113.py <a.jsonl> <b.jsonl> [<c.jsonl> ...]  (all pairs against the first)"""
import json, sys
def load(f): return {(r['id'], r.get('k', 0)): r['gen_ids'] for r in map(json.loads, open(f))}
fs = sys.argv[1:]; A = load(fs[0]); out = []
for f in fs[1:]:
    B = load(f)
    for key in sorted(set(A) & set(B)):
        a, b = A[key], B[key]; n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        r = dict(ref=fs[0].split('/')[-1], other=f.split('/')[-1], id=key[0], k=key[1], identical=a == b, first_div=None if a == b else n, len_ref=len(a), len_other=len(b))
        out.append(r); print(json.dumps(r))
