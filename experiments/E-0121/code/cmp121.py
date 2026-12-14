"""E-0121 p1 known-answer: token-for-token comparison of two run121 row files (same items, k). Prints rows equal / total, first split position,
and the eviction / grid / over-cap counters of both runs' timing lines.  usage: python cmp121.py <rowsA.jsonl> <rowsB.jsonl>"""
import json, sys
A = {(r['id'], r['k']): r for r in map(json.loads, open(sys.argv[1]))}; B = {(r['id'], r['k']): r for r in map(json.loads, open(sys.argv[2]))}
ks = sorted(set(A) & set(B)); eq = 0; toks = 0; splits = []
for k in ks:
    a, b = A[k]['gen_ids'], B[k]['gen_ids']; toks += len(a)
    if a == b: eq += 1
    else: splits.append((k[0], next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))))
ev = sum(1 for k in ks if (A[k].get('sim') or {}).get('rounds'))
print(json.dumps(dict(a=sys.argv[1], b=sys.argv[2], n=len(ks), only_a=len(set(A) - set(B)), only_b=len(set(B) - set(A)), equal=eq, tokens_a=toks, rows_with_eviction=ev, splits=splits[:10])))
