"""E-0128 p4 smoke compare: python3 cmp_p4.py a_pm.jsonl b_pm.jsonl -> per item first differing generated index (None = identical), lengths, n_in."""
import json, sys
def rd(f): return {json.loads(l)['id']: json.loads(l) for l in open(f)}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
for i in sorted(a):
    x, y = a[i]['gen_ids'], b[i]['gen_ids']; n = min(len(x), len(y)); d = next((t for t in range(n) if x[t] != y[t]), None if len(x) == len(y) else n)
    print(i, 'n_in', a[i]['n_in'], 'len', len(x), len(y), 'first_diff_gen_idx', d, '-> total pos', None if d is None else a[i]['n_in'] + d)
