"""E-0118 p4: token-level agreement of each arm with PK at the same cap (rows token-identical over the whole output, first differing
token), per length x cap x task.  python tok118p4.py <p4 rows dir> <out.json>"""
import glob, json, os, sys
from collections import defaultdict
d = sys.argv[1]; R = defaultdict(dict)
for fn in glob.glob(f'{d}/*.jsonl'):
    b = os.path.basename(fn)
    if b.startswith(('timing_', 'per_unit')): continue
    for l in open(fn):
        r = json.loads(l); R[(r['arm'], r['M'] // 10 ** 6, r['L'])][r['id']] = r
out = []
print('| len | M | arm | identical to PK (all) | mk3 | vt | cwe | qa2 | first diff (median token) |')
print('|---|---|---|---|---|---|---|---|---|')
for (a, M, L) in sorted(R, key=lambda k: (k[2], k[1], k[0])):
    if a == 'PK' or ('PK', M, L) not in R: continue
    pk = R[('PK', M, L)]; x = R[(a, M, L)]; per = defaultdict(lambda: [0, 0]); fd = []
    for i, r in x.items():
        g, h = r['gen_ids'], pk[i]['gen_ids']; same = g == h; t = r['task']
        per[t][0] += same; per[t][1] += 1
        if not same: fd.append(next((k for k in range(min(len(g), len(h))) if g[k] != h[k]), min(len(g), len(h))))
    tot = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values()); fd.sort()
    out.append(dict(L=L, M=M, arm=a, identical=tot, n=n, task={t: v for t, v in per.items()}, first_diff=fd))
    print(f"| {L} | {M} | {a} | {tot}/{n} | " + ' | '.join(f"{per[t][0]}/{per[t][1]}" for t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2')) + f" | {fd[len(fd) // 2] if fd else '-'} |")
json.dump(out, open(sys.argv[2], 'w'), indent=1)
