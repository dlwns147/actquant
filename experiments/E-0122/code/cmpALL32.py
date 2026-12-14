"""E-0118 p3 (1): token-level ALL32 vs PK per (item, seed) row: identical generation, first differing generated token, and whether the row's
request owned shadow row 0 (first prefilled = longest prompt in the job, jobs are sorted by prompt length; checked by the row-0 counter = 1 request
per job).  usage: python cmpALL32.py <PK_pm.jsonl glob> <ALL32_pm.jsonl glob> > out.json"""
import glob, json, sys
def load(g):
    R = {}
    for f in sorted(glob.glob(g)):
        for l in open(f):
            r = json.loads(l); R[(r['M'], r['id'], r['k'])] = (r['gen_ids'], r['n_in'], r['t_done'])
    return R
P, A = load(sys.argv[1]), load(sys.argv[2]); out = {}
for key in sorted(A):
    if key not in P: continue
    g1, g2 = P[key][0], A[key][0]; fd = next((i for i, (x, y) in enumerate(zip(g1, g2)) if x != y), None)
    if fd is None and len(g1) != len(g2): fd = min(len(g1), len(g2))
    out.setdefault(str(key[0]), []).append(dict(id=key[1], k=key[2], n_in=A[key][1], same=fd is None, first_diff=fd, len_PK=len(g1), len_ALL32=len(g2)))
S = {}
for M, rows in out.items():
    d = [r for r in rows if not r['same']]
    longest = {}
    for r in rows: longest[r['k']] = max(longest.get(r['k'], 0), r['n_in'])
    S[M] = dict(rows=len(rows), identical=len(rows) - len(d), differ=len(d), first_diff_sorted=sorted(r['first_diff'] for r in d),
                differ_rows=[(r['id'], r['k'], r['first_diff'], r['n_in'], r['n_in'] == longest[r['k']]) for r in sorted(d, key=lambda r: r['first_diff'])])
print(json.dumps(S, indent=1))
