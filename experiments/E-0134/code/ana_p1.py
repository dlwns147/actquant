"""E-0134 p1 step 1 analysis: paired (item, seed) rows on dev pilot118, 96 MB, cap 16384; per-item mean difference, SE over items; 95% interval = +-1.96 SE.
usage: python3 ana_p1.py <dir with pu_K3-<ARM>_m96_k<seed>.jsonl> [out.md]. S30 = E-0128 p3e dev rows seeds 0,1 (reused; same items / path)."""
import json, glob, sys, collections, numpy as np
D = sys.argv[1]
def load(pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
A = {a: load(f'pu_K3-{a}_m96_k[01].jsonl') for a in ('S30', 'RFIT44', 'RPCA44')}
def diff(a, b):
    it = collections.defaultdict(list)
    for k in set(A[a]) & set(A[b]): it[k[0]].append(A[a][k]['value'] - A[b][k]['value'])
    m = np.array([np.mean(v) for v in it.values()]); n = len(m)
    return 100 * m.mean(), 100 * m.std(ddof=1) / np.sqrt(n), n, sum(len(v) for v in it.values())
out = ['| arm | rows | acc % | cap hit % | mean n_gen | evict rounds/row |', '|---|---|---|---|---|---|']
for a, d in A.items():
    if not d: out.append(f'| {a} | 0 | - | - | - | - |'); continue
    r = list(d.values())
    out.append(f'| {a} | {len(r)} | {100*np.mean([x["value"] for x in r]):.1f} | {100*np.mean([x["hit_cap"] for x in r]):.1f} | {np.mean([x["n_gen"] for x in r]):.0f} | {np.mean([x.get("evict_rounds") or 0 for x in r]):.1f} |')
out += ['', '| contrast | pt ± SE | 95% interval | items / rows |', '|---|---|---|---|']
for a, b in (('RFIT44', 'S30'), ('RFIT44', 'RPCA44'), ('RPCA44', 'S30')):
    if A[a] and A[b]:
        m, se, n, nr = diff(a, b); out.append(f'| {a} − {b} | {m:+.1f} ± {se:.1f} | [{m-1.96*se:+.1f}, {m+1.96*se:+.1f}] | {n} / {nr} |')
s = '\n'.join(out); print(s)
if len(sys.argv) > 2: open(sys.argv[2], 'w').write(s + '\n')
