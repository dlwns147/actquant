"""E-0139 p1 item 4 step D: text-level match of every item-list json (list of dicts with 'user'/'problem') under E-0118..E-0139 (not calls/logs) against the MATH test problems
(hendrycks_math test 5,000; whitespace-stripped, trailing 'Please reason step by step...' suffix removed). usage (container, e76ar python): textmatch139.py <data dir> <root> <out json>"""
import sys, json, os, re, collections
import pyarrow.parquet as pq
D, root, out = sys.argv[1:4]
SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
key = lambda t: ''.join(t.split()); rows = []
for s in SUBJ:
    t = pq.read_table(f'{D}/{s}.parquet').to_pydict()
    for p in t['problem']: rows.append(key(p))
T = {k: i for i, k in enumerate(rows)}
suf = key('Please reason step by step, and put your final answer within \\boxed{}.')
def norm(u):
    k = key(u)
    return k[:-len(suf)] if k.endswith(suf) else k
res = {}; hit = {}
for n in range(118, 140):
    for dp, dn, fn in os.walk(f'{root}/E-{n:04d}'):
        dn[:] = [x for x in dn if x not in ('calls', 'logs', '__pycache__', 'raw', 'gen')]
        for f in fn:
            if not f.endswith('.json'): continue
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 30e6: continue
                d = json.load(open(p))
            except Exception: continue
            if not (isinstance(d, list) and d and isinstance(d[0], dict)): continue
            tx = [x.get('user') or x.get('problem') for x in d]; tx = [t for t in tx if isinstance(t, str)]
            if not tx: continue
            m = {T[norm(t)] for t in tx if norm(t) in T}
            ids = collections.Counter(str(x.get('id', '')).split('|')[0] for x in d if isinstance(x, dict))
            res[p] = dict(n=len(tx), matched=len(m), idfmt=dict(ids.most_common(3)))
            for i in m: hit.setdefault(i, []).append(f'E-{n:04d}/' + f)
json.dump(dict(files=res, hit={k: v for k, v in hit.items()}), open(out, 'w')); print(len(res), 'item-list files;', len(hit), 'distinct MATH-test problems matched by text')
for p, r in sorted(res.items()):
    if r['matched']: print(r['matched'], '/', r['n'], r['idfmt'], p)
