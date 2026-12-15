"""E-0137 item manifest: 60/bin from the E-0118 pool minus dev ids (E-0132 items/*.json, E-0136 json/jsonl ids), sorted ids, random.Random(137), no replacement.
usage (cwd = rloop root): python3 experiments/E-0137/code/make_items.py <dir with copies of E-0132 items/*.json> <out dir>"""
import json, glob, re, random, sys, hashlib, os
src, out = sys.argv[1], sys.argv[2]
pool = json.load(open('experiments/E-0118/results/gs15/items/strata118.json'))['items']
rx = re.compile(r'mathtrain\|[a-z_]+\|\d+'); ex = set()
for f in glob.glob(src + '/*.json') + glob.glob('experiments/E-0136/**/*.json', recursive=True) + glob.glob('experiments/E-0136/**/*.jsonl', recursive=True):
    ex |= set(rx.findall(open(f).read()))
bins = ['2-4K', '4-8K', '8-12K', '12-16K']; rng = random.Random(137); sel = {}; rep = {}
for b in bins:
    el = sorted(x['id'] for x in pool if x['bin'] == b and x['id'] not in ex)
    k = min(60, len(el)); sel[b] = sorted(rng.sample(el, k)) if k < len(el) else el
    rep[b] = dict(pool=sum(x['bin'] == b for x in pool), excluded=sum(x['bin'] == b and x['id'] in ex for x in pool), eligible=len(el), drawn=k)
byid = {x['id']: x for x in pool}; allit = []; A = []; B = []
for b in bins:
    for j, i in enumerate(sel[b]):
        x = dict(byid[i]); x['bench'] = 'math'; allit.append(x); (A if j % 2 == 0 else B).append(x)
os.makedirs(out, exist_ok=True)
for nm, it in (('e137_math240', allit), ('e137_math240_a', A), ('e137_math240_b', B), ('e137_smoke2', [allit[0], allit[-1]])):
    json.dump(it, open(f'{out}/{nm}.json', 'w'))
h = {nm: hashlib.sha256(open(f'{out}/{nm}.json', 'rb').read()).hexdigest() for nm in ('e137_math240', 'e137_math240_a', 'e137_math240_b', 'e137_smoke2')}
json.dump(dict(report=rep, sha256=h, n=len(allit), n_excluded_ids=len(ex)), open(f'{out}/e137_manifest.json', 'w'), indent=1); print(json.dumps(dict(report=rep, sha256=h, n=len(allit)), indent=1))
