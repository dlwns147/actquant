"""E-0175: assemble analysis rows (reads only counts with --check).  usage: collect175.py OUT_rows.jsonl SCOREDIR [SCOREDIR ...] [--check] ; files pu_<ARM>_(math|zebra)_...jsonl, ARM in nearest|quad|weyl|sr|DB7(=nearest HX1017 rows are named by E-0173's gate; map below).
weyl / sr come from E-0175's score dir, nearest / quad from E-0173's (read only after E-0173's lock exists; by this analysis)."""
import sys, json, glob, re, collections
a = [x for x in sys.argv[1:] if not x.startswith('--')]; RO, DIRS = a[0], a[1:]; check = '--check' in sys.argv; PL = ['nearest', 'quad', 'weyl', 'sr']; rows = []
for D in DIRS:
    for f in sorted(glob.glob(D + '/pu_*.jsonl')):
        m = re.match(r'pu_(nearest|quad|weyl|sr)_(math|zebra)_', f.split('/')[-1])
        if not m: continue
        p, t = m.groups()
        for l in open(f):
            r = json.loads(l); c = 0.0 if r['hit_cap'] else float(r['value']); rows.append(dict(task=t, plan=p, item=r['id'], seed=r['seed'], correct=c, capped=int(bool(r['hit_cap']))))
ids = collections.defaultdict(set); dup = 0
for r in rows:
    k = (r['plan'], r['task'], r['seed']); dup += (r['item'] in ids[k]); ids[k].add(r['item'])
exp = {'math': 930, 'zebra': 546}; ok = True
for t in exp:
    for s in (162001, 162002):
        sets = [ids[(p, t, s)] for p in PL]; same = all(x == sets[0] for x in sets); print(t, s, {p: len(ids[(p, t, s)]) for p in PL}, 'same ids' if same else 'ID SETS DIFFER'); ok &= same and len(sets[0]) == exp[t]
print('duplicates', dup, 'complete', ok)
if not check:
    assert ok, 'incomplete'; open(RO, 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
