"""E-0173: assemble analysis rows.  nearest HX1017 rows = E-0169 p4/score pu_HX1017_*.jsonl (reused only when the E-0173 DM=0 sha check equals E-0170's), quad / srq / b2 = E-0173 p3/score pu_<arm>_*.jsonl.
usage: collect173.py NEAREST_SCOREDIR E173_SCOREDIR OUT_rows.jsonl [--check]      (MATH 930 and ZebraLogic 546 items x seeds 162001, 162002; no RULER, user G-99)"""
import sys, json, glob, re, collections
DN, DE, RO = sys.argv[1:4]; check = '--check' in sys.argv; PL = ['nearest', 'quad', 'srq', 'b2']; rows = []
for D in (DN, DE):
    for f in sorted(glob.glob(D + '/pu_*.jsonl')):
        m = re.match(r'pu_(HX1017|quad|srq|b2)_(math|zebra)_', f.split('/')[-1])
        if not m or (m.group(1) == 'HX1017') != (D == DN): continue
        p, t = m.groups(); p = 'nearest' if p == 'HX1017' else p
        for l in open(f):
            r = json.loads(l); c = 0.0 if r['hit_cap'] else float(r['value'])
            rows.append(dict(task=t, plan=p, item=r['id'], seed=r['seed'], correct=c, capped=int(bool(r['hit_cap'])), n_tokens=r.get('n_tokens')))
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
