"""E-0170: assemble analysis rows (gs15; reads no accuracy summary, only counts with --check).  DB7 per-unit files come from E-0169's scoring (unchanged), quad / iid from E-0170's.
usage: collect170.py DB7_SCOREDIR E170_SCOREDIR OUT_rows.jsonl OUT_ruler.jsonl [--check]   file names pu_<ARM>_(math|zebra|ruler)_...jsonl"""
import sys, json, glob, re, collections
DD, DE, RO, RR = sys.argv[1:5]; check = '--check' in sys.argv; PL = ['DB7', 'quad', 'iid']; rows = []; ru = []
for D in (DD, DE):
    for f in sorted(glob.glob(D + '/pu_*.jsonl')):
        m = re.match(r'pu_(DB7|quad|iid)_(math|zebra|ruler)_', f.split('/')[-1])
        if not m or (m.group(1) == 'DB7') != (D == DD): continue
        p, t = m.groups()
        for l in open(f):
            r = json.loads(l)
            if t == 'ruler': ru.append(dict(plan=p, cell=r['cell'], item=r['id'], correct=float(r['value']), capped=int(bool(r['hit_cap'])))); continue
            c = 0.0 if r['hit_cap'] else float(r['value']); rows.append(dict(task=t, plan=p, item=r['id'], seed=r['seed'], correct=c, capped=int(bool(r['hit_cap']))))
ids = collections.defaultdict(set); dup = 0
for r in rows:
    k = (r['plan'], r['task'], r['seed']); dup += (r['item'] in ids[k]); ids[k].add(r['item'])
exp = {'math': 930, 'zebra': 546}; ok = True
for t in exp:
    for s in (162001, 162002):
        sets = [ids[(p, t, s)] for p in PL]; same = all(x == sets[0] for x in sets); print(t, s, {p: len(ids[(p, t, s)]) for p in PL}, 'same ids' if same else 'ID SETS DIFFER'); ok &= same and len(sets[0]) == exp[t]
rids = collections.defaultdict(set)
for r in ru: rids[r['plan']].add(r['item'])
print('ruler', {p: len(rids[p]) for p in PL}); ok &= all(len(rids[p]) == 600 for p in PL) and all(rids[p] == rids[PL[0]] for p in PL)
print('duplicates', dup, 'complete', ok)
if not check:
    assert ok, 'incomplete'; open(RO, 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); open(RR, 'w').write(''.join(json.dumps(r) + '\n' for r in ru))
