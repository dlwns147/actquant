"""E-0168 p4: assemble analysis rows from the per-unit files of the scoring queue (run on gs15; reads NO accuracy summary, only checks completeness when called with --check).
usage: collect168.py SCOREDIR OUT_rows.jsonl OUT_ruler.jsonl [--check]
rows: {"task","plan","item","seed","correct","capped"} (pu_ value, capped counts as wrong: correct=0 if hit_cap); ruler rows {"plan","cell","item","correct"}.
--check: only counts (items per plan/task/seed, identical id sets for every plan, cap-hit counts pooled over plans); prints no accuracy."""
import sys, json, glob, re, collections
D, RO, RR = sys.argv[1:4]; check = '--check' in sys.argv
PL = ['G7', 'DB7', 'A1', 'A1sham', 'B1']; rows = []; ru = []
for f in sorted(glob.glob(D + '/pu_*.jsonl')):
    m = re.match(r'pu_(G7|DB7|A1sham|A1|B1)_(math|zebra|ruler)_', f.split('/')[-1])
    if not m: continue
    p, t = m.groups()
    for l in open(f):
        r = json.loads(l)
        if t == 'ruler': ru.append(dict(plan=p, cell=r['cell'], item=r['id'], correct=float(r['value']), capped=int(bool(r['hit_cap'])))); continue
        c = 0.0 if r['hit_cap'] else float(r['value']); rows.append(dict(task=t, plan=p, item=r['id'], seed=r['seed'], correct=c, capped=int(bool(r['hit_cap']))))
ids = collections.defaultdict(set); capn = collections.Counter(); dup = 0
for r in rows:
    k = (r['plan'], r['task'], r['seed']); dup += (r['item'] in ids[k]); ids[k].add(r['item']); capn[(r['task'], r['seed'])] += r['capped']
exp = {'math': 930, 'zebra': 546}; ok = True
for t in exp:
    for s in (162001, 162002):
        sets = [ids[(p, t, s)] for p in PL]; same = all(x == sets[0] for x in sets)
        print(t, s, {p: len(ids[(p, t, s)]) for p in PL}, 'same ids' if same else 'ID SETS DIFFER', 'pooled cap hits', capn[(t, s)]); ok &= same and len(sets[0]) == exp[t]
rids = collections.defaultdict(set)
for r in ru: rids[r['plan']].add(r['item'])
print('ruler', {p: len(rids[p]) for p in PL}, 'same' if all(rids[p] == rids[PL[0]] for p in PL) else 'DIFFER'); ok &= all(len(rids[p]) == 600 for p in PL) and all(rids[p] == rids[PL[0]] for p in PL)
print('duplicates', dup, 'complete', ok)
if not check:
    assert ok, 'incomplete'; open(RO, 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); open(RR, 'w').write(''.join(json.dumps(r) + '\n' for r in ru))
