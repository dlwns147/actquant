"""E-0169 p4: assemble analysis rows from the per-unit files of the p4 scoring queue (reads no accuracy summary; --check prints only counts).
usage: collect169_p4.py SCOREDIR roles.json OUT_rows.jsonl OUT_ruler.jsonl [--check]
roles.json: {"ROLE": "PLANTAG"}: the plan tag in the file names pu_<PLANTAG>_(math|zebra|ruler)_...jsonl. Two roles that share a plan tag get the same rows under both role names (one scored run, two rows of the report)."""
import sys, json, glob, re, collections
D, RF, RO, RR = sys.argv[1:5]; check = '--check' in sys.argv
roles = json.load(open(RF)); tags = sorted(set(roles.values())); byt = collections.defaultdict(list)
for r, t in roles.items(): byt[t].append(r)
rows = []; ru = []
for f in sorted(glob.glob(D + '/pu_*.jsonl')):
    m = re.match(r'pu_(.+?)_(math|zebra|ruler)(?:_|\.)', f.split('/')[-1])
    if not m or m.group(1) not in byt: continue
    p, t = m.groups()
    for l in open(f):
        r = json.loads(l)
        for role in byt[p]:
            if t == 'ruler': ru.append(dict(plan=role, cell=r['cell'], item=r['id'], correct=float(r['value']), capped=int(bool(r['hit_cap'])))); continue
            c = 0.0 if r['hit_cap'] else float(r['value']); rows.append(dict(task=t, plan=role, item=r['id'], seed=r['seed'], correct=c, capped=int(bool(r['hit_cap']))))
ids = collections.defaultdict(set); capn = collections.Counter(); dup = 0
for r in rows:
    k = (r['plan'], r['task'], r['seed']); dup += (r['item'] in ids[k]); ids[k].add(r['item']); capn[(r['task'], r['seed'])] += r['capped']
exp = {'math': 930, 'zebra': 546}; ok = True; PL = sorted(roles)
for t in exp:
    for s in (162001, 162002):
        sets = [ids[(p, t, s)] for p in PL]; same = all(x == sets[0] for x in sets)
        print(t, s, {p: len(ids[(p, t, s)]) for p in PL}, 'same ids' if same else 'ID SETS DIFFER'); ok &= same and len(sets[0]) == exp[t]
rids = collections.defaultdict(set)
for r in ru: rids[r['plan']].add(r['item'])
print('ruler', {p: len(rids[p]) for p in PL}, 'same' if all(rids[p] == rids[PL[0]] for p in PL) else 'DIFFER'); ok &= all(len(rids[p]) == 600 for p in PL) and all(rids[p] == rids[PL[0]] for p in PL)
print('duplicates', dup, 'complete', ok)
if not check:
    assert ok, 'incomplete'; open(RO, 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); open(RR, 'w').write(''.join(json.dumps(r) + '\n' for r in ru))
