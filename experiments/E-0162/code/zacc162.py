"""E-0162 p1 step 3: ZebraLogic accuracy by grid for the 120 items of E-0156, arms fp32 and P52DB77 (=DB7 at 7 MB), from pu_zebra_*.jsonl. Reads only.
usage: python zacc162.py <out.json>"""
import json, glob, collections, sys
X = '/SSD/actquant_rloop/E-0156'
out = {}; seen = {}
for f in sorted(glob.glob(f'{X}/acc156*/pu_zebra_*.jsonl')):
    arm = f.split('pu_zebra_')[1].rsplit('_k', 1)[0]
    for l in open(f):
        r = json.loads(l)
        key = (arm, r['id'], r['k'])
        if key in seen: continue
        seen[key] = 1
        o = out.setdefault(arm, {}).setdefault(r['subject'], dict(n=0, exact=0.0, ex0=0.0, cap=0, ngen=0, ids=set()))
        o['n'] += 1; o['exact'] += float(r['exact'] or 0); o['ex0'] += 0.0 if r['hit_cap'] else float(r['exact'] or 0); o['cap'] += int(bool(r['hit_cap'])); o['ngen'] += r['n_gen']; o['ids'].add(r['id'])
res = {a: {g: dict(rows=v['n'], items=len(v['ids']), acc=v['exact'] / v['n'], acc_cap_is_wrong=v['ex0'] / v['n'], cap=v['cap'] / v['n'], mean_ngen=v['ngen'] / v['n']) for g, v in sorted(d.items())} for a, d in out.items()}
json.dump(res, open(sys.argv[1], 'w'), indent=1)
for a in res: print(a, sum(v['rows'] for v in res[a].values()), {g: round(v['acc'], 3) for g, v in res[a].items()})
