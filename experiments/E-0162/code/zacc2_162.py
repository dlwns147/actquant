"""E-0162 p1 step 3 (context): accuracy and cap rate by grid for the E-0132 p5 ZebraLogic 120 items (4-6 grids), arms K3-fp32 and K3-S20 at 128 MB. Reads only.
usage: python zacc2_162.py <out.json>"""
import json, glob, collections, sys
res = {}
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0132/**/pu_K3-*_m128*.jsonl', recursive=True)):
    arm = f.split('/pu_')[1][:-6]
    seen = set()
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if not str(r.get('id', '')).startswith('zebra|') or (r['id'], r.get('k')) in seen: continue
        seen.add((r['id'], r.get('k')))
        g = r.get('subject') or r['id'].split('-')[2].replace('x', '*')
        o = res.setdefault(arm, {}).setdefault(g, [0, 0.0, 0, 0]); o[0] += 1; o[1] += float(r.get('exact') or 0); o[2] += int(bool(r.get('hit_cap'))); o[3] += r.get('n_gen') or 0
out = {a: {g: dict(rows=v[0], acc=v[1] / v[0], cap=v[2] / v[0], mean_ngen=v[3] / v[0]) for g, v in sorted(d.items())} for a, d in res.items()}
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for a, d in out.items(): print(a, {g: (v['rows'], round(v['acc'], 2), round(v['cap'], 2)) for g, v in d.items()})
