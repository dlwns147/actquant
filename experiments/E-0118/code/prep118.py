"""E-0118 p1 strata pool (rule fixed before any A0 row is read).
Source = E-0120 pool120.json (MATH TRAIN, boxed gold, all levels, minus Suite v1 MATH, E-0111 pool111_math, E-0119 held119 and every earlier
MATH-train use; locked order sha256(id), idx = 300000 + position) MINUS the whole E-0120 screen set (first 256 of that order, a superset of
E-0120 dev / selected items; also dropped: any id named in E-0120 sel120.json). Locked order kept.
Screen chunk c = positions [c0, c1) of the remaining list (A0, seed 118000 + idx, k 0, cap 16,384).
usage: python prep118.py <pool120.json> <screen120.json> <sel120.json> <out_dir> <c0> <c1>"""
import json, os, sys
pool, scr, sel, out, c0, c1 = sys.argv[1:7]; c0, c1 = int(c0), int(c1)
P = json.load(open(pool)); S = {x['id'] for x in json.load(open(scr))}
txt = open(sel).read(); D = {x['id'] for x in P if x['id'] + '#' in txt or ('"' + x['id'] + '"') in txt}
assert D <= S, len(D - S)
R = [x for x in P if x['id'] not in S and x['id'] not in D]
os.makedirs(out, exist_ok=True)
json.dump(R[c0:c1], open(f'{out}/screen118_{c0}_{c1}.json', 'w'))
print(json.dumps(dict(pool120=len(P), excluded_screen120=len(S), sel120_ids_named=len(D), remaining=len(R), chunk=[c0, c1], n=len(R[c0:c1]))))
