"""usage p5_prep.py POOLFILE_REL OUT.json : gold per item from one file, 5 random same-type swaps per item (seed 0)."""
import json, sys, random
import p5_det as D
golds = {}
for l in open('/SSD/actquant_rloop/E-0132/' + sys.argv[1]):
    x = json.loads(l); golds[x['id']] = x['gold']
ids = sorted(golds); rng = random.Random(0)
by = {}
for i in ids: by.setdefault(D.atype(golds[i]), []).append(i)
GS = {i: [] for i in ids}
for s in range(5):
    for ty, L in by.items():
        for _ in range(1000):
            P = L[:]; rng.shuffle(P)
            if all(a != b and not D.ok(golds[b], golds[a]) for a, b in zip(L, P)): break
        else: raise SystemExit('no derangement')
        for a, b in zip(L, P): GS[a].append(golds[b])
json.dump(GS, open(sys.argv[2], 'w')); print(len(ids), {k: len(v) for k, v in by.items()})
