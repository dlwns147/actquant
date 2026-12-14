"""pool126.json: the p3/p4 item stream (first 512 of items.json + new200.json + short200.json, deduped, same order) followed by repeats of that
stream with new ids / idx (different sampling seed) up to N. usage: mkpool126.py out N f1,f2,..."""
import json, sys
out, N, files = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
base, seen = [], set()
for f in files:
    for x in json.load(open(f)):
        if x['id'] in seen: continue
        seen.add(x['id']); base.append(x)
base = base[:512] if len(base) > 512 else base
pool = list(base); k = 1
while len(pool) < N:
    for x in base:
        if len(pool) >= N: break
        y = dict(x); y['id'] = f"{x['id']}#r{k}"; y['idx'] = int(x['idx']) + 100000 * k; pool.append(y)
    k += 1
json.dump(pool, open(out, 'w')); print(len(base), len(pool))
