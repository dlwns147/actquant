"""print the --cells string for shard i of n of the 21 locked plans (sorted by plan name; names in SKIP removed first). usage: mkcells.py i n [skip,names]"""
import json, sys
R = json.load(open('/SSD/actquant_rloop/E-0154/plans_resolved.json'))
names = sorted((v['name'], v['path']) for v in R.values()); assert len(names) == 21
skip = set(sys.argv[3].split(',')) if len(sys.argv) > 3 and sys.argv[3] else set()
names = [x for x in names if x[0] not in skip]; i, n = int(sys.argv[1]), int(sys.argv[2])
print(','.join(['ref=/SSD/actquant_rloop/E-0118/plans/plan_ALL32f.pt'] + [f'{a}={b}' for k, (a, b) in enumerate(names) if k % n == i]))
