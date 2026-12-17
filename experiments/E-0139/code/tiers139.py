"""E-0139 p1 item 4 step E (container, e76ar python): untouched-MATH-test tiers. usage: tiers139.py <data dir> <E-0139 dir> <out json>"""
import sys, json, collections
import pyarrow.parquet as pq
D, B, out = sys.argv[1:4]
SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
key = lambda t: ''.join(t.split()); lv = []; tx = []
for s in SUBJ:
    t = pq.read_table(f'{D}/{s}.parquet').to_pydict(); lv += t['level']; tx += [key(p) for p in t['problem']]
m5 = {key(json.loads(l)['problem']) for l in open(f'{D}/math500.jsonl')}; M5 = {i for i, t in enumerate(tx) if t in m5}
text = json.load(open(f'{B}/data/text.json')); byfile = collections.defaultdict(set)
for i, fs in text['hit'].items():
    for f in fs: byfile[f.split('/')[-1]].add(int(i))
pool = byfile['held119.json']; allm = set().union(*byfile.values())
nonpool = set(map(int, json.load(open(f'{B}/results/p1/nonpool_repo.json'))['ids'])) | set(map(int, json.load(open(f'{B}/results/p1/nonpool_gs15.json'))['ids']))
mh76 = byfile['mathheld76.json']; p2048 = byfile['pool2048.json']
R = {}
cnt = lambda S: dict(n=len(S), math500=len(S & M5), other=len(S - M5), by_level=dict(sorted(collections.Counter(lv[i] for i in S).items())), level345=sum(lv[i] in ('Level 3', 'Level 4', 'Level 5') for i in S))
full = set(range(len(tx)))
R['n_test'] = len(tx); R['n_math500'] = len(M5)
R['listed_anywhere (held119 pool listing, pool2048, mathheld76, sel119, acc*, pilot)'] = len(allm | nonpool)
R['T1_strict_untouched = test - every id mentioned in any E-0118..E-0139 manifest incl. pool listings'] = cnt(full - allm - nonpool)
used2 = nonpool | p2048 | mh76
R['T2_untouched_by_selection/calibration/dev/verdict (pool listing held119 NOT counted; ids used: sel119 32, pool2048 test part 512, acc*, mathheld76 120)'] = cnt(full - used2)
R['T3_held119_pool_not_used_downstream = held119 - T2-used (A0 traces were generated for these in E-0119; never selected/calibrated/dev/verdict)'] = cnt(pool - used2)
R['sets'] = dict(held119=len(pool), pool2048_test_part=len(p2048), mathheld76=len(mh76), mathheld76_in_held119=len(mh76 & pool), nonpool_ids=len(nonpool), pool2048_in_held119=len(p2048 & pool), sel119_or_acc_in_held119=len(nonpool & pool))
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R, indent=1))
