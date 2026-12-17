"""E-0139 p1 item 4 step B: MATH test universe (hendrycks_math test 5,000 incl. MATH-500; idx = subject order algebra, counting_and_probability, geometry, intermediate_algebra,
number_theory, prealgebra, precalculus, then split row order = the idx of the 'math|<idx>' ids) minus the ids found by inventory139.py (scan jsons given as args; E-0118..E-0139).
usage (container, e76ar python): univ139.py <data dir with parquets+math500.jsonl> <out json> scan1.json [scan2.json ...]"""
import sys, json, glob, collections
import pyarrow.parquet as pq
D, out, scans = sys.argv[1], sys.argv[2], sys.argv[3:]
SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
key = lambda t: ''.join(t.split()); rows = []
for s in SUBJ:
    t = pq.read_table(f'{D}/{s}.parquet').to_pydict()
    for p, l in zip(t['problem'], t['level']): rows.append((len(rows), s, l, key(p)))
m5 = {key(json.loads(l)['problem']) for l in open(f'{D}/math500.jsonl')}
m5idx = {r[0] for r in rows if r[3] in m5}
used = collections.defaultdict(set); files = []
for sc in scans:
    d = json.load(open(sc)); files += d['read']
    for i, ex in d['used'].items(): used[int(i)] |= set(ex)
U = {i for i in used if i < len(rows)}
res = dict(n_test=len(rows), n_math500_matched=len(m5idx), n_used_idx=len(U), n_used_in_math500=len(U & m5idx), n_files=len(files))
res['untouched_all'] = len(rows) - len(U); res['untouched_math500'] = len(m5idx - U); res['untouched_other'] = len(set(range(len(rows))) - m5idx - U)
lv = collections.Counter(rows[i][2] for i in range(len(rows)) if i not in U); res['untouched_by_level'] = dict(sorted(lv.items()))
res['used_by_experiment'] = dict(sorted(collections.Counter(e for i in U for e in used[i]).items()))
json.dump(dict(res=res, untouched=sorted(set(range(len(rows))) - U)), open(out, 'w')); print(json.dumps(res, indent=1))
