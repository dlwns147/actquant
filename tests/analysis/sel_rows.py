# 11-24 PRIOR-GUIDED SEARCH finals: print the idx list of <arm dir>/archs.csv rows whose arch was NOT benchmarked already at the
# same idx by s0le / jrsel (or by the dirs passed in PRIOR), so only new configs are benchmarked; rashomon_verdict reuses the rest.
# Usage: M=<m> D=<arm dir> [PRIOR="dir1 dir2"] python3 tests/analysis/sel_rows.py
import os, csv, json
m = os.environ['M']; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
prev = [f'save/awq_table/2611231600_{m}_{T}_s0le', f'save/awq_table/2611231945_{m}_{T}_jrsel'] + os.environ.get('PRIOR', '').split()
key = lambda s: json.dumps(json.loads(s), sort_keys=True)
seen = {}
for d in prev:
    for r in csv.DictReader(open(d + '/archs.csv')): seen.setdefault(int(r['idx']), set()).add(key(r['arch_json']))
new = [r['idx'] for r in csv.DictReader(open(os.environ['D'] + '/archs.csv')) if key(r['arch_json']) not in seen.get(int(r['idx']), set())]
print(','.join(new))
