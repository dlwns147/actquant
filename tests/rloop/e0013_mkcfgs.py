"""E-0013 v2: build a --cfgs json for e0013_score2.py from knapsack finals rows and draws_<tag>.json files (CPU, file manipulation only).
    python3 tests/rloop/e0013_mkcfgs.py <out.json> knap:7 knap:13 <draws_dir>/draws_pilot_5.155.json ..."""
import csv, json, sys
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
out = []
for s in sys.argv[2:]:
    if s.startswith('knap:'):
        i = s[5:]; out.append(dict(name=f'knap{i}', arch=json.loads(next(r for r in csv.DictReader(open(KN + '/archs.csv')) if r['idx'] == i)['arch_json'])))
    else:
        out += [dict(name=d['name'], arch=d['arch']) for d in json.load(open(s))['draws']]
json.dump(out, open(sys.argv[1], 'w')); print('[mkcfgs]', [c['name'] for c in out], flush=True)
