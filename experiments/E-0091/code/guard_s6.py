"""Guard for the mixed-bit dense arms (knap5.155 / grid5.155 on engine93x): exit 0 only if E-0093 step 6 passed: results/s6/PASS exists AND
results/s6/unit93x_cuda.json 'pass' true AND mixA / mixB summaries: B1 vs B8 / B24 / B128 all_bitwise true, 0 NaN steps in packed_vs_fake.
Prints the reason otherwise. (E-0093 writes no single PASS file; this is the registered reading of its step-6 acceptance.)"""
import json, os, sys
D = '/SSD/actquant_rloop/work/rloop/experiments/E-0093/results/s6'; bad = []
try:
    if not json.load(open(f'{D}/unit93x_cuda.json')).get('pass'): bad.append('unit93x_cuda pass false')
except Exception as e: bad.append(f'unit93x_cuda: {e}')
for c in ('mixA', 'mixB'):
    try:
        d = json.load(open(f'{D}/{c}_summary.json'))
        for k, v in d['cmp'].items():
            if not v.get('all_bitwise'): bad.append(f'{c} {k} not bitwise')
        if any(r.get('packed_nan_steps') for r in d['packed_vs_fake']): bad.append(f'{c} NaN steps')
    except Exception as e: bad.append(f'{c}: {e}')
if not os.path.exists(f'{D}/PASS'): bad.append('no results/s6/PASS marker (E-0093 has not declared step 6 passed)')
print('PASS' if not bad else 'NOT PASS: ' + '; '.join(bad)); sys.exit(1 if bad else 0)
