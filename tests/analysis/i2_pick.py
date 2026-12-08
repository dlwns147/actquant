# REGISTERED 11-22 (PROJECT.md 'I2 REGISTERED'): RANK step. Per band the member with the lowest mean answer-onset JSD on the RULER-style
# seed-7 prompts (ties: lowest J_r); writes save/awq_table/<OUT>/archs.csv (idx, arch_json, budget, kind, ruler_jsd, same_as_jr) for the
# 10 budgets, flagging rows identical to the J_r finals (no re-run needed there).
import os, sys, json, csv, glob, numpy as np
m = os.environ.get('M', 'Qwen3-8B'); OUT = os.environ['OUT']; JRD = os.environ['JRD']
B = json.load(open(f'tests/analysis/i2_bands_{m}.json')); C = {c['id']: c['arch'] for c in json.load(open(f'../twin/i2rank_plan_{m}.json'))['configs']}
R = {}
for f in glob.glob(f'save/awq_table/2611221720_i2rank/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): R[x['id']] = np.mean([r['jsd'] for r in x['rows'] if r['fam'] == 'RULER'])
JR = {r['budget']: r for r in csv.DictReader(open(f'save/awq_table/{JRD}/archs.csv'))}
rows = []
for i, (b, v) in enumerate(sorted(B.items(), key=lambda kv: float(kv[0]))):
    band = [k for k in v['band'] if k in R]; assert len(band) == len(v['band']), f'{b}: {len(band)} / {len(v["band"])} ranked'
    pick = min(band, key=lambda k: (R[k], band.index(k)))
    same = json.dumps(C[pick], sort_keys=True) == json.dumps(json.loads(JR[b]['arch_json']), sort_keys=True)
    rows.append(dict(idx=i, arch_json=json.dumps(C[pick]), budget=b, kind='I2', ruler_jsd=round(R[pick], 6), same_as_jr=same))
    print(f'  {b}: band {len(band)}, RULER JSD ' + ' '.join(f'{R[k]:.4f}' for k in band) + f' -> {pick} ({"= J_r final" if same else "differs"})')
os.makedirs(f'save/awq_table/{OUT}', exist_ok=True)
with open(f'save/awq_table/{OUT}/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('->', f'save/awq_table/{OUT}/archs.csv')
