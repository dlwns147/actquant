"""E-0089 phase B picks that the project's stored data supports (cwd = search_tf5):
  u_mid   uniform at B_mid: the uniform config of the project space closest under B_mid (budgets89.py); a tie at equal memory is broken
          toward less K pruning (ThinK's published rule prunes K)
  knap_mid  the knapsack pick at 5.155 GiB (knapsack finals idx 7, as E-0085 knap5.155 / E-0062 knap7)
  grid_mid  the hard-cap grid pick at 5.155 GiB (grid row 344, E-0023 cfg_grid344, as E-0085 grid5.155)
Also lists the stored knapsack finals / grid picks under B_hi (nearest available; not arms) with their slack.
Writes results/picks/<arm>.json ({arch, memory_bytes, slack_bytes, budget, rule, source, lower_than_uniform}) and results/picks/arms.json."""
import csv, json, os, sys
sys.path.insert(0, 'tests/rloop'); import e0013_frame as F
from finalize89 import lower_than
E = os.environ['E89']; P = f'{E}/results/picks'; X = '/SSD/actquant_rloop/work/rloop/experiments/'; cfg = F.load_cfg(); n = F.L
B = json.load(open(f'{P}/budgets.json')); bm, bh = B['B_mid']['bytes'], B['B_hi']['bytes']
def uni(w, k, v): return dict(q=dict(w={l: [w] * n for l in cfg['linear']}, k=[k[:2]] * n, v=[v[:2]] * n), p=dict(k=[k[2]] * n, v=[v[2]] * n))
cl = B['B_mid']['closest_uniform']; top = [r for r in cl if r['bytes'] == cl[0]['bytes']]; u = min(top, key=lambda r: r['k'][2])
ref_mid = uni(u['w'], u['k'], u['v']); ref_hi = uni(4, [2, 128, 0], [2, 128, 0])
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
kn = {int(r['idx']): (r['budget'], json.loads(r['arch_json'])) for r in csv.DictReader(open(KN))}
picks = dict(u_mid=(ref_mid, 'uniform', f"{u['name']} (tie at equal memory: {[r['name'] for r in top]})"),
             knap_mid=(kn[7][1], 'knapsack', f'{KN}#idx=7'),
             grid_mid=(json.load(open(X + 'E-0023/results/prep/cfg_grid344.json'))[0]['arch'], 'grid', 'E-0023/results/prep/cfg_grid344.json (hard-cap grid row 344)'))
arms = json.load(open(f'{P}/arms.json')) if os.path.exists(f'{P}/arms.json') else {}
arms.update(fp16=dict(budget='shared', rule='fp16'), w4kv2=dict(budget='B_hi', rule='uniform', memory_bytes=bh, slack_bytes=0, source='uniform W4 + KV2 g128, no pruning'))
for name, (arch, rule, src) in picks.items():
    m = F.memory(cfg, arch); assert m <= bm, (name, m, bm)
    d = dict(arch=arch, memory_bytes=m, slack_bytes=bm - m, budget='B_mid', rule=rule, source=src, lower_than_uniform=None if rule == 'uniform' else lower_than(arch, ref_mid),
             lower_than_w4kv2=lower_than(arch, ref_hi))
    json.dump(d, open(f'{P}/{name}.json', 'w')); arms[name] = {k: v for k, v in d.items() if k != 'arch'}
    print(name, rule, f'{m / 2**30:.4f} GiB slack {(bm - m) / 2**20:.2f} MiB', src); print('   fewer bits than uniform B_mid:', d['lower_than_uniform']); print('   fewer bits than W4+KV2:', d['lower_than_w4kv2'])
json.dump(arms, open(f'{P}/arms.json', 'w'), indent=1)
print('stored knapsack finals under B_hi:', [(i, b, round((bh - F.memory(cfg, a)) / 2**20, 1)) for i, (b, a) in kn.items() if i % 2 == 1 and F.memory(cfg, a) <= bh])
g89 = json.load(open(X + 'E-0023/results/prep/cfg_grid89.json'))[0]['arch']; print('stored grid row 89 (5.762):', round((bh - F.memory(cfg, g89)) / 2**20, 1), 'MiB under B_hi')
print('stored knapsack finals under B_lo:', [i for i, (b, a) in kn.items() if F.memory(cfg, a) <= B['B_lo']['bytes']])
