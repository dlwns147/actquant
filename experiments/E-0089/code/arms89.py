"""E-0089 arms.json for the locked prereg (tiers T_hi = W4+KV4, T_mid = W4+KV3, T_lo = 5.155 GiB; results/picks/enum.json reading A).
Arms built here (each run once, listed in every tier where it is the pick or a family member):
  w4kv4: arm 1 at T_hi (= arm 4 and arm 5 at T_hi: 'same as arm 1')     w4kv3: arm 1 at T_mid (= arm 5 at T_mid)
  w4kv2: reference + family member at T_hi and T_mid (fits both)          fp16: reference
  knap_lo: knapsack at T_lo (finals idx 7 = E-0085 knap5.155)             grid_lo: grid at T_lo (row 344 = E-0085 grid5.155)
Not built (see report): knapsack / grid at T_hi / T_mid, arm 4 at T_mid, arm 6 at T_mid (and T_hi under reading A); infeasible cells per enum.json.
cwd = search_tf5."""
import json, os, sys
sys.path.insert(0, 'tests/rloop'); import e0013_frame as F
E = os.environ['E89']; P = f'{E}/results/picks'; cfg = F.load_cfg(); n = F.L
def uni(w, kv): return dict(q=dict(w={l: [w] * n for l in cfg['linear']}, k=[[kv, 128]] * n, v=[[kv, 128]] * n), p=dict(k=[0] * n, v=[0] * n))
A = dict(fp16=dict(tiers=[], rule='fp16'),
         w4kv4=dict(tiers=['T_hi'], rule='uniform (arm 1; = arms 4, 5 at T_hi)', arch=uni(4, 4)),
         w4kv3=dict(tiers=['T_mid'], rule='uniform (arm 1; = arm 5 at T_mid)', arch=uni(4, 3)),
         w4kv2=dict(tiers=['T_hi', 'T_mid'], rule='reference W4+KV2 (family member)', arch=uni(4, 2)))
for nm, src in (('knap_lo', 'knap_mid'), ('grid_lo', 'grid_mid')):
    d = json.load(open(f'{P}/{src}.json')); A[nm] = dict(tiers=['T_lo'], rule=d['rule'], arch=d['arch'], source=d['source'])
    json.dump(dict(arch=d['arch'], source=d['source'], rule=d['rule']), open(f'{P}/{nm}.json', 'w'))
for k, v in A.items():
    if 'arch' in v: v['memory_bytes'] = F.memory(cfg, v['arch'])
json.dump(A, open(f'{P}/arms.json', 'w'))
for k, v in A.items(): print(k, v['tiers'], v['rule'], v.get('memory_bytes'))
