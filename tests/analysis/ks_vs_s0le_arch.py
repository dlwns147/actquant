# 11-30 knapsack vs s0le arch at the two Qwen3 LOSS budgets (5.155 = b3, 5.762 = b6): where does the knapsack spend bits ours does not?
import sys, csv, json, numpy as np
sys.path.insert(0, '.')
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
K = list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))); S = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv')))
cfg = json.load(open('config/qwen3.json'))[m]
for b in (3, 6, 0, 4):
    ks = json.loads(K[2 * b + 1]['arch_json']); s0 = json.loads(S[b]['arch_json'])
    print(f'== b{b} (s0le budget {S[b].get("budget")}): knapsack row {2*b+1}')
    for lin in ks['q']['w']:
        a, c = np.array(ks['q']['w'][lin]), np.array(s0['q']['w'][lin]); print(f'  W {lin:22s} knap {a.mean():.2f} ours {c.mean():.2f} | layers knap>ours {int((a>c).sum())} <ours {int((a<c).sum())}')
    for t in ('k', 'v'):
        a = np.array([x[0] for x in ks['q'][t]]); c = np.array([x[0] for x in s0['q'][t]]); ga = np.array([x[1] for x in ks['q'][t]]); gc = np.array([x[1] for x in s0['q'][t]])
        pa, pc = np.array(ks['p'][t]), np.array(s0['p'][t])
        print(f'  {t.upper()} bits knap {a.mean():.2f} ours {c.mean():.2f} | gs knap {ga.mean():.0f} ours {gc.mean():.0f} | prune knap {pa.mean():.1f} ours {pc.mean():.1f}')
        print(f'    per layer bits  knap ' + ''.join(map(str, a)) + '\n                    ours ' + ''.join(map(str, c)))
        print(f'    per layer prune knap ' + ' '.join(f'{x:2d}' for x in pa) + '\n                    ours ' + ' '.join(f'{x:2d}' for x in pc))
