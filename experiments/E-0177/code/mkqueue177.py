"""E-0177 p1: queues. usage: python mkqueue177.py pf|main   (gs15 paths). Arms (name: env, plan): g7n GGA+PW 7MB nearest; d7n / d7q DB7 nearest / quad; st91 STEP+PW 9.1 native (plan_STEP579, nearest); d91n / d91q DP-9.1; pc109 PACE-4/8 fp32 scales native (run131r path); d109n / d109q DP-10.9.
pf: one item (first of the manifest) per task per arm, seed 172001, out_pf/. main: all items, tasks math+zebra, seeds 172001 (s1) 172002 (s2), out/. Line names {arm}_{task}_s{1,2}; longest arms first is not needed (workers claim in order)."""
import sys, json
mode = sys.argv[1]; P = '/SSD/actquant_rloop/E-0177'
ARMS = [('g7n', 'nearest', 'G7'), ('d7n', 'nearest', 'DB7'), ('d7q', 'quad', 'DB7'), ('st91', 'nearest', 'plan_STEP579'), ('d91n', 'nearest', 'plan_DP579'), ('d91q', 'quad', 'plan_DP579'),
        ('pc109', 'pace', '-'), ('d109n', 'nearest', 'plan_DP1091'), ('d109q', 'quad', 'plan_DP1091')]
L = []
if mode == 'pf':
    for t in ('math', 'zebra'):
        json.dump(json.load(open(f'{P}/items/{t}.json'))[:1], open(f'{P}/items/pf_{t}.json', 'w'))
    for a, e, p in ARMS:
        for t in ('math', 'zebra'): L.append(f'pf_{a}_{t} {e} {P}/plans/{p}.pt {t} 172001 {P}/items/pf_{t}.json {P}/out_pf')
else:
    for s, seed in ((1, 172001), (2, 172002)):
        for t in ('zebra', 'math'):
            for a, e, p in ARMS: L.append(f'{a}_{t}_s{s} {e} {P}/plans/{p}.pt {t} {seed} {P}/items/{t}.json {P}/out')
open(f'{P}/queue_{mode}.txt', 'w').write('\n'.join(L) + '\n'); print(len(L), 'lines')
