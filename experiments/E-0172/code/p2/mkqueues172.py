"""E-0172 p1: queue files. pf = one calibration prompt per pool plan (seed 172001), ctl_short / ctl_long = empty-history selector (both seeds 172001/172002) on every plan, interleaved by seed."""
import json
P = '/SSD/actquant_rloop/E-0172'; pool = json.load(open(f'{P}/plans/pool172.json')); names = list(pool)
pf1 = json.load(open(f'{P}/items/sel_control_short.json'))[:1]; json.dump(pf1, open(f'{P}/items/pf_one.json', 'w'))
open(f'{P}/queue_pf.txt', 'w').write(''.join(f'pf_{n} {P}/plans/{n}.pt 172001 {P}/items/pf_one.json {P}/out_pf\n' for n in names))
for part in ('short', 'long'):
    open(f'{P}/queue_ctl_{part}.txt', 'w').write(''.join(f'ctl_{part}_{n}_s{s} {P}/plans/{n}.pt 17200{s} {P}/items/sel_control_{part}.json {P}/out\n' for s in (1, 2) for n in names))
print(len(names), names)
