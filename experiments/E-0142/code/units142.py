"""eligible units: P52DB7 dev generations (seeds 6, 7) with no </think> in the first 4096 generated tokens and n_gen > 4096."""
import json, sys
te = 248069
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0132/acc52/P52DB7_pm.jsonl')]
U = sorted([r['id'], r['k']] for r in rows if r['k'] in (6, 7) and r['n_gen'] > 4096 and te not in r['gen_ids'][:4096])
json.dump(U, open(sys.argv[1], 'w'))
S = [[r['id'], r['k']] for r in rows if [r['id'], r['k']] in U and not r['preempted'] and r['n_gen'] > 4200]
json.dump(S[:1], open(sys.argv[2], 'w')); json.dump(S[:4], open(sys.argv[3], 'w'))
print(len(U), 'eligible; preempted in original', sum(1 for r in rows if [r['id'], r['k']] in U and r['preempted']))
