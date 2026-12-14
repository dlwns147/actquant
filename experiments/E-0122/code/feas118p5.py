"""E-0118 p5 fact 2: per (arm, M) KV schedule T / budget B_b / feasibility for P in {64, 128, 256, 400} (pilot118 prompts are 60-400 tokens) from the sched118 ledger. No GPU.
usage: python feas118p5.py reservation.json 112,128,144,160,192"""
import json, sys
import sched118 as SC
model = json.load(open(sys.argv[1]))['model']; Ms = [float(x) for x in sys.argv[2].split(',')]
print('| M (MB) | arm | fixed state (B) | KV budget (B) | T (8b / 4b / 2b tokens) | B_b @P=64 | @128 | @256 | @400 | feasible (P<=400) | ledger peak max (B) |\n|---|---|---|---|---|---|---|---|---|---|---|')
out = {}
for M in Ms:
    for arm in ('PK', 'SPK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50'):
        S = SC.Sched(model, arm, M * 1e6); r = [S.simulate(P) for P in (64, 128, 256, 400)]
        i = S.info(); ok = all(x['feasible'] and x['ok'] for x in r)
        out[f'{arm}@{M:g}'] = dict(info=i, sims=[{k: x[k] for k in ('P', 'Bb', 'feasible', 'ok', 'peak', 'first_evict_step') if k in x} for x in r])
        print(f"| {M:g} | {arm} | {i['fixed']:,} | {i['kv_budget']:,} | {' / '.join(f'{t:,}' for t in i['T'])} | " + ' | '.join(f"{x['Bb']:,}" for x in r) + f" | {'yes' if ok else '**NO**'} | {max(x['peak'] for x in r):,} |")
json.dump(out, open('feas118p5.json', 'w'), indent=1)
