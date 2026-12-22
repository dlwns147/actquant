"""mkspecs187s6.py: step 6b specs. 80 items x 3 seeds x EX / SW / ST / HX on HX's text cut at the boundary (results/boundary187.json); 20 batches of 4 items (48 rows); smoke = 2 items, 1 seed, 64 new tokens."""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/'
B = json.load(open('experiments/E-0187/results/boundary187.json')); P = {x['group']: x for i in range(8) for x in json.load(open(D + f'specs/ex_0{i}.json'))['rows']}
G = {r['id']: r['gen_ids'] for r in map(json.loads, open(D + 'results/rows_HX_zebra.jsonl'))}
el = sorted(i for i, o in B.items() if all(a in o and o[a]['ok'] and 500 <= o[a]['t'] <= 8000 for a in ('EE', 'HX'))); pk = [el[j] for j in np.random.default_rng(0).permutation(len(el))[:80]]
pk.sort(key=lambda i: B[i]['HX']['t'])                      # batches of similar prefix length (compute only)
def rows(k, seeds, H):
    t = B[k]['HX']['t']; src = f'{k}_EX_s{seeds[0]}'; out = []
    for s in seeds:
        for arm, sch in (('EX', [[1, ['stopq']]]), ('SW', [[t, ['f32_from:' + src]]]), ('ST', [[t, ['stopq']]]), ('HX', [])):
            out.append(dict(rid=f'{k}_{arm}_s{s}', group=k, prompt_ids=P[k]['prompt_ids'], hist=G[k][:t], kind='Q', t_b=t, actions=[], sched=sch, after='free', seed=610000 + 1000 * s + int(k[-3:]), n_end=t + H,
                            klref=None if arm == 'EX' else f'{k}_EX_s{s}', meta=dict(P[k]['meta'], arm=arm, s=s, t=t)))
    return out
for b in range(20): json.dump(dict(plan='HX1017', rows=[r for k in pk[4 * b:4 * b + 4] for r in rows(k, (0, 1, 2), 8192)]), open(D + f'specs/s6_{b:02d}.json', 'w'))
json.dump(dict(plan='HX1017', rows=[r for k in pk[:2] for r in rows(k, (0,), 64)]), open(D + 'specs/s6_smoke.json', 'w')); print(len(el), 'eligible; boundaries', [B[k]['HX']['t'] for k in pk][::13])
