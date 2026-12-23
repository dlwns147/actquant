"""mkown191.py: step 3 (ideas i1, design). The EXACT state reads each plan's OWN free text (E-0190 out/d, seed 0, maths prompts, every 2nd = 80), full length up to </think> or the cap. The plan's own reading of the same text is already saved (st, raw log p </think>). + 12 texts of EE as a check of the reader. own_{0..2}"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; TE = 248069; Q = []
for a in ('RSR', 'HG7', 'DBR', 'W5S', 'W5E', 'EE'):
    L = sorted((r for r in map(json.loads, open(D + f'E-0190/out/d/{a}_0.jsonl')) if r['meta']['kind'] == 'math'), key=lambda r: r['group']); assert len(L) == 160
    for r in L[::2][:12 if a == 'EE' else None]:
        g = r['gen']; n = g.index(TE) + 1 if TE in g else len(g)
        Q.append(dict(rid=f"{r['group']}_{a}", group=r['group'], prompt_ids=r['prompt_ids'], hist=g[:n], kind='Q', t_b=1, actions=[], sched=[[1, ['stopq']]], after='forced', seed=1, n_end=n, klref=None, meta=dict(arm='EX', src=a, text=r['group'])))
for i in range(3): R = Q[i::3]; json.dump(dict(plan='HX1017', rows=R), open(D + f'E-0191/specs/own_{i}.json', 'w')); print(i, len(R), sum(x['n_end'] for x in R))
