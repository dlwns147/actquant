"""mkrep191.py: specs of step 2 (state -> cue / closing). 32 non-benchmark prompts, one text each (16 written by r_H, 16 by r_D; the swap cell's thinking reaches 4,096 tokens), first 4,096 tokens forced. Per plan P (HX1017, DB7): EX exact decode state; P; P with layers 11,12,14 / 10-17 / 19,20,22 / 0-9 exact from token 2; EXp / EXm = exact row with the plan's own accumulated state error added with sign +1 / -1 ONCE at token 2,048, exact afterwards.
rep_{P}_{i}: 16 texts x 8 arms = 128 rows. rsmoke: 2 texts, 96 tokens, injection at 48"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/'; TE = 248069; X = {}
for k in (0,):
    for g in range(4):
        for r in map(json.loads, open(D + f'out/mix/m{k}_{g}.jsonl')):
            if r['meta']['kind'] == 'math' and (r['gen'].index(TE) if TE in r['gen'] else len(r['gen'])) >= 4096: X[r['group'], r['meta']['arm']] = r
G = sorted({g for g, _ in X if (g, 'hH_rD') in X and (g, 'hD_rH') in X}); print('prompts with both texts long', len(G)); G = G[::len(G) // 32][:32]; assert len(G) == 32
AR = dict(EX=[[1, ['stopq']]], P=[[1, ['rsr']]], **{n: [[1, ['rsr']], [2, ['stopq@' + ','.join(map(str, l))]]] for n, l in dict(L11_14=(11, 12, 14), L10_17=range(10, 18), L19_22=(19, 20, 22), L0_9=range(10)).items()})
def rows(T, n, inj):
    o = []
    for i, g in T:
        r = X[g, ('hH_rD', 'hD_rH')[i % 2]]; A = dict(AR, EXp=[[1, ['stopq']], [inj, [f'inject:{g}_P:1.0']]], EXm=[[1, ['stopq']], [inj, [f'inject:{g}_P:-1.0']]])
        for a, s in A.items(): o.append(dict(rid=f'{g}_{a}', group=g, prompt_ids=r['prompt_ids'], hist=r['gen'][:n], kind='Q', t_b=1, actions=[], sched=s, after='forced', seed=1, n_end=n, klref=None if a == 'EX' else f'{g}_EX', meta=dict(arm=a, src=('r_D', 'r_H')[i % 2], text=g, inj=inj)))
    return o
E = list(enumerate(G))
for p in ('HX1017', 'DB7'):
    for i in (0, 1): json.dump(dict(plan=p, rows=rows(E[16 * i:16 * i + 16], 4096, 2048)), open(D + f'specs/rep_{p}_{i}.json', 'w'))
json.dump(dict(plan='DB7', rows=rows(E[:2], 96, 48)), open(D + 'specs/rsmoke.json', 'w')); print('ok')
