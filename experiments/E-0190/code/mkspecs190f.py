"""long forced replay specs (plan.md): 2 batches of 9 texts x 5 arms, 6,144 tokens. usage (repo root)"""
import json, glob
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; N = 6144; ACT = dict(EX='stopq', HX=None, RSR='rsr', FLIP='rsrflip', BDR='bdr')
S = [r for f in sorted(glob.glob(A + 'E-0187/out/s6/s6_[0-9][0-9].jsonl')) for r in map(json.loads, open(f))]
for src in ('HX', 'EX'):
    T = {}
    for r in S:
        if r['meta']['arm'] == src and len(r['gen']) >= N: T.setdefault(r['group'], r)
    T = [T[k] for k in sorted(T)][:9]; assert len(T) == 9, (src, len(T)); R = []
    for r in T:
        k = f"{r['group']}_{src}"
        for a, x in ACT.items(): R.append(dict(rid=f'{k}_f_{a}', group=r['group'], prompt_ids=r['prompt_ids'], hist=r['gen'][:N], kind='Q', t_b=1, actions=[], sched=[[1, [x]]] if x else [], after='forced', seed=1, n_end=N,
                                               klref=None if a == 'EX' else f'{k}_f_EX', meta=dict(arm=a, src=src, text=k, s=r['meta']['s'])))
    json.dump(dict(plan='HX1017', rows=R), open(A + f'E-0190/specs/f_{src}.json', 'w')); print(src, [r['group'] for r in T], [len(r['gen']) for r in T], len(R))
for s in ('HX',):
    q = json.load(open(A + f'E-0190/specs/f_{s}.json')); q['rows'] = [dict(r, hist=r['hist'][:64], n_end=64) for r in q['rows'][:5]]; json.dump(q, open(A + 'E-0190/specs/f_smoke.json', 'w'))
