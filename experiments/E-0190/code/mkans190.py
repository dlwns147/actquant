"""mkans190.py: answer-phase rescue (plan.md, LETTER CASE). HG7 + RSR histories up to and including </think> replayed, then free. Cohort: finished-wrong Zebra rows with a JSON answer, thinking <= 7,000 tokens, and as many correct rows nearest in thinking length. Arms: R0; stopq (exact from the first answer token) on layer 0, 1-9, 10-17, all. K = 4 seeds. Writes specs/ans_{0,1}.json (disjoint items). repo root"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/'; TE = None
P = {u['id']: u for u in map(json.loads, open(D + 'results/s5/pu_HG7_n8_zebra.jsonl'))}; R = {}
for i in range(8):
    for r in map(json.loads, open(D + f'out/s5/HG7_0{i}.jsonl')):
        if r['meta']['task'] == 'zebra' and r['stopped']: R[r['group']] = r
T = {r['id']: r['text'] for r in map(json.loads, open(D + 'results/s5/rows_HG7_n8_zebra.jsonl'))}
import collections
c = collections.Counter(t for r in list(R.values())[:200] for t in set(r['gen']) if r['gen'].count(t) == 1); TE = 248069
def cut(r): g = r['gen']; return len(g) - 1 - g[::-1].index(TE) + 1 if TE in g else None
assert sum(cut(r) is not None for r in R.values()) > .95 * len(R), ('wrong </think> id', c.most_common(8))
F = [k for k in sorted(R) if not float(P[k]['value']) and not P[k]['hit_cap'] and '</think>' in T[k] and '{' in T[k].rsplit('</think>', 1)[1] and cut(R[k]) and cut(R[k]) <= 7000]; O = [k for k in sorted(R) if float(P[k]['value']) and cut(R[k]) and cut(R[k]) <= 7000]; S = []
for k in F: j = min((o for o in O if o not in S), key=lambda o: abs(cut(R[o]) - cut(R[k]))); S.append(j)
AR = dict(R0=None, L0='0', L1_9=','.join(map(str, range(1, 10))), L10_17=','.join(map(str, range(10, 18))), ALL=','.join(map(str, range(24)))); Q = [[], []]
for n, k in enumerate(F + S):
    r = R[k]; t = cut(r)
    for a, l in AR.items():
        for s in range(4): Q[n % 2].append(dict(rid=f'{k}_{a}_{s}', group=k, prompt_ids=r['prompt_ids'], hist=r['gen'][:t], t_b=t, kind='Q', klref=None, actions=[], after='free', seed=190700 + 10 * n + s, n_end=t + 2048, sched=[[1, ['rsr']]] + ([[t, ['stopq@' + l]]] if l else []), meta=dict(task='zebra', arm=a, k=s, cohort='fail' if k in F else 'ok', idx=r['meta']['idx'], gold=r['meta']['gold'])))
for i in (0, 1): json.dump(dict(plan='HG7', rows=Q[i]), open(D + f'specs/ans_{i}.json', 'w'))
m = [r for r in Q[0] if len(r['hist']) < 1500][:5]; json.dump(dict(plan='HG7', rows=Q[0][:10] if not m else m), open(D + 'specs/ans_smoke.json', 'w')); print('failed', len(F), 'matched', len(S), 'rows', [len(q) for q in Q], 'think length', np.percentile([cut(R[k]) for k in F], (0, 50, 100)))
