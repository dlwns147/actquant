"""hist198.py (post hoc, no GPU): does the HISTORY of low KV leave damage once the stored widths are the same? 64 texts forced to 8,191 tokens. AL and PE converge to the same widths at prompt + 8,192: loss by 512-token bins, with the mean number of 2-bit blocks and of 2-bit blocks among the first m"""
import json, numpy as np, mk198 as K
T = [y for y in K.texts() if not y['stopped']]; W = {x['group']: len(x['prompt_ids']) for k in range(2) for x in json.load(open(K.S + f'R3_{k}.json'))['rows']}
D = {a: {r['group']: np.array(r['st'], float)[:, 0] for k in range(2) for r in map(json.loads, open(K.O + f'{a}_{k}.jsonl'))} for a in K.ARMS}; rng = np.random.default_rng(1); ix = rng.integers(0, len(T), (10000, len(T)))
L = {a: np.stack([(D['R3'][y['group']] - D[a][y['group']])[:8190] for y in T]) for a in K.ARMS if a != 'R3'}; ci = lambda d: '%+6.2f [%+6.2f, %+6.2f]' % (d.mean(), *np.percentile(d[ix].mean(1), [2.5, 97.5]))
for i in range(0, 8190, 512):
    s = slice(i, min(i + 512, 8190)); n = [K.widths(a, K.blk(W[y['group']] + i + 256), W[y['group']]) for a in ('AS', 'PF', 'PE', 'AL') for y in T]; n = np.array(n).reshape(4, -1).mean(1)
    print('%5d' % i, '2-bit blocks AS %.0f PF %.0f PE %.0f AL %.0f |' % tuple(n), ' '.join(f'{a} {ci(L[a][:, s].sum(1))}' for a in ('AS', 'PF', 'PE', 'AL')), '| PE - AL', ci((L['PE'] - L['AL'])[:, s].sum(1)))
