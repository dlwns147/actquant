"""enforced end specs from a finished seed. usage mkf96.py OUT SPECS SEED"""
import json, glob, sys
O, W, s = sys.argv[1:4]; T0 = 32640; TE = 248069; X = [248069,271,332,18770,21134,332,271,13682,198,59,76367,90]; Q = []; J = {}; n = 0
for f in sorted(glob.glob(f'{W}/m{s}_[0-9][0-9].json')): d = json.load(open(f)); J.update({r['rid']: r for r in d['rows']})
for f in sorted(glob.glob(f'{O}/m{s}_[0-9][0-9].jsonl')):
    for r in map(json.loads, open(f)):
        n += 1; g = r['gen'][:32768]
        if TE in g[:T0]: continue
        assert len(g) > T0, (r['rid'], len(g)); x = J[r['rid']]; h = g[:T0] + X; Q.append(dict(x, rid='F_' + r['rid'], hist=h, t_b=len(h), n_end=len(h) + 64, meta=dict(x['meta'], t0=T0)))
assert n == len(J) == 1536, n; N = -(-len(Q) // 42)
for j in range(N): json.dump(dict(plan=d['plan'], rows=Q[j::N]), open(f'{W}/f{s}_{j:02d}.json', 'w'))
print('forced', len(Q), 'sets', N); print('MK DONE')
