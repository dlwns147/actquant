"""enforced end specs from a finished seed. usage mkf96.py OUT SPECS SEED
partner p3: a replay runs at the batch size of the text's own natural run and on the same kind of GPU (batch size and card move the numbers); so sets are made per (rows of the natural set, GPU); 'mf' = that size, read by run196.sh; the partition of each set is printed as `PART NAME`"""
import json, glob, sys, os, re
O, W, s = sys.argv[1:4]; T0 = 32640; TE = 248069; X = [248069,271,332,18770,21134,332,271,13682,198,59,76367,90]; G = {}; n = nq = 0
PART = {'NVIDIA L40S': 'L40S', 'NVIDIA RTX 6000 Ada Generation': 'RTX6000ADA', 'NVIDIA RTX A6000': 'RTXA6000', 'NVIDIA RTX PRO 6000 Blackwell Server Edition': 'RTXPro6000'}
for f in sorted(glob.glob(f'{W}/m{s}_[0-9][0-9].json')):
    d = json.load(open(f)); J = {r['rid']: r for r in d['rows']}; a = os.path.basename(f)[:-5]; lg = open(f'{O}/{a}.log', errors='replace').read(); mf = int(re.search(r'\[br184\] rows \d+ MF (\d+)', lg)[1]); gpu = PART[re.search(r'"gpu": "([^"]+)"', lg)[1]]; q = 0
    for r in map(json.loads, open(f'{O}/{a}.jsonl')):
        q += 1; g = r['gen'][:32768]
        if TE in g[:T0]: continue
        assert len(g) > T0, (r['rid'], len(g)); x = J[r['rid']]; h = g[:T0] + X; nq += 1; G.setdefault((mf, gpu), []).append(dict(x, rid='F_' + r['rid'], hist=h, t_b=len(h), n_end=len(h) + 64, meta=dict(x['meta'], t0=T0, src=a)))
    assert q == len(J), (a, q); n += q
assert n == 1536, n; j = 0
for (mf, gpu), Q in sorted(G.items()):
    for i in range(k := -(-len(Q) // mf)): json.dump(dict(plan=d['plan'], mf=mf, rows=Q[i::k]), open(f'{W}/f{s}_{j:02d}.json', 'w')); print('SET', gpu, f'f{s}_{j:02d}', 'MF', mf, 'rows', len(Q[i::k])); j += 1
print('forced', nq, 'sets', j); print('MK DONE')
