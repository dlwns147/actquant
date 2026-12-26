"""mk198h.py go | check | end: step 1e (plan.md): H4, H3, HL on the 183 items the original answers in 8,192 to 16,384 tokens, two seeds, cap 16,384; specs {H4,H3,HL}_{0..7}; end = the end rule (as mk198e.py) for texts that ended inside the thinking -> specs E_{arm}"""
import json, glob, sys, os, numpy as np, mk198 as K
CAP, NP, ARMS, BITS = 16384, 8, ('H4', 'H3', 'HL'), 2.31; IT = K.S + 'items_h.json'
def items():
    if os.path.exists(IT): return json.load(open(IT))
    L = []
    for i in (1, 2): L.append({r['group']: len(r['gen']) if r['stopped'] and K.TE in r['gen'] else 10 ** 6 for r in map(json.loads, open(K.A + f'E-0194/b/ref130_{i}.jsonl'))})
    for i, n in enumerate(('REF', 'REF2')):
        for t in ('math', 'zebra'):
            for r in map(json.loads, open(K.A + f'E-0194/b/results/rows_{n}_{t}.jsonl')): assert r['id'] not in L[i]; L[i][r['id']] = len(r['gen_ids']) if not r['hit_cap'] and K.TE in r['gen_ids'] else 10 ** 6
    b = {g: max(L[0][g], L[1][g]) for g in L[0]}; X = []; keep = ('item', 'idx', 'task', 'gold', 'label', 'plan', 'bin', 'level', 'subject')
    for src, f in (('hard', 'E-0197/specs/QL_0?.json'), ('dev', 'E-0191/specs/bd7KB_0?.json')):
        for x in (x for h in sorted(glob.glob(K.A + f)) for x in json.load(open(h))['rows']):
            if 8192 < b[x['group']] <= CAP: X.append(dict(x, seed=x['seed'] - (1000003 if src == 'hard' else 0), n_end=CAP, meta=dict({k: x['meta'][k] for k in keep if k in x['meta']}, src=src, orig=b[x['group']])))
    assert len(X) == 183 == len({x['group'] for x in X}) and all(not x['hist'] and x['t_b'] == 1 and x['sched'] == [[1, ['rsr']]] for x in X); json.dump(X, open(IT, 'w')); return X
def cap(p): N = K.blk(p + CAP); a = round((3 - BITS) * N); return N, a, K.PB + K.WIN + N * K.B3 - a * (K.B3 - K.B2)
def low(t, M): return max(0, -((M - K.PB - K.WIN - K.B3 * t) // (K.B3 - K.B2)))
def rows(a):
    R = []
    for s in (0, 1):
        for x in items():
            p = len(x['prompt_ids']); m = dict(x['meta'], arm=a, s=s)
            if a != 'H4': m.update(j='LzO', M=K.FAR if a == 'H3' else cap(p)[2], last=p + CAP)
            R.append(dict(x, rid=f"{x['group']}_{a}{s}", seed=x['seed'] + 1000003 * s, meta=m))
    return R
def out(n, R, a): json.dump(dict(plan='HX1017', cmp='HX1017_u2', rows=R, **({} if a == 'H4' else dict(mode='gen', pb=K.PB, kv2='signed', cvt='slope'))), open(K.S + n + '.json', 'w'))
if __name__ == '__main__':
    if sys.argv[1] == 'go':
        X = items(); P = [len(x['prompt_ids']) for x in X]; print(len(X), 'items, hard', sum(x['meta']['src'] == 'hard' for x in X), 'maths', sum(x['meta']['task'] == 'math' for x in X), 'prompt median max', np.median(P), max(P)); q = [cap(p) for p in P]; e = [(3 * N - a) / N for N, a, _ in q]; f = []
        for p, (N, a, M) in zip(P, q): assert low(N, M) == a and all(K.PB + K.WIN + t * K.B3 - low(t, M) * (K.B3 - K.B2) <= M and low(t, M) <= t for t in range(N + 1)); f.append(next(n for n in range(1, CAP) if low(K.blk(p + n), M)))
        print('end bits min max %.3f %.3f' % (min(e), max(e)), '| MB %.1f to %.1f' % (min(c[2] for c in q) / 1e6, max(c[2] for c in q) / 1e6), '| first lowering at generated token, min median max', min(f), np.median(f), max(f))
        for a in ARMS:
            R = rows(a); assert len({r['rid'] for r in R}) == 366
            for k in range(NP): out(f'{a}_{k}', R[k::NP], a)
            print(a, [len(R[k::NP]) for k in range(NP)])
    elif sys.argv[1] == 'check':
        for a in ('H3', 'HL'):
            for k in range(NP):
                f = K.O + f'{a}_{k}.jsonl'; q = np.load(f + '.j107.npz'); J = json.load(open(K.S + f'{a}_{k}.json'))['rows']
                for r, x in enumerate(J):
                    p, M = len(x['prompt_ids']), x['meta']['M']
                    for n in range(p + 1, int(q['last'][r]) + 1): t = K.blk(n); w = low(t, M); assert (q['n2l'][r, :, n] == w).all() and q['ledger'][r, n] == K.PB + K.WIN + t * K.B3 - w * (K.B3 - K.B2) <= M, (x['rid'], n)
                print(a, k, 'widths and ledger PASS')
    else:
        for a in ('H4', 'H3'):
            V = []
            for k in range(NP):
                J = {x['rid']: x for x in json.load(open(K.S + f'{a}_{k}.json'))['rows']}; G = [json.loads(l) for l in open(K.O + f'{a}_{k}.jsonl')]; assert {r['rid'] for r in G} == set(J) and len(G) == len(J)
                for r in G:
                    x = J[r['rid']]; h = list(r['gen']); assert r['seed'] == x['seed'] and (r['stopped'] or len(h) == CAP)
                    if r['stopped'] and K.TE not in h: assert h[-1] in K.EOS; h[-1] = K.TE; V.append(dict(x, rid=x['rid'] + 'e', hist=h, t_b=len(h)))
            n = len(V); print(a, 'ended inside the thinking', n)
            if n: out(f'E_{a}', V + [dict(V[i % n], rid=V[i % n]['rid'] + f'#pad{i}') for i in range(max(0, 46 - n))], a)
