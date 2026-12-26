"""mk198x.py go NAME K,K,.. | check   (host; the H3 batches K that are complete -> specs X_NAME_0..) step 1e, HL where it differs: attempts whose H3 text is longer than the token before HL's first lowering. The H3 text is forced up to there, then free: rows HL (rule LzO, cap(p)) and, in the same batch, H3 again as the control (KV 3 bit throughout), so the pair differs in the lowering only. specs X_{0..}, 20 attempts x 2 rows each. Ended texts shorter than that are the same text in HL by construction"""
import json, sys, os, glob, numpy as np, mk198 as K, mk198h as Z
def first(p): M = Z.cap(p)[2]; return next(n for n in range(1, Z.CAP) if Z.low(K.blk(p + n), M))
def exposed(ks):
    o = []
    for k in ks:
        assert os.path.exists(K.O + f'H3_{k}.jsonl.info.json'), k
        J = {x['rid']: x for x in json.load(open(K.S + f'H3_{k}.json'))['rows']}
        for r in map(json.loads, open(K.O + f'H3_{k}.jsonl')):
            f = first(len(r['prompt_ids'])); h = r['gen']
            if len(h) >= f and not (r['stopped'] and len(h) < f): o.append((J[r['rid']], h[:f - 1], f))
    return sorted(o, key=lambda t: t[0]['rid'])
if __name__ == '__main__':
    if sys.argv[1] == 'go':
        nm, ks = sys.argv[2], [int(v) for v in sys.argv[3].split(',')]; E = exposed(ks); print('batches', ks, 'attempts that reach the first lowering', len(E)); n = -(-len(E) // 20)
        for k in range(n):
            R = []
            for x, h, f in E[k::n]:
                for a, M in (('HL', Z.cap(len(x['prompt_ids']))[2]), ('HC', K.FAR)): R.append(dict(x, rid=x['rid'].replace('_H3', '_' + a), hist=h, t_b=len(h), meta=dict(x['meta'], arm=a, M=M)))
            Z.out(f'X_{nm}_{k}', R, 'HL'); print(f'X_{nm}_{k}', len(R))
    elif sys.argv[1] == 'end':      # end rule for continuations that stopped inside the thinking
        V = []
        for f in sorted(glob.glob(K.S + 'X_*.json')):
            J = {x['rid']: x for x in json.load(open(f))['rows']}
            for r in map(json.loads, open(K.O + f.split('/')[-1] + 'l')):
                h = list(r['gen']); assert r['stopped'] or len(h) == Z.CAP
                if r['stopped'] and K.TE not in h: assert h[-1] in K.EOS; h[-1] = K.TE; V.append(dict(J[r['rid']], rid=r['rid'] + 'e', hist=h, t_b=len(h)))
        n = len(V); print('ended inside the thinking', n, [x['rid'] for x in V]); Z.out('E_X', V + [dict(V[i % n], rid=V[i % n]['rid'] + f'#pad{i}') for i in range(24 - n)], 'HL') if n else None
    else:
        for f in sorted(glob.glob(K.S + 'X_*.json')):
            n = f.split('/')[-1][:-5]
            if not os.path.exists(K.O + n + '.jsonl.info.json'): print(n, 'not run yet'); continue
            J = json.load(open(f))['rows']; q = np.load(K.O + n + '.jsonl.j107.npz'); G = {r['rid']: r for r in map(json.loads, open(K.O + n + '.jsonl'))}; assert set(G) == {x['rid'] for x in J}; same = []
            for r, x in enumerate(J):
                p, M, h = len(x['prompt_ids']), x['meta']['M'], x['hist']; assert G[x['rid']]['gen'][:len(h)] == h
                for t in range(p + 1, int(q['last'][r]) + 1): w = Z.low(K.blk(t), M); assert (q['n2l'][r, :, t] == w).all() and (w == 0 or t >= p + len(h)), (x['rid'], t)
            print(n, 'forced part equal, widths PASS')
