"""chk198x.py: the 'check' of mk198x.py with each array unpacked once (the original unpacks the file again at every token)"""
import json, os, glob, numpy as np, mk198 as K, mk198h as Z
for f in sorted(glob.glob(K.S + 'X_*.json')):
    n = f.split('/')[-1][:-5]
    if not os.path.exists(K.O + n + '.jsonl.info.json'): print(n, 'not run'); continue
    J = json.load(open(f))['rows']; q = np.load(K.O + n + '.jsonl.j107.npz'); W, L = q['n2l'], q['last']
    G = {r['rid']: r for r in map(json.loads, open(K.O + n + '.jsonl'))}; assert set(G) == {x['rid'] for x in J}
    bf = bw = nt = 0
    for r, x in enumerate(J):
        p, M, h = len(x['prompt_ids']), x['meta']['M'], x['hist']; bf += G[x['rid']]['gen'][:len(h)] != h
        for t in range(p + 1, int(L[r]) + 1):
            w = Z.low(K.blk(t), M); nt += 1; bw += not ((W[r, :, t] == w).all() and (w == 0 or t >= p + len(h)))
    print(n, 'rows', len(J), 'forced part differs', bf, 'tokens', nt, 'wrong widths', bw, flush=True)
