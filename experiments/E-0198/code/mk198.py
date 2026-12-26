"""mk198.py go | check   step 1 of E-0198: the 128 texts of E-0191 t96, all tokens forced, under six KV plans (rules of E-0197/code/joint197.py)"""
import json, sys, os, numpy as np
A = next(p for p in ('/SSD/actquant_rloop/', '/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.isdir(p + 'E-0191/specs')); S = A + 'E-0198/specs/'; O = A + 'E-0198/out/'
PB, WIN, B3, B2, INF = 6997856, 8388608, 851968, 598016, 1 << 30; ARMS = ('R3', 'AS', 'PF', 'PM', 'PE', 'AL'); blk = lambda n: (n - 128) // 128 if n > 128 else 0
def plan(a, N, m): return dict(R3=('LzO', None), AS=('SPs', None), PF=('SPb', [0, m]), PM=('SPb', [(N - m) // 2, (N - m) // 2 + m]), PE=('SPb', [N - m, INF]), AL=('LzO', None))[a]
def widths(a, t, N, m, M):
    """number of 2-bit blocks when t blocks are stored, written apart from joint197.Row"""
    j, b = plan(a, N, m)
    if a == 'R3': return 0
    if a == 'AS': return t
    if b: return t - max(0, min(t, b[1]) - b[0])
    return max(0, -((M - PB - WIN - B3 * t) // (B3 - B2)))
def texts():
    o = []
    for i in (0, 1):
        for x in json.load(open(A + f'E-0191/specs/t96_{i}.json'))['rows']:
            p = len(x['prompt_ids']); L = p + x['n_end']; N = blk(L); m = round(.42 * N)
            if N >= 16 and N - m >= blk(p) and (N - m) // 2 >= blk(p): o.append((x, p, L, N, m, PB + WIN + N * B2 + m * (B3 - B2)))
    return sorted(o, key=lambda v: v[0]['rid'])
if __name__ == '__main__':
    T = texts()
    if sys.argv[1] == 'go':
        os.makedirs(S, exist_ok=True); os.makedirs(O, exist_ok=True); print('texts', len(T), {t: sum(v[0]['meta']['task'] == t for v in T) for t in ('math', 'zebra')}, 'blocks', np.percentile([v[3] for v in T], [0, 50, 100]))
        for a in ARMS:
            for k in (0, 1):
                R = []
                for x, p, L, N, m, M in T[k::2]:
                    j, b = plan(a, N, m); far = a == 'R3'; me = dict(x['meta'], arm=a, j=j, M=1 << 40 if far else M, last=L, N=N, m=m, **({'blk': b} if b else {})); R.append(dict(x, sched=[[1, ['rsr']]], meta=me))
                json.dump(dict(plan='HX1017', cmp='HX1017_u2', mode='gen', pb=PB, kv2='signed', cvt='slope', rows=R), open(S + f'{a}_{k}.json', 'w')); print(a, k, len(R))
    else:
        for a in ARMS:
            for k in (0, 1):
                f = O + f'{a}_{k}.jsonl'; q = np.load(f + '.j107.npz'); G = {r['rid']: r for r in map(json.loads, open(f))}
                for r, (x, p, L, N, m, M) in enumerate(T[k::2]):
                    g = G[x['rid']]; assert g['gen'][:len(x['hist'])] == x['hist'] and g['stat_from'] == 0
                    la = int(q['last'][r])
                    for n in range(p + 1, min(la, L) + 1):
                        t = blk(n); w = widths(a, t, N, m, M); assert q['n2l'][r, :, n].tolist() == [w] * 8 and q['ledger'][r, n] == PB + WIN + t * B3 - w * (B3 - B2), (a, x['rid'], n, q['n2l'][r, :, n].tolist(), w)
                        assert a == 'R3' or q['ledger'][r, n] <= M
                print(a, k, 'texts and widths PASS')
