"""mk198.py go | check   step 1 of E-0198 (after partner p1): texts of the exact state (KV 3 bit) on the 410 judged prompts of E-0197 (step 93 of E-0194, n93_ZERO), all tokens forced, under five KV plans with E-0197's own cap and width rules; driver E-0197/code/joint197.py"""
import json, sys, os, glob, numpy as np
A = next(p for p in ('/SSD/actquant_rloop/', '/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.isdir(p + 'E-0197/specs')); S = A + 'E-0198/specs/'; O = A + 'E-0198/out/'
PB, WIN, B3, B2, M, CAP, TE, INF, FAR = 6997856, 8388608, 851968, 598016, 60245344, 8192, 248069, 1 << 30, 1 << 40; EOS = (248046, 248044); ARMS = ('R3', 'AS', 'PF', 'PE', 'AL'); NP = 2; blk = lambda n: (n - 128) // 128 if n > 128 else 0
def spare(p): N = blk(p + CAP); return N, max(0, min(N, (M - PB - WIN - N * B2) // (B3 - B2)))
def plan(a, p): N, m = spare(p); return dict(R3=('LzO', None), AS=('SPs', None), PF=('SPb', [0, m]), PE=('SPb', [N - m, INF]), AL=('LzO', None))[a]
def widths(a, t, p, k0=0):
    """2-bit blocks when t are stored, written apart from joint197.Row"""
    N, m = spare(p)
    return dict(R3=0, AS=t, PF=t - min(t, m), PE=min(t, N - m), AL=max(0, -((M - PB - WIN - B3 * t) // (B3 - B2))))[a]
def texts():
    f = S + 'texts.json'
    if os.path.exists(f): return json.load(open(f))
    P = {x['group']: x for g in sorted(glob.glob(A + 'E-0197/specs/PF_*.json')) for x in json.load(open(g))['rows']}; assert len(P) == 410; fin, cut, ins = [], [], 0
    for g in sorted(glob.glob(A + 'E-0194/b/n93_ZERO_*.jsonl')):
        if g[-8:-6] in ('_e',) or '_d' in os.path.basename(g): continue
        for r in map(json.loads, open(g)):
            if r['group'] not in P: continue
            x = P[r['group']]; h = r['gen']; assert r['prompt_ids'] == x['prompt_ids'] and (r['stopped'] or len(h) == CAP)
            if r['stopped']: h = h[:-1] if h[-1] in EOS else h
            else: h = h[:CAP - 1]
            y = dict(group=r['group'], task=x['meta']['task'], closed=TE in h, stopped=r['stopped'], hist=h)
            if r['stopped'] and TE not in h: ins += 1
            elif r['stopped'] and len(h) >= 2048: fin.append(y)
            elif TE not in h: cut.append(y)
    print('finished from 2,048 tokens', len(fin), 'still thinking at 8,192', len(cut), 'ended inside the thinking, left out', ins); rng = np.random.default_rng(198); o = []
    for v in (fin, cut):
        assert len({y['group'] for y in v}) == len(v)
        for t in ('math', 'zebra'): w = sorted((y for y in v if y['task'] == t), key=lambda y: y['group']); o += [w[i] for i in sorted(rng.permutation(len(w))[:32])]
    json.dump(o, open(f, 'w')); return o
if __name__ == '__main__':
    os.makedirs(S, exist_ok=True); os.makedirs(O, exist_ok=True); T = texts(); P = {x['group']: x for g in glob.glob(A + 'E-0197/specs/PF_*.json') for x in json.load(open(g))['rows']}
    if sys.argv[1] == 'go':
        for t in ('math', 'zebra'):
            for s in (True, False): v = [y for y in T if y['task'] == t and y['stopped'] == s]; print(t, 'finished' if s else 'still thinking', len(v), 'tokens', np.percentile([len(y['hist']) for y in v], [0, 50, 100]), 'AL lowers in', sum(widths('AL', blk(len(P[y['group']]['prompt_ids']) + len(y['hist'])), 0) > 0 for y in v))
        for a in ARMS:
            for k in range(NP):
                R = []
                for y in T[k::NP]:
                    x = P[y['group']]; p = len(x['prompt_ids']); j, b = plan(a, p); assert a in ('R3', 'AS', 'AL') or b == (x['meta']['blk'] if a == 'PF' else b); me = {q: v for q, v in x['meta'].items() if q not in ('blk', 'L')}; me.update(arm=a, j=j, M=FAR if a == 'R3' else M, last=p + CAP, **({'blk': b} if b else {})); n = len(y['hist'])
                    R.append(dict(x, rid=y['group'] + '~' + a, hist=y['hist'], t_b=n, n_end=n + 1, after='free', sched=[[1, ['rsr']]], meta=me))
                json.dump(dict(plan='HX1017', cmp='HX1017_u2', mode='gen', pb=PB, kv2='signed', cvt='slope', rows=R), open(S + f'{a}_{k}.json', 'w')); print(a, k, len(R))
    else:
        for a in ARMS:
            for k in range(NP):
                f = O + f'{a}_{k}.jsonl'; q = np.load(f + '.j107.npz'); G = {r['group']: r for r in map(json.loads, open(f))}; led, n2l, last = q['ledger'], q['n2l'], q['last']
                for r, y in enumerate(T[k::NP]):
                    g = G[y['group']]; p = len(g['prompt_ids']); assert g['gen'][:len(y['hist'])] == y['hist'] and g['stat_from'] == 0
                    for n in range(p + 1, int(last[r]) + 1): t = blk(n); w = widths(a, t, p); assert (n2l[r, :, n] == w).all() and led[r, n] == PB + WIN + t * B3 - w * (B3 - B2) and (a == 'R3' or led[r, n] <= M), (a, y['group'], n, n2l[r, :, n].tolist(), w)
                print(a, k, 'texts, widths and ledger PASS')
