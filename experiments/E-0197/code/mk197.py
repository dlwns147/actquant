"""mk197.py go|force|check ARM.. | smoke | prefix | scheck | same    (inside the container, or on the host for go / smoke)
Static rivals BY BLOCK for step 115 of E-0194: same 410 items, seeds, order, batches, state plan, constants, signed 2-bit code and cap (60,245,344 B by ledger); only the rule SPb of joint197.py differs.
 m = spare blocks: the largest number of blocks at 3 bit that fits at prompt + 8,192 cached tokens, N = blocks there
 PF  blocks 0 .. m-1 at 3 bit (the prompt first, then own tokens), all later ones signed 2 bit
 PE  the last m of the N blocks at 3 bit, all before signed 2 bit = AL's final widths block by block from the start (AL = lowered when full); only the time of the lowering differs from AL
specs ARM_{00..06} (natural), e35_ARM_i (ended inside the thinking), f_ARM_i (enforced end at 7,392) in E-0197/specs; outputs E-0197/out"""
import json, sys, os, glob, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(os.path.join(HERE, '..', '..', 'E-0194', 'code'))
import mk115b as B
Q, CAP, T0, TE, X, M, WIN, blk, NR = B.Q, B.CAP, B.T0, B.TE, B.X, B.M, B.WIN, B.blk, B.NR; B3, B2, PB = 851968, 598016, 6997856; INF = 1 << 30
assert (CAP, T0, M, WIN) == (8192, 7392, 60245344, 8388608); R = Q.A + 'E-0197/specs/'; E = Q.A + 'E-0197/out/'; ARMS = ('PF', 'PE', 'AL', 'QF', 'QL', 'HP')      # QF, QL = PF, AL with the second sampling seed (seed + 1,000,003, as E-0194 step 113c)
rd = lambda n: json.load(open(R + n + '.json')); old = lambda n: json.load(open(B.R + n + '.json'))
def spare(p, n=CAP, m=M): N = blk(p + n); return N, max(0, min(N, (m - PB - WIN - N * B2) // (B3 - B2)))
def place(a, p):
    N, m = spare(p); assert N - m >= blk(p); return [0, m] if a[1] == 'F' else [N - m, INF]
def sim(j, pb, p, end, m, b=None):
    """{n: (signed blocks, bytes)}, closed formula written apart from joint197.Row"""
    if j != 'SPb': return {n: v and (v[1], v[2]) for n, v in B.sim(j, pb, p, end, m).items()}
    o = {}
    for n in range(p + 1, end + 1): t = blk(n); h = max(0, min(t, b[1]) - b[0]); y = pb + WIN + t * B2 + h * (B3 - B2); o[n] = (t - h, y) if y <= m else None
    return o
def check(q, rows, pb=PB):
    o = []
    for r, x in enumerate(rows):
        m = x['meta']; p = len(x['prompt_ids']); la = int(q['last'][r]); F = sim(m['j'], pb, p, la, m['M'], m.get('blk')); assert la > p and None not in F.values(), (x['rid'], 'does not fit')
        for n in range(p + 1, la + 1): assert q['ledger'][r, n] == F[n][1] <= m['M'] and q['n2l'][r, :, n].tolist() == [F[n][0]] * 8, (x['rid'], n, int(q['ledger'][r, n]), q['n2l'][r, :, n].tolist(), F[n])
        o.append(f"{x['rid']}: 3-bit blocks {m.get('blk')}, prompt {p}, {la - p} tokens, signed blocks at the end {F[la][0]} of {blk(la)}, largest ledger {max(v[1] for v in F.values())} of {m['M']}")
    return '\n  '.join(['ledger and signed blocks equal the formula at every token'] + o)
def out(n, rows): json.dump(dict(plan='HX1017', cmp='HX1017_u2', mode='gen', pb=PB, kv2='signed', cvt='slope', rows=rows), open(R + n + '.json', 'w')); print(n, len(rows), 'rows')
def parts(a): return [f'{a}_{k:02d}' for k in range(4 if a == 'HP' else 7)]
def nat(a):
    for n in parts(a):
        f = E + n + '.jsonl'; open(f + '.info.json'); S = {x['group']: x for x in rd(n)['rows']}; G = {r['group']: r for r in Q.slim(f)}; assert set(G) == set(S), n
        for g in S: yield S[g], G[g]
def smoke():
    s = old('s115c')['rows']; p = len(s[0]['prompt_ids']); F = Q.FAR; b0 = blk(p); H = s[3]['hist']; assert len(H) == 3300 and b0 >= 3; print('text', s[0]['group'], 'prompt', p, 'blocks', b0, 'its spare by the rule (N, m)', spare(p))
    def g(i, j, b, n, h=()): m = {k: v for k, v in s[0]['meta'].items() if k not in ('L', 'blk')}; m.update(arm='s' + j, j=j, M=F, last=p + n, **({'blk': b} if b else {})); return dict(s[0], rid=f'{i}_{j}', hist=list(h), t_b=max(1, len(h)), n_end=n, meta=m)
    out('s197', [g(0, 'SPb', [0, 0], 1200), g(1, 'SPb', [0, INF], 1200), g(2, 'SPb', [0, 3], 1200), g(3, 'SPb', [b0 + 3, INF], 3400, H), g(4, 'SPs', None, 1200), g(5, 'LzO', None, 1200)])
def smokeb():
    """partner p5's arm: the prompt's own attention apart from the stored widths. Rows: 0 PE's kind of storage, prompt read with 3 blocks at 3 bit; 1 the same with none = 2 the plain rule; 3 stored prefix 3 and read 3 = 4 the plain prefix rule; 5 = 0 again"""
    s = rd('s197')['rows']; g = lambda i, b, pre: dict(s[0], rid=f'{i}_b', meta=dict(s[0]['meta'], j='SPb', blk=b, **({} if pre is None else {'pre': pre}))); L = [blk(len(s[0]['prompt_ids'])) + 3, INF]
    out('s197b', [g(0, L, 3), g(1, L, 0), g(2, L, None), g(3, [0, 3], 3), g(4, [0, 3], None), g(5, L, 3)])
def sameb():
    a = [json.loads(l) for l in open(E + 's197b.jsonl')]; e = lambda i, k: a[i]['gen'] == a[k]['gen'] and a[i]['st'] == a[k]['st']; print(check(np.load(E + 's197b.jsonl.j107.npz'), rd('s197b')['rows']))
    old_ = {r['rid']: r for r in map(json.loads, open(E + 's197.jsonl'))}['2_SPb']; n = min(len(old_['st']), len(a[4]['st'])); T = [('read at 0 blocks = plain rule', e(1, 2)), ('stored and read 3 = plain prefix', e(3, 4)), ('repeat', e(0, 5)), ('read at 3 differs from read at 0', not e(0, 1)), ('read at 3 differs from stored 3', not e(0, 3)), ('plain prefix = joint197.py of the first smoke', a[4]['st'][:n] == old_['st'][:n])]
    [print(t, 'PASS' if v else 'FAIL') for t, v in T]; return sum(not v for _, v in T)
def goh():
    """HP: 210 puzzles, stored as PE, the prompt's own attention as PF"""
    P = [x for n in parts('PE') for x in rd(n)['rows'] if x['meta']['task'] == 'zebra']; F = {x['group']: x['meta']['blk'][1] for n in parts('PF') for x in rd(n)['rows']}; assert len(P) == 210
    P = [dict(x, rid=x['group'] + '_HP', meta=dict(x['meta'], arm='HP', pre=F[x['group']])) for x in P]; [out(n, P[k::4]) for k, n in enumerate(parts('HP'))]
def prefix():
    S = rd('s197')['rows']; r = {x['rid']: x for x in Q.slim(E + 's197.jsonl')}; o = []
    for i in (2, 3): h = r[S[i]['rid']]['gen']; n = min(1000, len(h) - 100) if i == 2 else min(3350, len(h) - 20); assert n > 300; o.append(dict(S[i], rid=S[i]['rid'] + '_f', hist=h[:n], t_b=n))
    out('s197f', [dict(o[i % 2], rid=o[i % 2]['rid'] + str(i)) for i in range(6)])
def same():
    G = lambda n: {r['rid']: r for r in map(json.loads, open(E + n + '.jsonl'))}; I = lambda n: [x['rid'] for x in rd(n)['rows']]; a, f = ([G(n)[k] for k in I(n)] for n in ('s197', 's197f')); bad = 0
    def whole(s, x, y):
        nonlocal bad
        n = sum(u != v for u, v in zip(x['st'], y['st'])); ok = x['gen'] == y['gen'] and len(x['st']) == len(y['st']) and n == 0; bad += not ok; print(f'{s}: tokens equal {x["gen"] == y["gen"]} ({len(x["gen"])}), steps with other log-probabilities {n} of {len(x["st"])}', 'PASS' if ok else 'FAIL')
    whole('no 3-bit block = SPs', a[0], a[4]); whole('all blocks 3 bit = 3 bit everywhere (LzO, unreachable cap)', a[1], a[5])
    for k in (4, 5): d = [t for t, (u, v) in enumerate(zip(a[2]['st'], a[k]['st'])) if u != v]; bad += not d; print(f'prefix of 3 blocks against row {k}: other in {len(d)} steps, first {d[:1]}', 'PASS' if d else 'FAIL')
    for y in f[:2]: whole(y['rid'] + ', prefix forced = free run', y, next(x for x in a if y['rid'].startswith(x['rid'] + '_f')))
    return bad
if __name__ == '__main__':
    cmd, arms = sys.argv[1], sys.argv[2:]; os.makedirs(R, exist_ok=True); os.makedirs(E + 'results', exist_ok=True)
    if cmd in ('smoke', 'prefix', 'same', 'smokeb', 'sameb', 'goh'): sys.exit(1 if globals()[cmd]() else 0)
    if cmd == 'scheck': [print(n, check(np.load(E + n + '.jsonl.j107.npz'), rd(n)['rows']), 'PASS') for n in ('s197', 's197f')]; sys.exit()
    assert set(arms) <= set(ARMS) and arms, __doc__
    for a in arms:
        if cmd == 'go':
            assert a != 'AL'
            P = [old(n) for n in B.parts('AS')]; assert len(P) == 7 and sum(len(d['rows']) for d in P) == 410; U = []; V = []
            for k, d in enumerate(P):
                assert (d['plan'], d['cmp'], d['pb'], d['cvt']) == ('HX1017', 'HX1017_u2', PB, 'slope'); o = []
                for x in d['rows']:
                    p = len(x['prompt_ids']); b = place(a, p); N, m = spare(p); F = sim('SPb', PB, p, p + CAP, M, b); assert x['meta']['M'] == M and x['n_end'] == CAP and None not in F.values(); U.append(max(v[1] for v in F.values())); V.append((x['meta']['task'], p, blk(p), m))
                    assert F[p + CAP][0] == N - m == B.sim('LzO', PB, p, p + CAP, M)[p + CAP][1]      # AL's own number of 2-bit blocks at the last token
                    m_ = {k_: v for k_, v in x['meta'].items() if k_ != 'L'}; m_.update(dict(arm=a, j='LzO') if a == 'QL' else dict(arm=a, j='SPb', blk=b)); o.append(dict(x, rid=x['group'] + '_' + a, seed=x['seed'] + 1000003 * (a[0] == 'Q'), meta=m_))
                out(f'{a}_{k:02d}', o)
            for t in ('math', 'zebra'): v = np.array([y[1:] for y in V if y[0] == t]); print(a, t, len(v), 'prompt tokens / its blocks / spare blocks m, min median max:', *[(int(c.min()), int(np.median(c)), int(c.max())) for c in v.T], '| whole prompt inside m: %d' % (v[:, 2] <= v[:, 1] + 0).sum() if 0 else '| whole prompt inside m: %d' % (v[:, 1] <= v[:, 2]).sum())
            print(a, 'largest ledger', max(U), 'of', M, 'unused median', M - sorted(U)[len(U) // 2])
        elif cmd == 'check':
            for n in (parts(a) if a != 'AL' else []) + sorted(os.path.basename(f)[:-5] for f in glob.glob(R + f'e35_{a}_[0-9]*.json') + glob.glob(R + f'f_{a}_[0-9]*.json')):
                f = E + n + '.jsonl.j107.npz'
                if n[:2] != a and not os.path.exists(f): print(n, 'not run yet'); continue
                check({k: v for k, v in np.load(f).items()}, rd(n)['rows']); print(n, 'ledger PASS')
        elif cmd == 'force':      # on the host, after all natural parts; partner p1: a replay keeps the batch size (padded with copies) and the kind of card of its own natural run; AL's forced answers are built again the same way from its natural texts on file
            from tokenizers import Tokenizer
            T = Tokenizer.from_file(Q.A + 'models/q35_4b_w4awqclipstd_bf16/tokenizer.json'); tail = lambda m: [TE] + T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "' + m['gold']['header'][1] + '": "', add_special_tokens=False).ids; G = collections.defaultdict(list); V = collections.defaultdict(list); nz = 0
            for k in range(len(parts(a))):
                f = (B.E + f'd15AL_{k:02d}' if a == 'AL' else E + f'{a}_{k:02d}') + '.jsonl'; J = {x['group']: x for x in (old(f'bd15AL_{k:02d}') if a == 'AL' else rd(f'{a}_{k:02d}'))['rows']}; card = (json.load(open(f + '.info.json'))['gpu'], len(J)); seen = 0
                for r in Q.slim(f):
                    x = json.loads(json.dumps(J[r['group']])); h = list(r['gen']); seen += 1; assert r['seed'] == x['seed'] and (r['stopped'] or len(h) == CAP); x['meta'].update(src=os.path.relpath(f, Q.A), arm85=a); src = r['group']
                    if r['stopped'] and TE not in h and a != 'AL': assert h[-1] in (248046, 248044); h[-1] = TE; V[card].append(dict(x, rid=src + '_' + a + 'e', hist=h, t_b=len(h), after='free', meta=dict(x['meta'], t0=len(h) - 1)))
                    if len(r['gen']) <= T0 or TE in r['gen'][:T0]: continue
                    z = x['meta']['task'] == 'zebra'; h = r['gen'][:T0] + (tail(x['meta']) if z else X); nz += 1; G[card].append(dict(x, rid=src + '@' + a, hist=h, t_b=len(h), n_end=T0 + 800 if z else len(h) + 64, after='free', meta=dict(x['meta'], t0=T0)))
                assert seen == len(J)
            if a == 'AL': L = {x['group']: (x['hist'], x['n_end']) for f in glob.glob(B.R + 'd115_AL_[0-9]*.json') for x in json.load(open(f))['rows']}; M_ = {x['group']: (x['hist'], x['n_end']) for v in G.values() for x in v}; assert L == M_, 'not the texts of step 115'; print('AL: the same', len(L), 'forced texts as in step 115')
            for nm, D in (('e35', V), ('f', G)):
                c = 0
                for (gpu, mf), v in sorted(D.items()):
                    for i in range(k := -(-len(v) // mf)): w = v[i::k]; w = w + [dict(w[q % len(w)], rid=w[q % len(w)]['rid'] + f'#pad{q}') for q in range(mf - len(w))]; print('SET', 'L40S' if 'L40S' in gpu else 'RTX6000ADA' if '6000 Ada' in gpu else gpu, end=' '); out(f'{nm}_{a}_{c}', w); c += 1
            print(a, 'forced', nz, 'ended inside the thinking', sum(map(len, V.values())))
