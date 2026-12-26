"""mk139.py go | smoke | ledger | scheck | same | check CF|CG   (host or container): step 139 (b), arm CF = rule LzP of joint139.py: 3 bit, when full the oldest block with index >= m to signed 2 bit, m = the item's own m of PF.
go: E-0191/specs/bdCF_{00..06} (seeds of PF) and bdCG_{00..06} (seeds of QF): PF's / QF's rows, order, batches; only rid, meta.arm and meta.j differ. Refuses if an item does not fit
smoke: sCF (6 rows, 1,200 tokens: 0 LzP unreachable cap, 1 LzP small cap m = 7, 2 LzP m = 0 same cap, 3 LzO same cap, 4 SPb [0, 7], 5 = 1), sCFb (twins on joint197.py), sCFc (3,300 tokens forced + 100: LzP and SPb with m = 2, inside the prompt's 4 blocks, and m = 15; LzO), sCFd (twins on joint197.py)
ledger: CPU check of the budgets of all 2 x 410 rows   scheck, same: smoke verdicts   check: driver's record of finished parts against sim()
sim = the rule as a closed formula of the cached tokens, written apart from joint139.Row"""
import json, os, sys, collections
A = next(p for p in ('/data-store1/leesangjun/SSD/SJ/actquant_rloop/', '/SSD/actquant_rloop/') if os.path.exists(p + 'E-0194/b')); R = A + 'E-0191/specs/'; E = A + 'E-0194/b/'; S7 = A + 'E-0197/specs/'
CAP, M, PB, WIN, B3, B2, FAR, INF = 8192, 60245344, 6997856, 8388608, 851968, 598016, 1 << 40, 1 << 30; blk = lambda n: max(0, (n - 128) // 128); ceil = lambda a, b: -(-a // b)
rd = lambda f: json.load(open(f)); TW = dict(CF=('PF', 'AL'), CG=('QF', 'QL')); HEAD = dict(plan='HX1017', cmp='HX1017_u2', mode='gen', pb=PB, kv2='signed', cvt='slope')
def spare(p, n=CAP, M=M): N = blk(p + n); return N, max(0, min(N, (M - PB - WIN - N * B2) // (B3 - B2)))      # PF's rule (mk197.py)
def sim(j, p, end, M, b=None, pb=PB):
    """{n: (first 2-bit block, last + 1, bytes)} for n = p + 1 .. end cached tokens ((0, 0) = none), None where nothing fits"""
    o = {}; k = 0
    for n in range(p + 1, end + 1):
        t = blk(n)
        if j == 'SPb': assert b[0] == 0; lo, k = b[1], max(0, t - b[1])
        elif j in ('LzO', 'LzP'):
            lo = b[1] if j == 'LzP' else 0
            if t > blk(p): k = max(k, ceil(pb + WIN + B3 * t - M, B3 - B2), 0)
        else: raise ValueError(j)
        y = pb + WIN + B3 * t - (B3 - B2) * k; o[n] = (*((lo, lo + k) if k else (0, 0)), y) if (not k or lo + k <= t) and y <= M else None
    return o
simx = lambda x, end: sim(x['meta']['j'], len(x['prompt_ids']), end, x['meta']['M'], x['meta'].get('blk'))
def check(q, rows, pb=PB):
    o = []
    for r, x in enumerate(rows):
        m = x['meta']; p = len(x['prompt_ids']); la = int(q['last'][r]); F = simx(x, la); assert la > p and None not in F.values(), (x['rid'], 'does not fit')
        for n in range(p + 1, la + 1):
            f = F[n]; g = (*q['rg'][r, :, n].tolist(), int(q['ledger'][r, n])); assert g == f and f[2] <= m['M'] and q['n2l'][r, :, n].tolist() == [f[1] - f[0]] * 8, (x['rid'], n, g, f)
        o.append(f"{x['rid']}: {m['j']} blk {m.get('blk')}, prompt {p}, {la - p} tokens, first 2-bit block at {next((n for n in F if F[n][1]), -1)}, 2-bit blocks at the end [{F[la][0]}, {F[la][1]}) of {blk(la)}, largest ledger {max(v[2] for v in F.values())} of {m['M']}")
    return '\n  '.join(['ledger, number and range of the 2-bit blocks equal the formula at every token'] + o)
def out(n, rows): json.dump(dict(HEAD, rows=rows), open(R + n + '.json', 'w')); print(n, len(rows), 'rows')
def go():
    I = {}
    for a, (f, l) in TW.items():
        I[a] = []
        for k in range(7):
            d = rd(S7 + f'{f}_{k:02d}.json'); L = rd(R + f'bd15AL_{k:02d}.json' if l == 'AL' else S7 + f'{l}_{k:02d}.json'); assert {q: v for q, v in d.items() if q != 'rows'} == HEAD == {q: v for q, v in L.items() if q != 'rows'}; o = []
            assert [(x['group'], x['seed'], x['prompt_ids'], x['n_end']) for x in d['rows']] == [(x['group'], x['seed'], x['prompt_ids'], x['n_end']) for x in L['rows']], 'PF and AL: other rows'
            for x in d['rows']:
                p, m = len(x['prompt_ids']), x['meta']; assert m['j'] == 'SPb' and m['M'] == M and x['n_end'] == CAP and m['blk'] == [0, spare(p)[1]] and not x['hist']; y = dict(x, rid=x['group'] + '_' + a, meta=dict(m, arm=a, j='LzP')); assert None not in simx(y, p + CAP).values(), (y['rid'], 'does not fit'); o.append(y)
            I[a] += o; out(f'bd{a}_{k:02d}', o)
        assert len(I[a]) == 410 == len({x['group'] for x in I[a]})
    c, g = I['CF'], I['CG']; assert [(x['group'], x['prompt_ids'], x['meta']['blk']) for x in c] == [(x['group'], x['prompt_ids'], x['meta']['blk']) for x in g] and all(v['seed'] == u['seed'] + 1000003 for u, v in zip(c, g)); print('same 410 items, order and m in CF, CG, PF, QF, AL, QL; seeds of CG = CF + 1,000,003')
SM = dict(sCF='sCFb', sCFc='sCFd')
def smoke():
    s = rd(S7 + 's197.json')['rows']; H = s[3]['hist']; p = len(s[0]['prompt_ids']); b0 = blk(p); assert len(H) == 3300 and (p, b0) == (664, 4)
    def cap(n, m): N = blk(p + n - 1); return PB + WIN + N * B2 + m * (B3 - B2) + 100000
    def g(i, j, m, c, n, h=()): z = {k: v for k, v in s[0]['meta'].items() if k not in ('L', 'blk')}; z.update(arm='s' + j, j=j, M=c, last=p + n, **({} if m is None else {'blk': [0, m]})); x = dict(s[0], rid=f'{i}_{j}{"" if m is None else m}', hist=list(h), t_b=max(1, len(h)), n_end=n, meta=z); assert None not in simx(x, p + n - 1).values(), x['rid']; return x
    c, n = cap(1200, 7), 1200; out('sCF', [g(0, 'LzP', 7, FAR, n), g(1, 'LzP', 7, c, n), g(2, 'LzP', 0, c, n), g(3, 'LzO', None, c, n), g(4, 'SPb', 7, c, n), g(5, 'LzP', 7, c, n)])
    out('sCFb', [g(0, 'LzO', None, FAR, n), g(1, 'LzO', None, c, n), g(2, 'SPb', 7, c, n), g(3, 'LzO', None, FAR, n), g(4, 'LzO', None, c, n), g(5, 'SPb', 7, c, n)])
    c2, c15, n = cap(3400, 2), cap(3400, 15), 3400; out('sCFc', [g(0, 'LzP', 2, c2, n, H), g(1, 'SPb', 2, c2, n, H), g(2, 'LzP', 15, c15, n, H), g(3, 'SPb', 15, c15, n, H), g(4, 'LzP', 2, c2, n, H), g(5, 'LzO', None, c2, n, H)])
    out('sCFd', [g(0, 'LzO', None, c2, n, H), g(1, 'SPb', 2, c2, n, H), g(2, 'SPb', 15, c15, n, H), g(3, 'LzO', None, c15, n, H), g(4, 'LzO', None, c2, n, H), g(5, 'LzO', None, FAR, n, H)])
def pairs(c, f, la):
    """CF against PF on the same tokens, cached up to la: never narrower, and the widths at the end -> (narrower tokens, equal at the end)"""
    w = lambda v, t: [2 if v[0] <= q < v[1] else 3 for q in range(t)]; C, F = simx(c, la), simx(f, la); bad = [n for n in C if any(x < y for x, y in zip(w(C[n], blk(n)), w(F[n], blk(n))))]; return bad, w(C[la], blk(la)) == w(F[la], blk(la))
def scheck():
    import numpy as np
    bad = 0
    for n in SM:
        try: print(n, check(np.load(E + n + '.jsonl.j107.npz'), rd(R + n + '.json')['rows']), '\n  PASS')
        except AssertionError as e: print(n, 'against the formula FAIL', e); bad = 1
    return bad
def same():
    import numpy as np
    n0 = [*SM, *SM.values()]; X = {n: rd(R + n + '.json')['rows'] for n in n0}; T = {n: {r['rid']: r for r in map(json.loads, open(E + n + '.jsonl'))} for n in n0}; T = {n: [T[n][x['rid']] for x in X[n]] for n in n0}; bad = 0; Z = {n: np.load(E + n + '.jsonl.j107.npz') for n in SM}
    def say(t, ok): nonlocal bad; bad += not ok; print(t, 'PASS' if ok else 'FAIL')
    def whole(t, a, b): x, y = T[a[0]][a[1]], T[b[0]][b[1]]; d = sum(u != v for u, v in zip(x['st'], y['st'])); say(f"{t}: {a[0]} row {a[1]}, {b[0]} row {b[1]}: tokens equal {x['gen'] == y['gen']} ({len(x['gen'])}), steps with other log-probabilities {d} of {len(x['st'])}", x['gen'] == y['gen'] and len(x['st']) == len(y['st']) > 0 and d == 0)
    whole('LzP, unreachable cap = 3 bit throughout (LzO on joint197.py)', ('sCF', 0), ('sCFb', 0)); whole('LzP m = 0 = LzO, small cap', ('sCF', 2), ('sCF', 3)); whole('LzP again', ('sCF', 1), ('sCF', 5)); whole('LzP again, long', ('sCFc', 0), ('sCFc', 4))
    whole('LzO unchanged', ('sCF', 3), ('sCFb', 1)); whole('SPb unchanged', ('sCF', 4), ('sCFb', 2)); whole('LzO unchanged, long', ('sCFc', 5), ('sCFd', 0)); whole('SPb unchanged, m = 2', ('sCFc', 1), ('sCFd', 1)); whole('SPb unchanged, m = 15', ('sCFc', 3), ('sCFd', 2))
    for (a, i), (b, k), t in ((('sCF', 1), ('sCF', 0), '3 bit'), (('sCF', 1), ('sCF', 3), 'LzO'), (('sCFc', 0), ('sCFc', 5), 'LzO'), (('sCFc', 2), ('sCFd', 5), '3 bit')):      # step t reads p + t cached tokens; the record starts at len(gen) - len(st)
        x, y = T[a][i], T[b][k]; p = len(x['prompt_ids']); f = int(Z[a]['first'][i]) - p; o = len(x['gen']) - len(x['st']); d = next((q + o for q, (u, v) in enumerate(zip(x['st'], y['st'])) if u != v), None); say(f'{a} row {i} = {t} ({b} row {k}) before the first lowering (after {f} tokens), other after it: first other step {d}', f > 0 and d is not None and d >= f)
    full = 0
    for a, i, k in (('sCF', 1, 4), ('sCFc', 0, 1), ('sCFc', 2, 3)):      # the driver's own records, CF row against its static twin
        q = Z[a]; x, y = X[a][i], X[a][k]; p = len(x['prompt_ids']); la = min(int(q['last'][i]), int(q['last'][k])); w = lambda r, n: [2 if q['rg'][r, 0, n] <= b < q['rg'][r, 1, n] else 3 for b in range(blk(n))]
        say(f'{a} row {i}: no block narrower than in row {k} at any token', all(u >= v for n in range(p + 1, la + 1) for u, v in zip(w(i, n), w(k, n)))); f = blk(la) == blk(p + x['n_end'] - 1); full += f; say(f'{a} row {i}: cap filled {f}; widths at the end equal row {k}: {w(i, la) == w(k, la)}', not f or w(i, la) == w(k, la))
    say(f'texts that filled the cap: {full} of 3', full > 0); return bad
def ledger():
    ends = collections.Counter(); U = []; first = set(); D = []; O = []; le = collections.Counter(); nar = 0
    for a, (f, _) in TW.items():
        for k in range(7):
            for x, y in zip(rd(R + f'bd{a}_{k:02d}.json')['rows'], rd(S7 + f'{f}_{k:02d}.json')['rows']):
                p = len(x['prompt_ids']); m = x['meta']['blk'][1]; assert (x['group'], x['seed'], x['prompt_ids']) == (y['group'], y['seed'], y['prompt_ids']); F = simx(x, p + CAP); assert None not in F.values() and max(v[2] for v in F.values()) <= M; U.append(max(v[2] for v in F.values())); fl = next(n for n in F if F[n][1]); first.add(fl); D.append(fl - p)
                im = sum(F[n][1] == blk(n) and F[n - 1][1] < F[n][1] for n in F if n > p + 1); O.append(im)      # a block that is lowered the moment it is written: coded from the exact values, as in PF
                for e in (p + CAP, p + CAP - 1): bad, eq = pairs(x, y, e); ends[e - p, eq] += 1; nar += len(bad)
                if not eq: v, w = F[p + CAP - 1], simx(y, p + CAP - 1)[p + CAP - 1]; le[p % 128, w[1] - v[1]] += 1
                pf = simx(y, p + CAP); assert pf[p + CAP][2] == F[p + CAP][2]
    q = lambda v: (min(v), sorted(v)[len(v) // 2], max(v)); print('rows', len(U), '| CF bytes <= cap at every token PASS; largest ledger', max(U), 'of', M); print('tokens at which a block of CF is narrower than in PF:', nar); print('widths at the end equal PF: (generated tokens cached, equal): rows', dict(ends)); print('not equal at 8,191 (the last token is never cached): {(prompt length mod 128, blocks still 3 bit in CF): rows}', dict(le))
    print('first lowering at cached tokens', first, '= after generated tokens min median max', q(D)); print('blocks of a row lowered as they are written (single rounding), min median max', q(O)); return nar > 0 or any(not e and n == CAP for n, e in ends)
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'check':
        import numpy as np
        for a in sys.argv[2:]:
            for k in range(7): n = f'd{a}_{k:02d}'; check({u: v for u, v in np.load(E + n + '.jsonl.j107.npz').items()}, rd(R + f'b{n}.json')['rows']); print(n, 'ledger and 2-bit blocks equal the formula at every token PASS')
    else: assert c in ('go', 'smoke', 'ledger', 'scheck', 'same'), __doc__; sys.exit(1 if globals()[c]() else 0)
