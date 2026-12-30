"""mk317e.py (host, numpy; step 317 e): specs of a WRITE PERIOD A STATE HEAD (table 'v': [[width, slots, heads]], slots in 0 1 3 8), order = sched317.solve on --price (../pair_price.npz: d [768, 5, 4], kv [64, 2]).
A spec on file is never written over: names must not exist, files are opened 'x'; --dry writes nothing.
 smoke            s317e / s317ev: the group of q179c50V_fG1 with the shortest prompt, 1,100 new tokens, rows E, R, X, F, G, U as mk300e.py's smoke and one more: s317e Q = G's steps with slot counts (hand made: slots only at the prompt's
                  end and between, slots up at width steps), s317ev H = a copy of G (the present path). Needs no price file
 replay           q179c50V_fQ1..8: rows E, R, G of q179c50V_fE1..8 unchanged, and after every G row a row Q at the same planning cap (sched179.cap(.5, class, p) - 3,840) with this order; also ../info317e.json
 f G_SPEC ..      free generation from G specs (mk300f.make's, names ending in G): the same rows at the same cap with this order; new letter Q (P if a Q name is taken)
Before a Q row is solved, the same solver with the period held at 9 and G's own prices must give G's own table, step for step.
sched317's pair hull may move a head up (more slots at the same width, or more bits) while its partner goes down. The engine has no such step: by default the maker stops at the first one and writes nothing.
 --legal          the same solve() with the hull held, from where each head stands, to fewer bits (any slots) or the same bits with no more slots. NOT sched317's order: meta.by says so. With the period held at 9 it changes nothing"""
import argparse, hashlib, inspect, json, os, numpy as np, sched179 as S, sched317 as S7, mk179 as K9, mk300f as F, verify207 as V, verify317 as V7
from verify179 import grid

HERE = os.path.dirname(os.path.abspath(__file__))
K0 = [8] * 768
PS = (1, 2, 4, 9)
CNT = 3840      # the fill rule's counters a row, as mk300g / mk300f
N = 1100
path = lambda nm: f'{K9.SP}/{nm}.json'
load = lambda nm: json.load(open(path(nm)))


def q_prices(f):
    z = np.load(f)
    d, kv = np.asarray(z['d'], float), np.asarray(z['kv'], float)
    assert d.shape == (768, 5, 4) and kv.shape == (64, 2) and np.isfinite(d).all() and np.isfinite(kv).all(), ('not a pair price table', f, d.shape, kv.shape)
    assert not d[:, 4, 3].any() and ('periods' not in z or z['periods'].tolist() == list(PS)), ('the zero is (8 bit, P 9), periods 1 2 4 9', f)
    return d, kv, hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]


def legal():
    """sched317.hull (its text, patched in memory) with the moves of each head held to the engine's; solve() is sched317's"""
    src = inspect.getsource(S7.hull)
    a = 'g=np.where(f>0,(D-D[c])/np.maximum(f,1),np.inf)'
    assert src.count(a) == 1, ('sched317.hull has changed', a)
    i = np.arange(20)
    S7.MOVE = (i[None] // 4 < i[:, None] // 4) | ((i[None] // 4 == i[:, None] // 4) & (i[None] % 4 <= i[:, None] % 4))      # [from, to], node = 4 width + period
    exec(src.replace(a, 'g=np.where((f>0)&MOVE[A[c[0]],A][:,None]&MOVE[Bn[c[1]],Bn][None],(D-D[c])/np.maximum(f,1),np.inf)'), S7.__dict__)


def table(E, last):
    """events of sched317.solve -> the table: the steps of a token together, up to token last"""
    dd = {}
    for n, k, i, v in E:
        if n <= last:
            dd.setdefault(int(n), {'s': {}, 'k': {}})[k][int(i)] = v
    cur = [(8, 8)] * 768
    T = []
    for n in sorted(dd):
        d, x, new = dd[n], {}, {}
        for h, (wi, pi) in sorted(d['s'].items()):
            to = (int(S.W[int(wi)]), PS[int(pi)] - 1)
            if to == cur[h]:
                continue
            if not (to[0] < cur[h][0] or to[0] == cur[h][0] and to[1] < cur[h][1]):
                raise SystemExit(f'the solver makes a step the engine does not have: token {n}, head {h}, (width, slots) {cur[h]} -> {to}. Nothing written (--legal: see the top)')
            new.setdefault(to, []).append(h)
            cur[h] = to
        if new:
            x['v'] = [[w, s, sorted(new[w, s])] for w in (8, 6, 4, 3, 2) for s in (8, 3, 1, 0) if (w, s) in new]
        if d['k']:
            x['l'] = [['KV'[u // 32], u % 32 // 4, u % 4, int(w)] for u, w in sorted(d['k'].items())]
        if x:
            T.append([n, x])
    return T


def with_k(t, last):
    """mk300g: a table without a KV cut gets one at the last block"""
    if not any('l' in e for _, e in t):
        T = dict((n, e) for n, e in t)
        T.setdefault(last, {})['l'] = [['K', 0, 0, 3]]
        t = [[n, T[n]] for n in sorted(T)]
    return t


class Orders:
    def __init__(s, price, held=False):
        held and legal()
        s.how = 'sched317 held to the engine\'s steps' if held else 'sched317'
        s.menu = S.menu(os.path.join(HERE, 'cells_all.npz'), [])
        s.d, s.kv, s.sha = q_prices(price)
        s.name = os.path.basename(price)
        s.dc, _, s.shac = q_prices(os.path.join(HERE, '..', 'pair_priceC.npz'))
        s.done = {}

    def solve(s, key, M, p, T, d, kv, ps):
        if (key, M, p, T) not in s.done:
            E, e = S7.solve(M, p, T, d, kv, s.menu, ps)
            S7.ledger(E, p, e, M)
            s.done[key, M, p, T] = (E, e)
        return s.done[key, M, p, T]

    def fixed8(s, M, p, T, st, kv, sha):
        return s.solve(('G', sha), M, p, T, np.repeat(st[:, :, None], 4, 2), kv, (3,))

    def new(s, M, p, T):
        return s.solve(('Q', s.sha), M, p, T, s.d, s.kv, (1, 2, 3))      # at least one slot (period 1 not valid, sched317.txt)

    def common(s, M, p, T):
        """arm C: one period ratio a width for all heads (pair_priceC.npz = C2 of mk317c2.py), the same search"""
        return s.solve(('C', s.shac), M, p, T, s.dc, s.kv, (1, 2, 3))

    def swap(s, M, p, T):
        """arm S: 3 bit + 3 slots in the place of 2 bit + 8 slots at every head, one rule, the same search and prices"""
        S7.SWAP = S7.SWAPS
        try: return s.solve(('S', s.sha), M, p, T, s.d, s.kv, (2, 3))
        finally: S7.SWAP = None


def check(t, p, end, M, e):
    """the table read from outside (verify317.py): every step up to the last token held is legal and fits"""
    o = V7.walk(t, K0, p, end, M, False, every=False)
    assert all(n in o for n, _ in t if n <= min(e, end)), ('a step of the table does not fit', p, M, max(o), e)
    assert max(o) >= max(n for n in grid(p, end) if n <= e), ('the two ledgers differ: the outside one stops earlier', p, M, max(o), e)


def fresh(names):
    for f in names:
        assert not os.path.exists(f), (f, 'is on file: nothing written')


def dump(f, x, dry):
    if dry:
        return print(f, '(dry: not written)')
    json.dump(x, open(f, 'x'))
    print(f, 'written')


def told(rid, G, Q, e):
    n = lambda t, f: sum(len(g) for _, x in t for w, k, g in x.get('v', []) if f(k))
    print(f'  {rid}: head steps G {n(G, lambda k: True)} -> Q {n(Q, lambda k: True)} (to 0 / 1 / 3 / 8 slots {[n(Q, lambda k, s=s: k == s) for s in (0, 1, 3, 8)]}); Q holds up to token {e}')


def replay(price, dry, only=None, held=False):
    """only = batches to build (all 8)"""
    O7 = Orders(price, held)
    st, kv, gsha = F.new_prices(os.path.join(HERE, '..', 'fill_price.npz'))
    info = json.load(open(os.path.join(HERE, '..', 'info300e.json')))
    batches = only or list(range(1, 9))
    names = [path(f'q179c50V_fQ{b}') for b in batches]
    finfo = os.path.join(HERE, '..', 'info317e.json')
    if not dry:
        fresh(names + [finfo])
    out, I = [], {}
    for b in batches:
        D = load(f'q179c50V_fE{b}')
        O = []
        for x in D['rows']:
            a = x['meta']['arm'][len('s300g'):]
            if a not in ('E', 'R') and not a.startswith('G'):
                continue
            O.append(x)
            I[x['rid']] = info[x['rid']]
            if not a.startswith('G'):
                continue
            cl, r = a[1:3], int(a[-2:]) / 100
            m = x['meta']
            p, L, T = len(x['prompt_ids']), x['n_end'], S.LIM[cl]
            M = S.cap(r, cl, p) - CNT
            last = (p + L - 1) // 128 * 128
            upto = min(last, p + T)
            E, e = O7.fixed8(M, p, T, st, kv, gsha)
            assert with_k(table(E, upto), last) == m['tab'], ('the solver with the period held at 9 does not give G\'s table', x['rid'])
            for z, f in (('Q', O7.new), ('S', O7.swap), ('C', O7.common)):
                E, e = f(M, p, T)
                t = with_k(table(E, upto), last)
                check(t, p, min(p + min(L, T), p + L - 1), M, e)      # the last token kept is p + L - 1; a step due at p + L is not in the table (upto), as in mk300g
                rid = x['rid'].replace('_300gG', '_300g' + z)
                assert rid != x['rid']
                I[rid] = [int(min(e - p, L)), t[0][0] - p]
                O.append(dict(x, rid=rid, meta=dict(m, tab=t, arm=f's300g{z}' + a[1:], by=f'step 317 e: a write period a head{dict(S=" (plain swap)", C=" (one ratio a width, pair_priceC.npz)").get(z, "")}, order of {O7.how}, {O7.name}', price=O7.shac if z == 'C' else O7.sha, plan_M=int(M))))
                told(rid, m['tab'], t, e - p)
        n = len({x['group'] for x in O})
        assert len(O) % n == 0 and sum(x['meta']['arm'].startswith('s300gQ') for x in O) == 2 * n, (b, len(O), n)
        out.append((f'q179c50V_fQ{b}', dict(D, mf=len(O), rows=O)))
    for nm, x in out:
        print(nm, len(x['rows']), 'rows, mf', x['mf'], '; arms', [y['meta']['arm'] for y in x['rows'][:6]])
        dump(path(nm), x, dry)
    dump(finfo, I, dry)


def free(names, price, dry, held=False):
    O7 = Orders(price, held)
    for nm in names:
        assert nm.endswith('G'), (nm, 'not a G spec')
    letter = next((c for c in 'QP' if not any(os.path.exists(path(nm[:-1] + c)) for nm in names)), None)
    assert letter, 'Q and P are both taken'
    print('new arm letter:', letter)
    out = []
    for nm in names:
        D = load(nm)
        assert D['driver'] == 'joint300' and 'k0' in D and D['k0'] == K0, ('not a G spec of mk300f', nm)
        rows, held = [], []
        for x in D['rows']:
            m = x['meta']
            head = 'step 300: fill, new state prices '
            assert m['wr'] == 'fill' and m['arm'].endswith('G') and m['by'].startswith(head), (nm, x['rid'], m.get('by'))
            st, kv, gsha = F.new_prices(os.path.join(HERE, '..', m['by'][len(head):]))
            assert gsha == m['price'], ('G\'s price file has changed', nm, gsha, m['price'])
            p, T, M = len(x['prompt_ids']), x['n_end'], m['M']
            E, e = O7.fixed8(M, p, T, st, kv, gsha)
            assert table(E, p + T) == m['tab'], ('the solver with the period held at 9 does not give G\'s table', nm, x['rid'])
            E, e = O7.new(M, p, T)
            t = table(E, p + T)
            assert any('l' in v for _, v in t), 'no KV unit goes down'
            check(t, p, p + T, M, e)
            tag = m['arm'][1:]
            assert x['rid'].count(tag) == 1, (x['rid'], tag)
            me = dict(m, tab=t, arm=m['arm'][:-1] + letter, by=f'step 317 e: a write period a head, order of {O7.how}, {O7.name}', price=O7.sha)
            rows.append(dict(x, rid=x['rid'].replace(tag, tag[:-1] + letter), meta=me))
            held.append(e - p)
        new = nm[:-1] + letter
        print(f'{new}: {len(rows)} rows from {nm}; new tokens a row can hold {min(held)} to {max(held)}')
        told(rows[0]['rid'], D['rows'][0]['meta']['tab'], rows[0]['meta']['tab'], held[0])
        out.append((new, dict(D, rows=rows)))
    if not dry:
        fresh([path(n) for n, _ in out])
    for n, x in out:
        dump(path(n), x, dry)


def smoke(dry):
    D = load('q179c50V_fG1')
    arm = lambda x: x['meta']['arm'][len('s300g'):]
    g = min({x['group'] for x in D['rows']}, key=lambda q: min((len(x['prompt_ids']), q) for x in D['rows'] if x['group'] == q))
    R = {arm(x): x for x in D['rows'] if x['group'] == g}
    p = len(R['R']['prompt_ids'])
    PL = [n for n in range(128 * (p // 128 + 1), p + N, 128) if n >= 256]
    assert N <= 1500 and N < R['R']['n_end'] and len(PL) == 9, (p, PL)

    def retime(tab):
        T = {}
        for i, (_, e) in enumerate(tab):
            t = T.setdefault(PL[i * len(PL) // len(tab)], ({}, {}))
            for w, k, hs in e.get('v', []):
                assert k == 8
                t[0].update({h: w for h in hs})
            for a, l, h, w in e.get('l', []):
                t[1][a, l, h] = w
        return T

    def written(T):
        """{token: ({head: width or (width, slots)}, {unit: width})} -> table"""
        o = []
        for n in sorted(T):
            x = {}
            if T[n][0]:
                v = {h: u if isinstance(u, tuple) else (u, 8) for h, u in T[n][0].items()}
                x['v'] = [[w, s, sorted(h for h, u in v.items() if u == (w, s))] for w, s in sorted(set(v.values()), reverse=True)]
            if T[n][1]:
                x['l'] = [[*k, w] for k, w in sorted(T[n][1].items())]
            o.append([n, x])
        return o

    def slotted(T):
        """G's steps with slot counts: at the prompt's end 8 bit heads lose slots; a width step takes the pattern's slots (up or down) where its pair still frees bytes; heads lose slots alone at two places"""
        cur = {h: (8, 8) for h in range(768)}
        pair = lambda i: K9.c(cur[2 * i][0]) + K9.c(cur[2 * i + 1][0]) + 136 * (cur[2 * i][1] + cur[2 * i + 1][1]) + 256 * max(cur[2 * i][1], cur[2 * i + 1][1])
        out = {p: ({h: (8, (8, 3, 1, 0)[h % 4]) for h in range(768) if h % 4}, {})}
        cur.update(out[p][0])
        for i, n in enumerate(PL):
            widths, kvs = T.get(n, ({}, {}))
            new = {}
            for h in sorted({h // 2 for h in widths}):
                before, old = pair(h), [cur[2 * h], cur[2 * h + 1]]
                moved = [x for x in (2 * h, 2 * h + 1) if x in widths]
                for x in moved:
                    cur[x] = (widths[x], (8, 3, 1, 0)[(x + x // 4 + i) % 4])
                if pair(h) >= before:
                    for x in moved:
                        cur[x] = (widths[x], min(cur[x][1], old[x % 2][1]))
                new.update({x: cur[x] for x in moved})
            if i in (2, 4, 6, 8):
                for h in range(768):
                    if h % 3 == i // 2 % 3 and h not in widths and cur[h][1]:
                        cur[h] = (cur[h][0], {8: 3, 3: 1, 1: 0}[cur[h][1]])
                        new[h] = cur[h]
            if new or kvs:
                out[n] = (new, kvs)
        return out

    ref = [[PL[-1], {'l': [['K', 0, 0, 3]]}]]
    X4 = retime(R['XN4_50']['meta']['tab'])
    TAB = dict(E=[], R=ref, X=written(X4), F=written(retime(R['FN4_50']['meta']['tab'])), G=written(retime(R['GN4_50']['meta']['tab'])), U=ref,
               Q=written(slotted(retime(R['GN4_50']['meta']['tab']))), H=written(retime(R['GN4_50']['meta']['tab'])))
    SRC = dict(E='R', R='R', X='XN4_50', F='FN4_50', G='GN4_50', U='R', Q='GN4_50', H='GN4_50')

    def spec(last):
        O = []
        for i, a in enumerate(('E', 'R', 'X', 'F', 'G', 'U', last)):
            y, t = R[SRC[a]], TAB[a]
            walk = V7.walk if a == 'Q' else V.walk
            M = max(b for b, *_ in walk(t, K0, p, p + N, 1 << 40).values())
            M = max([M] + [b for n, (b, *_) in V.walk(ref, K0, p, p + N, 1 << 40).items() if n <= p])      # the prompt must fit
            me = {k: v for k, v in y['meta'].items() if k not in ('by285', 'ref')}
            me.update(tab=t, M=M, last=p + N, arm='s317e' + a, by='step 317 e smoke', len0=N + (8 - i) / 1000, ref=int(a == 'R'))
            if a in ('U', 'Q'):
                me.update(wr='fill', phase='fold')
            row = dict(y, rid=f'{g}_s317e{a}#1', hist=R['R']['hist'][:N], t_b=N, n_end=N, meta=me)
            if a == 'E':
                me.update(x=True, exact=1, wr='each')
                me.pop('phase', None)
                row['sched'] = [[1, ['exact']]]
            O.append(row)
        d = {k: v for k, v in D.items() if k not in ('rows', 'mf', 'by', 'k0')}
        return dict(d, k0=K0, ledger_state=D['pb'], mf=len(O), rows=O)

    q = [v for _, e in TAB['Q'] for v in e.get('v', [])]
    print(f'smoke: group {g}, prompt {p}, {N} new tokens; Q row: {sum(len(h) for *_, h in q)} head steps, to 0 / 1 / 3 / 8 slots {[sum(len(h) for _, k, h in q if k == s) for s in (0, 1, 3, 8)]}')
    out = [('s317e', spec('Q')), ('s317ev', spec('H'))]
    if not dry:
        fresh([path(n) for n, _ in out])
    for nm, x in out:
        print(nm, len(x['rows']), 'rows, mf', x['mf'], '; arms', [y['meta']['arm'] for y in x['rows']])
        dump(path(nm), x, dry)


if __name__ == '__main__':
    q = argparse.ArgumentParser()
    q.add_argument('mode', choices=('smoke', 'replay', 'f'))
    q.add_argument('specs', nargs='*')
    q.add_argument('--dry', action='store_true')
    q.add_argument('--legal', action='store_true', help='hold the pair hull to the steps the engine has (see the top)')
    q.add_argument('--price', default=os.path.join(HERE, '..', 'pair_price.npz'))
    q.add_argument('--batch', type=int, nargs='+', help='replay: these batches only (with --dry: a short look)')
    a = q.parse_args()
    assert a.dry or not a.batch, '--batch is for --dry: info317e.json is written once, for all 8'
    if a.mode == 'smoke':
        smoke(a.dry)
    elif a.mode == 'replay':
        replay(a.price, a.dry, a.batch, a.legal)
    else:
        assert a.specs
        free(a.specs, a.price, a.dry, a.legal)
