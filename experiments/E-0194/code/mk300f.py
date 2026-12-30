"""mk300f.py (host, numpy; step 300): specs of FREE generation with the FILL write rule (all heads), for joint300.py / refill300.py through k300f.sh. A spec on file is never written over.
 counters [--arm A] [--price F]         q179t69<A>H | K (.50 | .60) from q179t69XH | XK: the same 100 items, seeds, caps, sampler, KV cuts; A = F (X's order, default) or P (with --price)
 class    [--arm A] [--price F] [--k a,b] [--r 50,60]   q179<a|b><50|60><A>0 | 1 from q179<k><r>X0 | 1 (N4 | N8); A = FX (default) or PX (with --price)
 smoke                                  s300f: 4 of the counter items under 'fill' and under 'each' (X itself) in one file, 8 rows for 4 slots, 640 to 900 new tokens, XH's steps moved to the 128-token places of this short text
A fill row's cap is X's cap MINUS 3,840 B (pending count 1 B + dither phase counter 4 B for each of 768 heads, not in the ledger; meta.M is the lowered cap, meta.phase = 'fold'), so a fill table is the same search under that cap, not X's table.
Only the STATE PRICE TABLE may differ between two fill arms: --price npz with st [768, 5] (widths 2 3 4 6 8, damage a token) and kv [64, 2] (4 > 3, 3 > 2), put through the same zero at 8 bit and monotone rule as sched179.prices.
Before anything is written the same solve with X's own prices and X's cap must give X's table of every row, step for step (so the maker is the one X came from); --dry writes nothing"""
import argparse, hashlib, json, os, numpy as np, sched179 as S, mk179 as K9
from verify207 import walk as walk_v
from verify179 import walk as walk_m

HERE = os.path.dirname(os.path.abspath(__file__))
K0 = [8] * 768
CNT = 768 * (1 + 4)      # bytes a row of the fill rule's counters a head (pending writes, dither phase), charged to fill rows (kern300.py)


def read(n):
    return json.load(open(f'{K9.SP}/{n}.json'))


def old_prices():
    x, src = S.load(S.O + 'p179h_k1')
    st, kv = S.prices(x, np.arange(32))
    return st, kv, src['sha']


def new_prices(f):
    z = np.load(f)
    st, kv = np.asarray(z['st'], float), np.asarray(z['kv'], float)
    assert st.shape == (768, 5) and kv.shape == (64, 2) and np.isfinite(st).all() and np.isfinite(kv).all(), ('not a price table', f, st.shape, kv.shape)
    st = st - st[:, 4:]
    return np.maximum(np.maximum.accumulate(st[:, ::-1], 1)[:, ::-1], 0), kv, hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]


def in_v(tab):
    """X's table in the words of joint207: (width, K = 8, heads)"""
    o = []
    for n, e in tab:
        assert set(e) <= {'m', 'l'}
        o.append([n, {**({'v': [[w, 8, g] for w, g in e['m']]} if 'm' in e else {}), **({'l': e['l']} if 'l' in e else {})}])
    return o


class Solver:
    def __init__(s, st, kv, menu):
        s.st, s.kv, s.menu, s.done = st, kv, menu, {}

    def __call__(s, M, p, T):
        if (M, p, T) not in s.done:
            E, e = S.solve('Q', M, p, T, s.st, s.kv, s.menu, 0)
            t = json.loads(json.dumps(S.table(E, 'Q')))
            v = in_v(t)
            a, b = walk_m(t, p, p + T, M, every=False), walk_v(v, K0, p, p + T, M, every=False)
            assert max(a) == max(b) <= e, ('the two ledgers differ', p, M, max(a), max(b), e)
            assert all(a[n][0] == b[n][0] <= M and a[n][2] == b[n][2] for n in a), 'the two ledgers differ in bytes'
            s.done[M, p, T] = (t, v, e - p)
        return s.done[M, p, T]


def make(src, new_name, a_old, a_new, price, label='step300'):
    """X's spec file src -> the fill spec; price = None (X's own) or a file"""
    D = read(src)
    assert D['driver'] == 'joint187' and D.get('cells') == 'cells_all.npz' and not D.get('drop') and 'k0' not in D, ('not a spec of arm X', src)
    menu = S.menu(os.path.join(HERE, 'cells_all.npz'), [])
    st, kv, sha = old_prices()
    X = Solver(st, kv, menu)
    if price:
        st, kv, sha = new_prices(price)
    Y = Solver(st, kv, menu) if price else X
    rows, held, differ = [], [], 0
    for x in D['rows']:
        m = x['meta']
        p, T = len(x['prompt_ids']), x['n_end']
        assert m['j'] == 'Tab' and a_old in x['rid'], x['rid']
        assert X(m['M'], p, T)[0] == m['tab'], ('X\'s own prices do not give X\'s table: not the maker of this spec', src, x['rid'])
        _, v, h = Y(m['M'] - CNT, p, T)
        assert any('l' in e for _, e in v), 'no KV unit goes down'
        held.append(h)
        differ += v != in_v(m['tab'])
        me = dict(m, tab=v, M=m['M'] - CNT, wr='fill', phase='fold', label=label, arm=m['arm'].replace(a_old, a_new), by='step 300: fill, ' + ('new state prices ' + os.path.basename(price) if price else "X's order"), price=sha)
        rid = x['rid'].replace(a_old, a_new)
        assert rid != x['rid'] and me['arm'] != m['arm']
        rows.append(dict(x, rid=rid, meta=me))
    out = dict({k: v for k, v in D.items() if k != 'rows'}, driver='joint300', k0=K0, rows=rows)
    last = {}
    for _, e in rows[0]['meta']['tab']:
        for w, _k, g in e.get('v', []):
            last.update({h: w for h in g})
    end = {w: sum(u == w for u in last.values()) for w in (6, 4, 3, 2)}
    kind = 'new' if price else 'the same'
    print(f'{new_name}: {len(rows)} rows from {src}, {D["mf"]} slots in the file, cap = X minus {CNT} B, tables that differ from X in {differ} rows ({kind} state prices); new tokens a row can hold {min(held)} to {max(held)} of {rows[0]["n_end"]}; row 0: heads at 6 / 4 / 3 / 2 bit at the end of its table {[end[w] for w in (6, 4, 3, 2)]}')
    return new_name, out


def smoke():
    D = read('q179t69XH')
    R = D['rows'][:4]
    ends = [900, 700, 640, 800]

    def one(x, rule, n_end):
        p = len(x['prompt_ids'])
        PL = [n for n in range(128 * (p // 128 + 1), p + n_end, 128) if n >= 256]
        assert len(PL) >= 4, (p, n_end, PL)
        T = {}
        tab = x['meta']['tab']
        for i, (_, e) in enumerate(tab):
            t = T.setdefault(PL[i * len(PL) // len(tab)], ({}, {}))
            for w, g in e.get('m', []):
                t[0].update({h: w for h in g})
            for a, l, h, w in e.get('l', []):
                t[1][a, l, h] = w
        v = [[n, dict(**({'v': [[w, 8, sorted(h for h, u in T[n][0].items() if u == w)] for w in sorted(set(T[n][0].values()), reverse=True)]} if T[n][0] else {}),
                      **({'l': [[*k, w] for k, w in sorted(T[n][1].items())]} if T[n][1] else {}))] for n in sorted(T)]
        M = max(b for b, *_ in walk_v(v, K0, p, p + n_end, 1 << 40).values())
        tag = 's300F' if rule == 'fill' else 's300E'
        rid = x['rid'].rsplit('_', 1)[0] + '_' + tag
        return dict(x, rid=rid, group=x['group'] + tag[-1], n_end=n_end, meta=dict(x['meta'], tab=v, M=M, last=p + n_end, wr=rule, **({'phase': 'fold'} if rule == 'fill' else {}), arm=tag, label='step300', by='step 300 smoke of free generation'))

    order = [(0, 'fill'), (1, 'fill'), (2, 'each'), (3, 'each'), (0, 'each'), (1, 'each'), (2, 'fill'), (3, 'fill')]      # a slot changes its rule when it takes its second row
    rows = [one(R[i], rule, ends[i]) for i, rule in order]
    for k, x in enumerate(rows):
        x['meta']['len0'] = 1000 - k
    print('s300f: 8 rows (4 counter items x fill | each), prompt', len(R[0]['prompt_ids']), 'new tokens', [x['n_end'] for x in rows])
    return 's300f', dict({k: v for k, v in D.items() if k != 'rows'}, driver='joint300', k0=K0, mf=4, rows=rows)


def write(name, d):
    f = f'{K9.SP}/{name}.json'
    if os.path.exists(f):
        assert json.load(open(f)) == d, (f, 'is on file with other content: not written')
        return print(f, 'is on file, the same')
    json.dump(d, open(f, 'x'))
    print(f, 'written')


if __name__ == '__main__':
    q = argparse.ArgumentParser()
    q.add_argument('mode', choices=('counters', 'class', 'smoke'))
    q.add_argument('--dry', action='store_true')
    q.add_argument('--arm')
    q.add_argument('--price')
    q.add_argument('--k', default='a,b')
    q.add_argument('--r', default='50,60')
    a = q.parse_args()
    if a.mode == 'smoke':
        jobs = [smoke]
    else:
        arm = a.arm or (('P' if a.price else 'F') if a.mode == 'counters' else ('PX' if a.price else 'FX'))
        assert arm.isalnum() and (not a.price or arm not in ('F', 'FX')), 'F / FX are the arms with X\'s order'
        if a.mode == 'counters':
            jobs = [lambda c=c: make(f'q179t69X{c}', f'q179t69{arm}{c}', f'79t69X{c}', f'79t69{arm}{c}', a.price) for c in 'HK']
        else:
            jobs = [lambda k=k, r=r, i=i: make(f'q179{k}{r}X{i}', f'q179{k}{r}{arm}{i}', f'79{k}{r}X', f'79{k}{r}{arm}', a.price) for k in a.k.split(',') for r in a.r.split(',') for i in '01']
    for job in jobs:
        name, d = job()
        if not a.dry:
            write(name, d)
