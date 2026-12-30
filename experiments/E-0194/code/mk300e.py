"""mk300e.py [dry] (host; step 300 b): specs of the paired replay with an exact-state reference (exact300.py, refill300e.py). A spec on file is never written over; the fG specs are only read.
 q179c50V_fE1..8   q179c50V_fG1..8 with one more row a group, E = the R row with meta.x = exact = 1, sched [[1, ['exact']]], no table (no cut, KV 4 bit), placed before R; the other rows unchanged, same rids.
                   Also ../info300e.json: info300g.json + the E rows (R's entry)
 s300e / s300ev    smoke: the group of q179c50V_fG1 with the shortest prompt, its text given, 1,100 new tokens, the steps of its tables moved to the 128-token places of this short text. Rows E, R, X, F, G and
                   U = R under 'fill' (an uncut fill row). s300ev = the same with E replaced by Q = R's row without ref (coded, same slot): the run without an exact row"""
import json, os, sys, mk179 as K9, verify207 as V

N = 1100
K0 = [8] * 768
HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda nm: json.load(open(f'{K9.SP}/{nm}.json'))
arm = lambda x: x['meta']['arm'][len('s300g'):]


def exact_row(R, rid, a, tab):
    me = {k: v for k, v in R['meta'].items() if k != 'ref'}
    me.update(x=True, exact=1, wr='each', tab=tab, arm=a)
    return dict(R, rid=rid, sched=[[1, ['exact']]], meta=me)


def replay_specs():
    info = json.load(open(os.path.join(HERE, '..', 'info300g.json')))
    out, I = [], {}
    for b in range(1, 9):
        D = load(f'q179c50V_fG{b}')
        O = []
        for x in D['rows']:
            I[x['rid']] = info[x['rid']]
            if x['meta'].get('ref') == 1:
                e = exact_row(x, f"{x['group']}_300gE#1", 's300gE', [])
                I[e['rid']] = info[x['rid']]
                O.append(e)
            O.append(x)
        n = len({x['group'] for x in O})
        assert len(O) == len(D['rows']) + n and len(O) % n == 0, (b, len(O), n)
        out.append((f'q179c50V_fE{b}', dict(D, ledger_state=D['pb'], mf=len(O), rows=O)))
    return out, I


def smoke_specs():
    D = load('q179c50V_fG1')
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
        return [[n, dict(**({'v': [[w, 8, sorted(h for h, u in T[n][0].items() if u == w)] for w in sorted(set(T[n][0].values()), reverse=True)]} if T[n][0] else {}),
                         **({'l': [[*k, w] for k, w in sorted(T[n][1].items())]} if T[n][1] else {}))] for n in sorted(T)]

    ref = [[PL[-1], {'l': [['K', 0, 0, 3]]}]]
    ROW = [('E', None, []), ('R', 'R', ref), ('X', 'XN4_50', None), ('F', 'FN4_50', None), ('G', 'GN4_50', None), ('U', 'R', ref)]

    def spec(plain):
        O = []
        for i, (a, src, tab) in enumerate(ROW):
            y = R[src or 'R']
            t = tab if tab is not None else retime(y['meta']['tab'])
            M = max(b for b, *_ in V.walk(t, K0, p, p + N, 1 << 40).values())
            M = max([M] + [b for n, (b, *_) in V.walk(ref, K0, p, p + N, 1 << 40).items() if n <= p])      # the prompt must fit
            me = {k: v for k, v in y['meta'].items() if k not in ('by285', 'ref')}
            me.update(tab=t, M=M, last=p + N, arm='s300e' + a, by='step 300 b smoke', len0=N + (8 - i) / 1000, ref=int(a == 'R'))
            row = dict(y, rid=f'{g}_s300e{a}#1', hist=R['R']['hist'][:N], t_b=N, n_end=N, meta=me)
            if a == 'U':
                me.update(wr='fill', phase='fold')
            if a == 'E' and not plain:
                row = exact_row(row, row['rid'], 's300eE', [])
            if a == 'E' and plain:
                row = dict(row, rid=f'{g}_s300eQ#1')
                me['arm'] = 's300eQ'
            O.append(row)
        d = {k: v for k, v in D.items() if k not in ('rows', 'mf', 'by', 'k0')}
        return dict(d, k0=K0, ledger_state=D['pb'], mf=len(O), rows=O)

    print(f'smoke: group {g}, prompt {p}, {N} new tokens, table places {PL}')
    return [('s300e', spec(False)), ('s300ev', spec(True))]


def write(f, s):
    if os.path.exists(f):
        assert json.load(open(f)) == s, (f, 'is on file with other content: not written')
        print(f, 'is on file, the same')
    else:
        json.dump(s, open(f, 'x'))
        print(f, 'written')


if __name__ == '__main__':
    smoke = smoke_specs()
    replay, info = replay_specs()
    for nm, s in smoke + replay:
        print(nm, len(s['rows']), 'rows, mf', s['mf'], '; arms', [x['meta']['arm'] for x in s['rows'][:8]])
        if 'dry' not in sys.argv:
            write(f'{K9.SP}/{nm}.json', s)
    if 'dry' not in sys.argv:
        write(os.path.join(HERE, '..', 'info300e.json'), info)
