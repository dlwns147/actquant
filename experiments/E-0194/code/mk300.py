"""mk300.py [dry] (host; step 300): specs of the FILL write rule in the real engine. A spec on file is never written over.
 s300 / s300v       smoke: the group with the shortest prompt of q179c50V_s8.json, its text given, 1,100 new tokens, 8 rows in 8 slots; the steps of real tables moved to the 128-token places of this short text
                    rows 0 to 3 = rule 'each' (reference; X's steps of N4 .50 and of N8 .60; every head 8 > 4 > 3 > 2), rows 4 to 7 = the same three tables under 'fill' (X4F, X8F, pathF) + a cut at the prompt's end (promptF)
                    s300v = the same rows, no rule named, driver joint207: the present path (rows 0 to 3 are asked equal bit for bit, smoke300.py)
 q179c50V_f1..8     replay: the texts and X tables of q179c50V_v1..8 (step 301; 5 texts a batch): R, XN4_50, XN8_50 under 'each' as they are, FN4_50, FN8_50 = the X rows under 'fill'. Same bytes, same tokens, same batch.
                    Also ../info300.json: rid -> [tokens the table spans, first cut], as info301.json"""
import json, os, sys, mk179 as K9, verify207 as V

N = 1100
K0 = [8] * 768
H = range(768)


def smoke_specs():
    D = json.load(open(f'{K9.SP}/q179c50V_s8.json'))
    g = min({x['group'] for x in D['rows']}, key=lambda q: min((len(x['prompt_ids']), q) for x in D['rows'] if x['group'] == q))
    R = {x['meta']['arm']: x for x in D['rows'] if x['group'] == g}
    p = len(R['s243R']['prompt_ids'])
    PL = [n for n in range(128 * (p // 128 + 1), p + N, 128) if n >= 256]
    assert N <= 1500 and N < R['s243R']['n_end'] and len(PL) == 9, (p, PL)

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

    X4, X8 = (retime(R[a]['meta']['tab']) for a in ('s243XN4_50', 's243XN8_60'))
    kv = {n: v[1] for n, v in X4.items() if v[1]}      # the KV cuts of N4 .50 go with the hand-made tables

    def put(heads):
        T = {n: ({}, dict(k)) for n, k in kv.items()}
        for n, m in heads.items():
            T.setdefault(n, ({}, {}))[0].update(m)
        return T

    path = put({PL[1 + i]: {h: (4, 3, 2)[i // 2] for h in H if h % 2 == i % 2} for i in range(6)})
    prompt = put({p: {h: 4 for h in H}, PL[4]: {h: 2 for h in H if h % 2}})
    ref = {PL[-1]: ({}, {('K', 0, 0): 3})}
    ROW = [('R', 's243R', 'each', ref), ('X4', 's243XN4_50', 'each', X4), ('X8', 's243XN8_60', 'each', X8), ('path', 's243R', 'each', path),
           ('X4F', 's243XN4_50', 'fill', X4), ('X8F', 's243XN8_60', 'fill', X8), ('pathF', 's243R', 'fill', path), ('promptF', 's243R', 'fill', prompt)]
    table = lambda T: [[n, dict(**({'v': [[w, 8, sorted(h for h, u in T[n][0].items() if u == w)] for w in sorted(set(T[n][0].values()), reverse=True)]} if T[n][0] else {}),
                                  **({'l': [[*k, w] for k, w in sorted(T[n][1].items())]} if T[n][1] else {}))] for n in sorted(T)]

    def spec(old):
        O = []
        for i, (a, src, rule, T) in enumerate(ROW):
            y = R[src]
            t = table(T)
            M = max(b for b, *_ in V.walk(t, K0, p, p + N, 1 << 40).values())
            # the prompt must fit before a cut at its end
            M = max([M] + [b for n, (b, *_) in V.walk([[PL[-1], {'l': [['K', 0, 0, 3]]}]], K0, p, p + N, 1 << 40).items() if n <= p])
            me = {k: v for k, v in y['meta'].items() if k not in ('by285', 'wr')}
            me.update(tab=t, M=M, last=p + N, arm='s300' + a, by='step 300 smoke', ref=int(a == 'R'), len0=N + (8 - i) / 1000)
            if not old:
                me['wr'] = rule
            O.append(dict(y, rid=f'{g}_s300{a}#1', hist=y['hist'][:N], t_b=N, n_end=N, meta=me))
        d = {k: v for k, v in D.items() if k not in ('rows', 'mf', 'by', 'k0')}
        return dict(d, driver='joint207' if old else 'joint300', k0=K0, mf=8, rows=O)

    print(f'smoke: group {g}, prompt {p}, {N} new tokens')
    return [('s300', spec(False)), ('s300v', spec(True))]


def replay_specs():
    info = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'info301.json')))
    out, I = [], {}
    for b in range(1, 9):
        D = json.load(open(f'{K9.SP}/q179c50V_v{b}.json'))
        O = []
        for x in D['rows']:
            a = x['meta']['arm'][4:]
            if a not in ('R', 'XN4_50', 'XN8_50'):
                continue
            for name, rule in [(a, 'each')] + ([] if a == 'R' else [('F' + a[1:], 'fill')]):
                assert rule == 'each' or all(k == 8 for _, e in x['meta']['tab'] for _w, k, _h in e.get('v', [])), (x['rid'], 'K')
                rid = f"{x['group']}_300{name}#1"
                I[rid] = info[x['rid']]
                O.append(dict(x, rid=rid, meta=dict(x['meta'], wr=rule, arm='s300' + name, by='step 300')))
        assert len(O) == 25, (b, len(O))
        out.append((f'q179c50V_f{b}', dict(D, driver='joint300', mf=len(O), rows=O)))
    return out, I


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
        print(nm, len(s['rows']), 'rows;', sorted({x['meta']['arm'][4:] for x in s['rows']}),
              'head steps a row', [sum(len(q) for _, e in x['meta']['tab'] for *_, q in e.get('v', [])) for x in s['rows'][:8]])
        if 'dry' not in sys.argv:
            write(f'{K9.SP}/{nm}.json', s)
    if 'dry' not in sys.argv:
        write(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'info300.json'), info)
