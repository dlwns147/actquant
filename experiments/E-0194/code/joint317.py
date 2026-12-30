"""joint317.py (step 317 e): joint300.py's driver text (patched in memory; joint300.py, joint207.py not edited) with a write period a state head for rows of rule FILL. install() before the chain asks joint300.text() (refill317*.py).
TABLE      'v': [[width, slots, heads]]; a fill row: slots in {0, 1, 3, 8}; a step lowers the width (slots then up or down), or keeps it and lowers the slots. An 'each' row: joint207's [[w, K, heads]], joint207's own act()
LEDGER     a fill row, exact bytes: a slot = v 128 + scale 2 + gate 4 + beta 2 = 136 B a value head, k 256 B once a PAIR of value heads (2i, 2i + 1): pair queue = 136 (sa + sb) + 256 max(sa, sb); 8 / 8 = 2 x 8 x 264 as before.
           A step of a token must free bytes counted over the pair. The period itself is a byte of the plan, not state of a row
Everything else: joint207 / joint300"""
QS, QK, KB = 136, 256, 264


def pairq(a, b): return QS * (a + b) + QK * max(a, b)


def unitrow(D164, WIN, held, Row, CB, wid, use, k0):
    import joint207
    V = joint207.unitrow(D164, WIN, held, Row, CB, wid, use, k0); U = V.__bases__[0]

    class Unit317(V):
        def __init__(s, nb, M, p, tab, wr=None):
            if wr is None: wr = 'fill' if any(int(k) in (1, 3) for _, e in tab for _, k, _ in e.get('v', [])) else 'each'      # the pool's size count (pkv179k.need) does not say the rule: 1 or 3 slots exist under 'fill' only
            s.wr = wr
            V.__init__(s, nb, M, p, tab)
            assert wr != 'fill' or all(k == 8 for k in s.hk), 'a fill row starts with 8 slots at every head'

        def act(s, n):
            if s.wr != 'fill': return V.act(s, n)
            U.act(s, n); e = {}; seen = set()
            for w, K, g in s.vt.pop(n, []): e.setdefault(int(w), []).extend((int(x), int(K)) for x in g)
            s.cv = [([x for x, _ in g], (w, [K for _, K in g])) for w, g in e.items()]      # one conversion a width
            cost = lambda x: CB[s.hw.get(x, 0)][x] - KB * 8      # a head without its queue
            pair = lambda i: cost(2 * i) + cost(2 * i + 1) + pairq(s.hk[2 * i], s.hk[2 * i + 1])
            before = {x // 2: pair(x // 2) for g, _ in s.cv for x in g}
            for g, (w, Ks) in s.cv:
                to = 0 if w == 8 else 2 + wid.index(w)
                for x, K in zip(g, Ks):
                    k = s.hw.get(x, 0); h = 8 if k == 0 else wid[k - 2]
                    assert 0 <= x < 768 and x not in seen and K in (0, 1, 3, 8), ('a head moves once a token', n, x, K); seen.add(x)
                    assert (w < h or w == h and K < s.hk[x]) and (to == k or use[to - 2][x]), ('not a step this head may make', n, x, (h, s.hk[x]), (w, K))
                    s.hk[x] = K; s.vp.append((n, x, w, K))
                    if to != k: s.hw[x] = to; s.path.append((n, x, w))
            for i, b in before.items():
                a = pair(i); assert a < b, ('a step must free bytes of its pair', n, 2 * i, b, a); s.sb += a - b
            s.ncv += len(s.cv)
    return Unit317


def patch(s):
    for a, b in (("state207 as S158,joint207 as D158", "state207 as S158,joint317 as D158"),
                 ("for x in RF_ROWS() for _,e in x['meta']['tab']", "for x in RF_ROWS() if x['meta'].get('wr','each')!='fill' for _,e in x['meta']['tab']"),      # write constants by K are kern207's
                 ("TAB(sl.done[r]//128,M[r],plen[r],rows[r]['meta']['tab']) if j[r]=='Tab'", "TAB(sl.done[r]//128,M[r],plen[r],rows[r]['meta']['tab'],rows[r]['meta'].get('wr','each')) if j[r]=='Tab'"),
                 ("import fill300;fill300.on(S158,SPEC['rows']);", "import fill300;fill300.on(S158,SPEC['rows']);import fill317;fill317.on(S158,SPEC['rows']);")):
        assert s.count(a) == 1, ('joint317: the text has changed', s.count(a), a[:90]); s = s.replace(a, b)
    return s


def install():
    import joint300
    if getattr(joint300, '_317', False): return
    t0 = joint300.text

    def text():
        s, F = t0()
        return patch(s), F
    joint300.text, joint300._317 = text, True
