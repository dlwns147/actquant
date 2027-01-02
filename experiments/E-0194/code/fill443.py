"""fill443.py (step 443): fill300.py (its text read here, not edited) with the write rule A HEAD. meta.wr = 'each' | 'fill' | 'mix'; 'mix': meta.wf = sorted ids (layer * 32 + head) under 'fill', all others under 'each'.
 mask     X.fh [slots, 24, 32] (host) / X.ft[layer] [slots, 32] (card): True = a fill head. 'each' = none, 'fill' = all. X.fill[r] = the row has a ring to look at (every row but 'each')
 gates    ae = X.at at the heads under 'each', -1 at the others; af the other way round (gates(), also cut443.py): what the kernels launch by. X.oe / X.of: heads that have the rule in some row of the spec (fuse443.py)
 convert  a width step of a mixed row in two: fill heads by convert_fill (pending writes folded first), the others by state207.convert (queue carried over); counted as one. Grouped cuts: cut443.py
 mat      phases() is right for both as it stands: a head under 'each' keeps count 0 and no stored phase, so its codes are read at TT - 1
 prompt   both rules store the same: the join's codes, 8 bit, coded once, and an empty queue / ring
 slot     a new text: ring, counts and phases of the slot cleared, mask and gates of its own rule. What the old row's heads folded is added up when its text ends (an idle slot's kernels go on and are not counted)
 look     after a step, 11 steps of every 256, 8 rows, layers 0, 7, 23: a fill head that did not fold may not have moved; how often the others did is told
 finish   every write of a fill head is in a fold (9), was folded at a width step, or is still pending: counted in the graph, must come out even. No head under 'each' may have folded. OUT.s443.npz: rids, wr, wf [rows, 768], counts"""
import os as _o4
_h4 = _o4.path.join(_o4.path.dirname(_o4.path.abspath(__file__)), 'fill300.py'); _t4 = open(_h4).read()
for _a4, _b4 in (
    ("    assert wr <= {'each', 'fill'}, ('meta.wr', wr)\n    X.any_fill, X.any_each, X.types = 'fill' in wr, 'each' in wr, None\n",
     """    assert wr <= {'each', 'fill', 'mix'}, ('meta.wr', wr)
    masks = [wanted(x['meta']) for x in rows]; X.rows443, X.mask443 = [x['rid'] if 'rid' in x else None for x in rows], np.stack(masks)
    f_, e_ = X.mask443.any(0), (~X.mask443).any(0); pick = lambda m: None if m.all() else tuple(np.nonzero(m)[0].tolist())
    X.of, X.oe = [pick(m) for m in f_], [pick(m) for m in e_]
    X.any_fill, X.any_each, X.types = bool(wr - {'each'}), bool(e_.any()), None
    X.look, X.n443, X.see443, X.hid443 = look, 0, {}, {}
"""),
    ("            e = convert0(eng, sl, r, g, n, chk=chk, tally=tally, bad=bad)\n        else:\n            e = convert_fill(eng, sl, r, g, n, chk, tally, bad)\n",
     """            e = convert0(eng, sl, r, g, n, chk=chk, tally=tally, bad=bad)
        else:
            hs = sorted(g[0]); k_ = dict(zip(g[0], g[1][1])); m = X.fh[r].reshape(-1)[hs]; e = np.zeros(len(hs), np.float32); n0 = X.n0
            for on_, go_ in ((True, convert_fill), (False, convert0)):
                q = [h for h, f in zip(hs, m) if f == on_]
                if q: e[m == on_] = go_(eng, sl, r, (q, (g[1][0], [k_[h] for h in q])), n, chk, tally, bad)
            X.n0 = n0 + 1
"""),
    ("            if c[1]: bad.append(('codes moved between folds', c))\n", "            if c[1]: bad.append(('codes moved between folds', c))\n            count443(out, F, bad)\n"),
    ("F = sum(int(f['fc'].sum()) for f in X.F); c = X.probe_n\n", "[close(r) for r in range(len(X.fill))]; F = int(X.sum443[[0, 1, 3]].sum()); c = X.probe_n\n"),
    ("    X.fill = [False] * n; X.rid = [None] * n; X.snap = {}\n", "    X.fill = [False] * n; X.rid = [None] * n; X.snap = {}\n    X.fh = np.zeros((n, 24, H), bool); X.ft = [torch.zeros(n, H, dtype=torch.bool, device=dev) for _ in range(nl)]; X.open443 = [False] * n; X.sum443 = torch.zeros(4, dtype=torch.int64, device=dev); X.seen443 = torch.zeros(6, dtype=torch.int64, device=dev); X.n443 = 0; X.see443 = {}\n"),
    ("    X = S.X; a = X.at[j][r]; f = X.fill[r]\n    X.ae[j][r] = torch.full_like(a, -1) if f else a\n    X.af[j][r] = a if f else torch.full_like(a, -1)\n",
     "    X = S.X; a = X.at[j][r]; f = X.ft[j][r]; no = torch.full_like(a, -1)\n    X.ae[j][r] = torch.where(f, no, a)\n    X.af[j][r] = torch.where(f, a, no)\n"),
    ("def take(r, rule):\n    \"\"\"slot r holds a new row under rule\"\"\"\n    X = S.X; X.fill[r] = rule == 'fill'\n    if not X.any_fill: return\n    for j, f in enumerate(X.F):\n        f['fn'][r] = 0; f['ph'][r] = ph0(); gates(j, r)\n",
     '''def take(r, rule, mask=None):
    """slot r holds a new row under rule; mask [24, 32] of its fill heads (rule 'mix')"""
    if isinstance(rule, np.ndarray): rule, mask = 'mix', rule      # test443.py gives the mask itself
    X = S.X; X.fill[r] = rule != 'each'
    X.fh[r] = mask if mask is not None else rule == 'fill'; assert rule != 'mix' or mask is not None
    if not X.any_fill: return
    close(r); X.open443[r] = True; n = len(X.fill)
    for j, f in enumerate(X.F):
        X.ft[j][r] = torch.from_numpy(X.fh[r, j].copy()).to(X.ft[j].device)
        for q in RING: f[q].view(n, -1)[r] = 0      # nothing of the old text's slots is read (count 0); so that a slot is the same as a fresh one, byte for byte
        f['fn'][r] = 0; f['fc'][r] = 0; f['ph'][r] = ph0(); gates(j, r)
'''),
    ("        if it is None or it['x']['rid'] == X.rid[r]: continue\n        X.rid[r] = it['x']['rid']; rule = it['x']['meta'].get('wr', 'each'); X.wr_of[X.rid[r]] = rule; take(r, rule)\n",
     "        if it is None:\n            if X.open443[r]: close(r)      # once; an idle slot costs nothing here\n            continue\n        if it['x']['rid'] == X.rid[r]: continue\n        X.rid[r] = it['x']['rid']; rule = it['x']['meta'].get('wr', 'each'); X.wr_of[X.rid[r]] = rule; take(r, rule, wanted(it['x']['meta']))\n")):
    assert _t4.count(_a4) == 1, ('fill300.py has changed', _t4.count(_a4), _a4); _t4 = _t4.replace(_a4, _b4)
exec(compile(_t4, _h4, 'exec'), globals())
RING = ('fk', 'fv', 'fvs', 'fg', 'fb'); EVERY, SPAN, LAYERS, ROWS = 256, 11, (0, 7, 23), 8


def wanted(meta):
    """[24, 32] bool: the heads of a row under 'fill'"""
    rule = meta.get('wr', 'each'); m = np.zeros(768, bool)
    if rule == 'mix':
        w = meta['wf']; assert all(type(h) is int and 0 <= h < 768 for h in w) and w == sorted(set(w)), ('meta.wf: sorted ids 0 .. 767, each once', w[:8]); m[w] = True
    else:
        assert 'wf' not in meta, ('meta.wf goes with meta.wr = mix', rule); m[:] = rule == 'fill'
    return m.reshape(24, 32)


def close(r):
    """the text of slot r is over: folds and pending writes of its heads to the sums [folds of fill heads, folds of the others (must be 0), pending at the end, folds of idle slots]"""
    X = S.X
    if not X.any_fill: return
    for f, m in zip(X.F, X.ft):
        c, n, m = f['fc'][r].long(), f['fn'][r].long(), m[r]      # r5487: without [r] the row was held against the masks of all slots: every sum x the number of slots
        if X.open443[r]: X.sum443 += torch.stack([(c * m).sum(), (c * ~m).sum(), (n * m).sum(), 0 * c.sum()])
        else: X.sum443[3] += c.sum()
        f['fc'][r] = 0
    X.open443[r] = False


@torch.no_grad()
def look(sl):
    """seen443: [fill heads between folds: looked at, moved | fill heads that folded: looked at, moved | heads under 'each': looked at, moved]"""
    X = S.X; X.n443 += 1; i = X.n443 % EVERY
    if not X.any_fill or not 1 <= i <= SPAN: return
    if i == 1: X.see443 = {}
    R = [r for r, it in enumerate(sl.items) if it is not None and X.fill[r] and it['x']['rid'] == X.rid[r]][:ROWS]; P = S.stores(sl.state['S'])
    if not R: return
    for j in [q for q in LAYERS if q < len(X.F)]:
        dev = X.at[j].device; t = torch.tensor(R, device=dev); at, folded, m = X.at[j][t].clone(), X.F[j]['fn'][t] == 0, X.ft[j][t]; tag = tuple((r, X.rid[r]) for r in R)
        new = [(S.raw(e[j]['codes'][t]), S.raw(e[j]['aux'][t])) for _, e in P]; old = X.see443.get(j); X.see443[j] = (tag, at, new)
        if old is None or old[0] != tag: continue
        moved = torch.zeros_like(m)
        for k, (L, _) in enumerate(P):
            for z in (0, 1):
                if (k, j, z) not in X.hid443:
                    h_ = torch.full((new[k][z].shape[1],), 32, dtype=torch.long)
                    for h, (b, co, ao, nb, na) in enumerate(L[j].heads): h_[slice(2 * ao, 2 * (ao + na)) if z else slice(co, co + nb)] = h
                    X.hid443[k, j, z] = h_.to(dev)
                d = torch.zeros(len(R), 33, device=dev).index_add_(1, X.hid443[k, j, z], (new[k][z] != old[2][k][z]).float())[:, :32]; moved |= (d > 0) & (at == k)
        same = at == old[1]; a, b, c = same & m & ~folded, same & m & folded, same & ~m
        X.seen443 += torch.stack([v.sum() for v in (a, a & moved, b, b & moved, c, c & moved)])


def count443(out, F, bad):
    X = S.X; M = X.mask443; nl = len(S.W.L); f = lambda D, z: torch.stack([D[q][z] if z is not None else D[q] for q in range(nl)], 1)[..., 0].double().cpu().numpy()
    w = sum([f(S.C.CS, 1), f(S.W.cs, None), *(f(m.cs, None) for m in X.M)]); assert w.shape == M.shape, ('rows of the counters and of the spec', w.shape, M.shape)      # after restore(): rows in the order of the spec
    wf, we = int(w[M].sum()), int(w[~M].sum()); ff, fe, left, idle = X.sum443.tolist(); s = X.seen443.tolist()
    mixed = [i for i, r in enumerate(X.rows443) if X.wr_of.get(r) == 'mix']; n = sorted({(768 - int(M[i].sum()), int(M[i].sum())) for i in mixed})
    np.savez_compressed(out + '.s443.npz', rids=X.rows443, wr=[X.wr_of[q] for q in X.rows443], wf=M.reshape(len(M), -1), folds=ff, folds_each=fe, pending=left, folds_idle=idle, writes_fill=wf, writes_each=we, flushed=X.ev, seen=s)
    print(f"[w443] heads each / fill a mixed row {' | '.join(f'{a} / {b}' for a, b in n) or 'no mixed row'} ({len(mixed)} of {len(M)} rows), folds of fill heads {ff}, codes written by each heads {we}, codes of fill heads changed between folds {s[1]} (looked at {s[0]}; that folded {s[2]}, changed {s[3]}; under each {s[4]}, changed {s[5]})"
          f"; writes of fill heads {wf} = 9 x folds + {X.ev} at width steps + {left} pending at a text's end: {wf == 9 * ff + X.ev + left}; folds of heads under each {fe}; folds of idle slots, not counted, {idle}", flush=True)
    if s[1] or fe or wf != 9 * ff + X.ev + left or (s[2] and not s[3]) or (s[4] and not s[5]): bad.append(('write rule by head', dict(moved=s[1], folds_each=fe, writes=wf, folds=ff, flushed=X.ev, pending=left, seen=s)))
