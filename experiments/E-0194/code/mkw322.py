"""mkw322.py (host, numpy; owed 24): replay specs with rows E (exact), W, and one repeated G, Qwen3.5-4B, real gradual queues, cap .50, classes N4 ("4K") and N8 ("8K").
G = the settled rows s300gGN4_50 / s300gGN8_50 of q179c50V_fQ1..8 (step 317 e; state folded once in 9 writes, one greedy queue over state heads and KV units by our price a freed byte).
W = the same table, token for token, with only WHICH state head goes down next taken from GGA+PW's published head cost: E-0128/results/p52/calib152.npz 'cost' [768, widths 2 3 4 6 8 ..] (2610.39931 Eq. 8 as
calib152.py computes it; sched179.gga rebuilds the settled GGA+PW plan DB7 from it). Order = sched179.hull a head (G's served menu, cells_all.npz), next = least added cost for a byte freed. At each of G's tokens W steps
until its state holds no more bytes than G's (the rule of sol322c.follow), so it is below G's by less than one head's step. KV cuts are G's, same units, same tokens.
DIFFERS FROM NEMOTRON'S G2 (sol322c.follow with mk322g/mk322p): there gg is Eq. 8 summed over OUR folds of our codec on our own priced texts (hy322b.py). Here it is THEIR OWN calibration: their STEP-fitted codec, one
rounding of 64 snapshots from 32 WikiText-2 texts of 2,048 tokens, BF16 reference. No FP16 pivots and none of their static width plan: only their head order under G's byte schedule.
FROZEN RULE (12-31 06:31, before any output): W / G > 1 with the interval above 1 = our state-head price beats GGA's on Qwen in that setting; interval holding 1 = tied, told as tied; below 1 = GGA's is better.
Lead's forecast: 1.0 to 1.3, larger at 8K. Reader: readw322.py.
TEXTS: the 8 longest given texts of the 40 of step 317 e (chosen by length alone; G's whole reach lies inside each at both classes), the same 8 at both classes. All are zebra puzzles. None is a pricing text:
prices are on p300_*.npz rids (n..._E), GGA's cost on WikiText-2 (p52calib.sh, no --corpus).
ROWS: one part, 32 rows, 32 slots. The engine asks for groups of equal size and a row with meta.ref = 1 in each (refill235.py pair234): every group is E, WN4, WN8 and ONE repeated G row, N4 and N8 by turns over the
texts (so 8 G rows, not one). E carries ref = 1. The group name is kept: the KV 2-bit signs are drawn from it.
usage: mkw322.py [--dry]   (--dry writes nothing). Writes E-0191/specs/q179c50V_w322_1.json and ../info322w.json, both opened 'x'"""
import argparse, glob, json, os, numpy as np, sched179 as S, mk179 as K9, verify317 as V7

HERE = os.path.dirname(os.path.abspath(__file__))
GGA = os.path.join(HERE, '..', '..', 'E-0128', 'results', 'p52', 'calib152.npz')
NAME = 'q179c50V_w322_1'
K0 = [8] * 768
N = 8
CLS = ('N4', 'N8')


def gga_queue():
    """-> [(head, from width, to width)] in GGA's order"""
    z = np.load(GGA)
    w = z['widths'].tolist()
    assert w[:5] == S.W and z['cost'].shape == (768, len(w)) and z['names'].tolist() == list(range(24)) and set(z['H'].tolist()) == {32}, 'calib152.npz is not the table expected'
    c = z['cost'][:, :5].astype(float)
    assert np.isfinite(c).all() and (np.diff(c, axis=1) <= 0).all(), 'cost does not rise as the width falls'
    m = S.menu(os.path.join(HERE, 'cells_all.npz'), [])
    H = [S.hull(c[h], m[h]) for h in range(768)]
    q = np.zeros(768, int)
    r = np.array([(c[h, b] - c[h, a]) / (S.B[a] - S.B[b]) if H[h] else np.inf for h in range(768) for a, b in H[h][:1] or [(4, 4)]])
    O = []
    while np.isfinite(r).any():
        h = int(r.argmin())
        a, b = H[h][q[h]]
        O.append((h, S.W[a], S.W[b]))
        q[h] += 1
        r[h] = np.inf
        if q[h] < len(H[h]):
            a, b = H[h][q[h]]
            r[h] = (c[h, b] - c[h, a]) / (S.B[a] - S.B[b])
    return O


def follow(tab, O):
    """G's table -> W's table, and at every table token (G widths, W widths)"""
    g, w, i, T, trace = np.full(768, 8), np.full(768, 8), 0, [], []
    by = lambda v: sum(K9.c(int(x)) for x in v)
    bg, bw = by(g), by(w)
    for n, e in tab:
        assert set(e) <= {'v', 'l'}
        for v, k, hs in e.get('v', []):
            assert k == 8, 'G has 8 slots at every head'
            for h in hs:
                bg += K9.c(v) - K9.c(int(g[h]))
                g[h] = v
        new = {}
        while bw > bg:
            h, a, b = O[i]
            i += 1
            assert w[h] == a
            bw += K9.c(b) - K9.c(a)
            w[h] = b
            new[h] = b
        x = {}
        if new:
            x['v'] = [[u, 8, sorted(h for h, v in new.items() if v == u)] for u in (6, 4, 3, 2) if u in new.values()]
        if 'l' in e:
            x['l'] = e['l']
        if x:
            T.append([n, x])
        trace.append((n, g.copy(), w.copy(), bg, bw))
    return T, trace


def differ(g, w):
    """share of the bytes G freed that W did not free at the same head"""
    c = np.vectorize(K9.c)
    fg, fw = c(8) - c(g), c(8) - c(w)
    return 1 - np.minimum(fg, fw).sum() / max(fg.sum(), 1)


def main(dry):
    out = f'{K9.SP}/{NAME}.json'
    finfo = os.path.join(HERE, '..', 'info322w.json')
    if not dry:
        for f in (out, finfo):
            assert not os.path.exists(f), (f, 'is on file: nothing written')
    O = gga_queue()
    info = json.load(open(os.path.join(HERE, '..', 'info317e.json')))
    D = {b: json.load(open(f'{K9.SP}/q179c50V_fQ{b}.json')) for b in range(1, 9)}
    head = {k: v for k, v in D[1].items() if k != 'rows'}
    assert all({k: v for k, v in d.items() if k != 'rows'} == head for d in D.values()) and head['driver'] == 'joint300' and head['k0'] == K0
    R = {}
    for b, d in D.items():
        for x in d['rows']:
            R.setdefault(x['group'], {})[x['meta']['arm'][len('s300g'):]] = (b, x)
    pick = sorted(R, key=lambda g: (-len(R[g]['E'][1]['hist']), g))[:N]
    priced = {str(r).split('_')[0] for f in glob.glob(S.O + 'p300_*-*.npz') for r in np.load(f)['rids']}
    assert priced and not priced & set(pick), ('a replay text was priced', priced & set(pick))
    big = max(K9.c(a) - K9.c(b) for _, a, b in O)
    print(f'largest single step in GGA\'s queue: {big} B')
    print(f'{len(priced)} pricing texts (p300), none among the {N} replay texts; GGA cost: WikiText-2. {len(O)} steps in GGA\'s queue')
    rows, I, share = [], {}, {c: [] for c in CLS}
    for t, grp in enumerate(pick):
        b, E = R[grp]['E']
        assert os.path.exists(f'{K9.OUT}/q179c50V_fQ{b}.jsonl.sxe.npz') or os.path.exists(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_fQ{b}.jsonl.sxe.npz'), ('G is not on file', b)
        rows.append(dict(E, meta=dict(E['meta'], ref=1)))
        I[E['rid']] = info[E['rid']]
        print(f'{grp} ({E["meta"]["task"]} {E["meta"]["subject"]}), given text {len(E["hist"])} tokens, G rows on file in fQ{b}')
        for cl in CLS:
            _, x = R[grp][f'G{cl}_50']
            m = x['meta']
            assert x['hist'] == E['hist'] and x['prompt_ids'] == E['prompt_ids'] and m['wr'] == 'fill'
            p, L = len(x['prompt_ids']), x['n_end']
            M = S.cap(.5, cl, p) - 3840      # the planning cap (mk317e.py: less the fill rule's counters); meta.M of a replay row is a placeholder (2^40)
            T, trace = follow(m['tab'], O)
            assert [(n, e['l']) for n, e in T if 'l' in e] == [(n, e['l']) for n, e in m['tab'] if 'l' in e], 'KV cuts differ'
            end = p + min(info[x['rid']][0], L - 1)
            a, w = (V7.walk(tab, K0, p, p + L, M, False, every=True) for tab in (m['tab'], T))
            assert max(a) >= end and max(w) >= end, ('a ledger stops before G\'s reach', x['rid'], max(a), max(w), end)
            common = [n for n in a if n in w]
            dst = [w[n][1] - a[n][1] for n in common]
            assert max(dst) <= 0 and max(w[n][0] - M for n in w) <= 0 and all(w[n][2] == a[n][2] for n in common), ('plan check failed', x['rid'], max(dst))
            _, g, v, bg, bw = [s for s in trace if s[0] <= end][-1]
            mean = np.mean([differ(s[1], s[2]) for s in trace if s[0] <= end and (s[1] < 8).any()])
            d = differ(g, v)
            share[cl].append(d)
            hist = lambda u: {int(k): int((u == k).sum()) for k in (8, 6, 4, 3, 2)}
            print(f'  {cl}: state W - G bytes at every token in [{min(dst)}, {max(dst)}]; W total - planning cap ({M:,} B) <= {max(w[n][0] - M for n in w)}, G\'s <= {max(a[n][0] - M for n in a)}; KV same; head-steps unlike G\'s by bytes: {100 * d:.1f} % at G\'s end, {100 * mean:.1f} % mean over its steps; heads at another width than in G at the end: {100 * (g != v).mean():.1f} %')
            print(f'      end widths G {hist(g)} | W {hist(v)}')
            rid = x['rid'].replace('_300gG', '_300gW')
            assert rid != x['rid']
            rows.append(dict(x, rid=rid, meta=dict(m, tab=T, plan_M=int(M), arm=m['arm'].replace('s300gG', 's300gW'), by="owed 24: G's schedule and KV cuts, state heads in GGA+PW's order (calib152.npz cost)", price='calib152')))
            I[rid] = info[x['rid']]
            assert I[rid][1] == T[0][0] - p, 'first cut differs'
        _, x = R[grp][f'G{CLS[t % 2]}_50']
        rows.append(x)
        I[x['rid']] = info[x['rid']]
    assert len(rows) == 4 * N and len({r['rid'] for r in rows}) == len(rows)
    for cl in CLS:
        print(f'{cl}: head-steps unlike G\'s by bytes at the end, mean over texts {100 * np.mean(share[cl]):.1f} % [{100 * min(share[cl]):.1f}, {100 * max(share[cl]):.1f}]')
    print(f'{NAME}: {len(rows)} rows, {len(rows)} slots, longest text {max(len(r["hist"]) for r in rows)}')
    if dry:
        return print('dry: nothing written')
    json.dump(dict(head, mf=len(rows), rows=rows), open(out, 'x'))
    json.dump(I, open(finfo, 'x'))
    print(out, 'and', finfo, 'written')


if __name__ == '__main__':
    q = argparse.ArgumentParser()
    q.add_argument('--dry', action='store_true')
    main(q.parse_args().dry)
