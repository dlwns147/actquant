"""verify317.py SPEC [OUT] (container or host; numpy; step 317 e): bytes and KV widths at every token against the tables, never over the cap, every step of (width, slots) against OUT.s207.npz, by an own count:
 a FILL row   state = 96 + over the 384 pairs of value heads (2i, 2i + 1): c(wa) + c(wb) - 2 x 8 x 264 + 136 (sa + sb) + 256 max(sa, sb); a head goes to fewer bits (any slots in 0 1 3 8) or keeps its bits with fewer slots;
              the pairs that move at a token free bytes, each
 other rows   verify207.walk (264 B a queue entry)
+ the rule every row ran under = meta.wr; fill rows folded, their codes did not move between folds"""
import json, sys, numpy as np, mk179 as K9, verify207
from verify179 import grid


def walk(tab, k0, p, end, M, all_=True, every=True):
    """{n: (bytes, state bytes, KV widths)} of a fill row"""
    assert all(int(k) == 8 for k in k0)
    T = dict((n, e) for n, e in tab); assert len(T) == len(tab)
    w = [8] * 768; q = [8] * 768; u = [4] * 64; o = {}
    pair = lambda i: K9.c(w[2 * i]) + K9.c(w[2 * i + 1]) - 2 * 8 * 264 + 136 * (q[2 * i] + q[2 * i + 1]) + 256 * max(q[2 * i], q[2 * i + 1])
    P = [pair(i) for i in range(384)]; state = 96 + sum(P)
    for n in (range(p, end + 1) if every else grid(p, end)):
        e = T.pop(n, {}); assert set(e) <= {'v', 'l'}
        seen = set()
        for v, k, g in e.get('v', []):
            for h in g:
                assert h not in seen and v in (8, 6, 4, 3, 2) and k in (0, 1, 3, 8) and (v < w[h] or v == w[h] and k < q[h]), ('not a step down', n, h, (w[h], q[h]), (v, k))
                seen.add(h); w[h], q[h] = v, k
        for i in {h // 2 for h in seen}:
            a = pair(i); assert a < P[i], ('a pair frees no bytes', n, 2 * i); state += a - P[i]; P[i] = a
        for R, l, h, v in e.get('l', []): i = K9.num(R, l, h); assert v < u[i]; u[i] = v
        b = state + K9.WIN + K9.kvb(n // 128, u)
        if b > M: break
        o[n] = (b, state, [u.count(x) for x in (4, 3, 2)])
    assert not (all_ and T), 'entries after the end'
    return o


def main(spec, out=None):
    out = out or f'{K9.OUT}/{spec}.jsonl'; D = json.load(open(f'{K9.SP}/{spec}.json')); X = D['rows']
    q = np.load(out + '.j107.npz'); z = np.load(out + '.w179.npz'); L = q['ledger']; P = q['pw']; la_ = q['last']; G = [json.loads(l) for l in open(out)]; t = f = 0
    assert [x['rid'] for x in X] == q['rids'].tolist() == [g['rid'] for g in G]
    S = np.load(out + '.s207.npz'); assert S['k0'].tolist() == D['k0']; w = []
    want = {x['rid']: x['meta'].get('wr', 'each') for x in X}
    for r, x in enumerate(X):
        p = len(x['prompt_ids']); la = int(la_[r]); fill = want[x['rid']] == 'fill'
        g = (walk if fill else verify207.walk)(x['meta']['tab'], D['k0'], p, p + x['n_end'], x['meta']['M'], False)
        assert la in g and len(G[r]['gen']) == la - p + 1, (x['rid'], la, max(g))
        for n in range(p + 1, la + 1): assert L[r, n] == g[n][0] <= x['meta']['M'] and P[r, n, :3].tolist() == g[n][2], (x['rid'], n, int(L[r, n]), g[n]); t += 1
        full = int(z['full'][r]); end = G[r]['stopped'] or len(G[r]['gen']) == x['n_end']
        assert bool(full) == (not end) and (not full or full == la == max(g)), (x['rid'], 'end', full, la, max(g)); f += bool(full)
        w += [(r, n, h, b, k) for n, e in x['meta']['tab'] if n <= la for b, k, q_ in e.get('v', []) for h in q_]
    assert sorted(w) == sorted(map(tuple, S['steps'].tolist())), 'steps of heads are not the table'
    print(f'[verify317] {spec}: bytes (fill rows by pairs of slots) and KV widths = the table at all {t} row-tokens, never over the cap; {len(w)} steps of heads over (width, slots) as in the table; {f} of {len(X)} rows ended by full memory: PASS')
    if 'fill' not in want.values(): return print(f'[verify317] {spec}: no fill row: PASS')
    s = np.load(out + '.s300.npz'); got = dict(zip(s['rids'].tolist(), s['wr'].tolist()))
    assert got == want, ('rules run are not the spec\'s', {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v})
    assert int(s['folds']) > 0 and int(s['probe'][1]) == 0, ('folds, codes moved between folds', int(s['folds']), s['probe'].tolist())
    a = np.load(out + '.s317.npz')['steps']
    print(f'[verify317] {spec}: rows each / fill {list(want.values()).count("each")} / {list(want.values()).count("fill")} as the spec says, {int(s["folds"])} folds, {len(a)} steps of fill heads (slots only {int((a[:, 0] == a[:, 2]).sum())}): PASS')


if __name__ == '__main__': main(*sys.argv[1:3])
