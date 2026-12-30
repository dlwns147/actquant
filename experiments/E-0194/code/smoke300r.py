"""smoke300r.py ARM [dir] (container or host; numpy; step 300): run s300rARM (the rivals' state written by FILL, fillr300.py) against s300rARMv (the same rows on the present path). -> 'smoke300r ARM PASS' | '.. FAIL'
asked: every row ran to its end (or stopped) on both; records finite; folds under FILL; a fill row's text is no loop (share of different 8-token pieces >= half of its partner's)
told, not judged: where a pair's tokens part. Bytes and widths against the spec: ledger check of the run itself, before this"""
import json, sys, numpy as np

a = sys.argv[1]
O = sys.argv[2] if len(sys.argv) > 2 else '/SSD/actquant_rloop/E-0194/b'
S = json.load(open(f'/SSD/actquant_rloop/E-0191/specs/s300r{a}.json' if len(sys.argv) < 4 else sys.argv[3]))['rows']
F, V = ([json.loads(l) for l in open(f'{O}/s300r{a}{v}_pk.jsonl')] for v in ('', 'v'))
assert [x['rid'] for x in S] == [x['rid'] for x in F] == [x['rid'] for x in V], 'rows'
bad = []
share = lambda g: len({tuple(g[i:i + 8]) for i in range(len(g) - 7)}) / max(1, len(g) - 7)
for x, f, v in zip(S, F, V):
    for y, side in ((f, 'fill'), (v, 'present')):
        if not (len(y['gen']) == x['n_end'] or y['stopped']):
            bad.append(('a row ended early', side, x['rid'], len(y['gen']), x['n_end']))
        if not np.isfinite(np.array(y['st'], float)).all():
            bad.append(('a record is not finite', side, x['rid']))
    g, e = f['gen'], v['gen']
    n = min(len(g), len(e))
    d = next((i for i in range(n) if g[i] != e[i]), n)
    print(f'[smoke300r] {x["rid"]}: {len(g)} tokens, fill and present part at token {d} of {n}; different 8-token pieces fill {share(g):.2f}, present {share(e):.2f}')
    if share(g) < .5 * share(e):
        bad.append(('the fill text repeats itself', x['rid'], round(share(g), 3), round(share(e), 3)))
z = np.load(f'{O}/s300r{a}_pk.jsonl.s300.npz')
print(f'[smoke300r] folds of single heads {int(z["folds"])}, rows started {int(z["rows"])}, ring {int(z["ring_bytes"]):,} B a row')
if not (int(z['folds']) > 0 and int(z['ring_bytes']) == 1622016):
    bad.append(('folds, ring bytes', int(z['folds']), int(z['ring_bytes'])))
for x in bad:
    print('[smoke300r]', x)
print('smoke300r', a, 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
