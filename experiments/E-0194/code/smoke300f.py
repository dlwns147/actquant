"""smoke300f.py [dir] (container or host; numpy; step 300): run s300f = free generation with the FILL rule beside X itself ('each') in one batch, 8 rows in 4 slots. -> 'smoke300f PASS' | 'smoke300f FAIL'
asked: every row ran to its end (or stopped); records finite; heads took the table's steps under both rules; folds under FILL; a fill row's text is no loop (share of different 8-token pieces >= half of its 'each' partner's)
told, not judged: where a pair's tokens part. Bytes, widths and rules against the spec: verify300.py, before this"""
import json, sys, numpy as np

O = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0194/b'
f = f'{O}/s300f_pk.jsonl'
A = [json.loads(l) for l in open(f)]
S = json.load(open('/SSD/actquant_rloop/E-0191/specs/s300f.json' if len(sys.argv) < 3 else sys.argv[2]))['rows']
bad = []
assert [x['rid'] for x in S] == [x['rid'] for x in A] and len(A) == 8, 'rows'
share = lambda g: len({tuple(g[i:i + 8]) for i in range(len(g) - 7)}) / max(1, len(g) - 7)
for x, y in zip(S, A):
    if not (len(y['gen']) == x['n_end'] or y['stopped']):
        bad.append(('a row ended early', x['rid'], len(y['gen']), x['n_end']))
    if not np.isfinite(np.array(y['st'], float)).all():
        bad.append(('a record is not finite', x['rid']))
G = {x['rid']: y['gen'] for x, y in zip(S, A)}
for r, g in G.items():
    if r.endswith('s300F'):
        e = G[r[:-1] + 'E']
        n = min(len(g), len(e))
        d = next((i for i in range(n) if g[i] != e[i]), n)
        print(f'[smoke300f] {r[:-6]}: {len(g)} tokens, fill and each part at token {d} of {n}; different 8-token pieces fill {share(g):.2f}, each {share(e):.2f}')
        if share(g) < .5 * share(e):
            bad.append(('the fill text repeats itself', r, round(share(g), 3), round(share(e), 3)))
z = np.load(f + '.s300.npz')
wr = {x['rid']: x['meta']['wr'] for x in S}
if dict(zip(z['rids'].tolist(), z['wr'].tolist())) != wr:
    bad.append(('rules run are not the spec\'s',))
steps = np.load(f + '.s207.npz')['steps']
n = {k: sum(int(s[0]) == i for s in steps for i, x in enumerate(S) if x['meta']['wr'] == k) for k in ('each', 'fill')}
if not (n['each'] > 0 and n['fill'] > 0 and int(z['folds']) > 0):
    bad.append(('steps of heads, folds', n, int(z['folds'])))
print(f'[smoke300f] steps of heads each / fill {n["each"]} / {n["fill"]}, folds of single heads {int(z["folds"])}, pending writes folded at width steps {int(z["flushed"])}')
for x in bad:
    print('[smoke300f]', x)
print('smoke300f', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
