"""E-0159 parity aggregation: sum unequal / total over plans (and layers, already summed inside a file), max of max-rel. usage: agg159.py <variant> <json> [json ...]  (markdown to stdout)"""
import json, sys, collections
var = sys.argv[1]; files = sys.argv[2:]
A = collections.defaultdict(lambda: collections.defaultdict(lambda: dict(neq=0, tot=0, maxrel=0.0, maxabs=0.0))); H = collections.Counter(); used = []
for f in files:
    r = json.load(open(f)); O = r['out'].get(var)
    if O is None: continue
    used.append(f.split('/')[-1]); 
    for w, c in O['heads_per_width'].items(): H[w] += c
    for k, d in O.items():
        if isinstance(d, dict) and k != 'heads_per_width':
            for w, z in d.items():
                a = A[k][w]; a['neq'] += z['neq']; a['tot'] += z['tot']; a['maxrel'] = max(a['maxrel'], z['maxrel']); a['maxabs'] = max(a['maxabs'], z['maxabs'])
print('variant', var, 'files', used, 'heads (layer x head, summed over plans & layers):', dict(sorted(H.items(), key=lambda x: int(x[0]))))
WS = ['2', '3', '4', '6', '8']
def line(k, maxrel=True):
    if k not in A: return
    cells = []
    for w in WS:
        z = A[k].get(w)
        cells.append('-' if z is None else f"{z['neq']:,} / {z['tot']:,} ({100 * z['neq'] / max(z['tot'], 1):.2g} %)" + (f", max rel {z['maxrel']:.1e}" if maxrel and z['maxrel'] > 0 else ''))
    print('| ' + k + ' | ' + ' | '.join(cells) + ' |')
print('| check | ' + ' | '.join(w + '-bit' for w in WS) + ' |'); print('|' + '---|' * (len(WS) + 1))
for k in ('init_state', 'tile_ini', 'tile_codec', 'resync_codes', 'resync_rowfactor', 'resync_colfactor', 'resync_O', 'resync_state', 'resync_o'): line(k)
for ck in (1, 8, 64, 256, 1024, 2048):
    for kind in ('chain_codes', 'chain_O'): line(f'{kind}@{ck}')
line('chain_o')
print('queue bytes unequal (all plans): init', sum(json.load(open(f))['out'].get(var, {}).get('init_queue_unequal', 0) for f in files), 'resync', sum(json.load(open(f))['out'].get(var, {}).get('resync_queue_unequal', 0) for f in files))
