"""p76 (container, cwd E-0128): trace set from calibration generations (CAL76A/B, fp32 state + W4 + K3, cap 16384).
usage: p76data.py <out prefix> <min_tokens> [max_rows]  -> <prefix>_traces.json / <prefix>_items.json (id = '<item id>#<k>'), prints stats."""
import json, sys, glob
pre, mn = sys.argv[1], int(sys.argv[2]); mx = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9; tm = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9   # tm = truncate generations to tm tokens
its = {x['id']: x for f in glob.glob('/SSD/actquant_rloop/E-0132/items/cal76[ab].json') for x in json.load(open(f))}
rows = [json.loads(l) for f in sorted(glob.glob('/SSD/actquant_rloop/E-0132/acc52/CAL76[AB]_pm.jsonl')) for l in open(f)]
import random
rows = sorted(rows, key=lambda r: (r['id'], r['k'])); random.Random(76).shuffle(rows)
tr, it = [], []
for r in rows:
    if r['n_gen'] < mn or len(tr) >= mx: continue
    i = r['id'] + '#%d' % r['k']
    tr.append(dict(id=i, n_in=r['n_in'], gen_ids=r['gen_ids'][:tm], item=r['id'], k=r['k'], finish=r['finish'])); it.append(dict(id=i, user=its[r['id']]['user']))
json.dump(tr, open(pre + '_traces.json', 'w')); json.dump(it, open(pre + '_items.json', 'w'))
L = [len(t['gen_ids']) for t in tr]
print('rows total', len(rows), 'kept', len(tr), 'tokens', sum(L), 'cap-hit', sum(t['finish'] != 'stop' for t in tr), 'bins 0-2K/2-8K/8-16K tokens',
      sum(min(l, 2048) for l in L), sum(max(0, min(l, 8192) - 2048) for l in L), sum(max(0, l - 8192) for l in L))
