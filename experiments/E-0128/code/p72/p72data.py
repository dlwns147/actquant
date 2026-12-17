"""p72 (container, cwd E-0128): token set from acc52 generations. usage: p72data.py <acc tag> <seeds comma> <out prefix> [max_items_per_seed]
writes <prefix>_traces.json / <prefix>_items.json (id = '<item id>#<k>')."""
import json, sys
tag, ks, pre = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3]
rows = [json.loads(l) for l in open(f'/SSD/actquant_rloop/E-0132/acc52/{tag}_pm.jsonl')]
its = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0132/items/fresh120_p12.json'))}
tr, it = [], []
for r in sorted(rows, key=lambda r: (r['k'], r['id'])):
    if r['k'] not in ks: continue
    i = r['id'] + '#%d' % r['k']; tr.append(dict(id=i, n_in=r['n_in'], gen_ids=r['gen_ids'], item=r['id'], k=r['k'], finish=r['finish'])); it.append(dict(id=i, user=its[r['id']]['user']))
json.dump(tr, open(pre + '_traces.json', 'w')); json.dump(it, open(pre + '_items.json', 'w')); print(len(tr), sum(len(t['gen_ids']) for t in tr))
