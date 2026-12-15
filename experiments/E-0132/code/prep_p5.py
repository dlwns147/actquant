"""E-0132 p5: ZebraLogic item set. Rule: (a) every 4..6 x 4..6 grid item (E-0099 rule) that NO arm ever generated on: pool111 (258, E-0111) minus the 152
'eligible111' items that E-0111 production ran = the 106 items A0-capped in the E-0111 screen (A0 only, never an arm of ours); E-0106's 100 excluded.
(b) the rest of the 120 = fillers drawn with random.Random(132005) from never-seen grids of sizes 3*6, 6*3, 5*3, 3*5 (not in the E-0099/E-0111 pools, not in used_scan).
idx = 30000 + parquet row (E-0111 convention). Writes items.json (ids + rule + seed) and fresh_zebra120.json (run125 item format)."""
import json, random, re, sys
import pyarrow.parquet as pq
D = '/SSD/actquant_rloop/E-0111'; OUT = sys.argv[1]
tab = pq.read_table(f'{D}/data/zebra_grid_test.parquet').to_pylist(); byrow = {r['id']: j for j, r in enumerate(tab)}
pool = json.load(open(f'{D}/items/pool111_zebra.json')); el = {i for i in json.load(open(f'{D}/items/eligible111.json')) if i.startswith('zebra')}
e106 = {x['id'] for x in json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))}
A = [x for x in pool if x['id'] not in el and x['id'] not in e106]; assert len(A) == 106, len(A)
scan = set()
for l in open(f'{D}/data/used_scan_gs15.txt'):
    m = re.search(r'"id": ?"zebra\|([^"]+)"', l)
    if m: scan.add('zebra|' + m.group(1))
seen = {x['id'] for x in pool} | e106 | scan
tpl_item = pool[0]; u0 = tpl_item['messages'][0]['content']; r0 = tab[byrow[tpl_item['id'].split('|', 1)[1]]]
def jt(r):
    n = int(r['size'].split('*')[0]); head = r['solution']['header']
    return json.dumps(dict(reasoning='___', solution={f'House {i + 1}': {c: '___' for c in head[1:]} for i in range(n)}), indent=4)
assert u0.count(r0['puzzle']) == 1 and u0.count(jt(r0)) == 1
TPL = u0.replace(r0['puzzle'], '{puzzle}').replace(jt(r0), '{json_template}')
def zitem(r, idx):
    return dict(id=f'zebra|{r["id"]}', doc=f'zebra|{r["id"]}', gold=dict(header=r['solution']['header'], rows=r['solution']['rows']), meta=dict(size=r['size']),
                messages=[dict(role='user', content=TPL.replace('{puzzle}', r['puzzle']).replace('{json_template}', jt(r)))], think=True, prefix='', idx=idx)
assert zitem(r0, tpl_item['idx'])['messages'] == tpl_item['messages']
cand = [(j, r) for j, r in enumerate(tab) if r['size'] in ('3*6', '6*3', '5*3', '3*5') and 'zebra|' + r['id'] not in seen]
fill = random.Random(132005).sample(cand, 14); F = [zitem(r, 30000 + j) for j, r in fill]
items = sorted(A + F, key=lambda x: x['id']); assert len(items) == 120 and len({x['id'] for x in items}) == 120 and not ({x['id'] for x in items} & (e106 | el))
run = [dict(id=x['id'], idx=x['idx'], user=x['messages'][0]['content'], gold=x['gold'], level='zebra', subject=x['meta']['size'], bench='zebra') for x in items]
json.dump(run, open(f'{OUT}/fresh_zebra120.json', 'w'))
json.dump(dict(rule=__doc__, seed=132005, n=120, group_A_a0_capped_screen_only=[x['id'] for x in A], group_B_fillers=[x['id'] for x in F], sizes={s: sum(x['meta']['size'] == s for x in items) for s in sorted({x['meta']['size'] for x in items})},
               candidates_for_fillers=len(cand), excluded_seen=len(seen)), open(f'{OUT}/items.json', 'w'), indent=1)
print('ok', len(items), len(cand), len(seen))
