"""E-0128 p35 step 1a (gs15 aqrl_main, cwd E-0128, plain python3): 64 candidate MATH-train calibration problems -> p35/items_cal.json.
Pool = E-0118 screen118 files (ids mathtrain|...). Excluded by id AND by problem text: every item in E-0132/items/*.json (p12 dev fresh120_p12, fresh120, p26_*, e137_*, smoke, zebra), E-0137/items/*.json, pilot118.json. Seeded shuffle (seed 35)."""
import json, glob, random, os
X = '/SSD/actquant_rloop'; ex_id, ex_tx = set(), set()
def walk(o):
    if isinstance(o, dict):
        if 'id' in o: ex_id.add(str(o['id']))
        for k in ('user', 'problem', 'question'):
            if isinstance(o.get(k), str): ex_tx.add(o[k].strip())
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
fs = glob.glob(f'{X}/E-0132/items/*.json') + glob.glob(f'{X}/E-0137/items/*.json') + glob.glob(f'{X}/E-0118/items/pilot118*.json') + glob.glob(f'{X}/E-0128/p26*/**/*.json', recursive=True)[:0]
for f in fs: walk(json.load(open(f)))
pool = []
for f in sorted(glob.glob(f'{X}/E-0118/items/screen118_*.json')): pool += json.load(open(f))
pool = [x for x in pool if x['id'].startswith('mathtrain|')]; n0 = len(pool)
pool = [x for x in pool if x['id'] not in ex_id and x['user'].strip() not in ex_tx]
random.Random(35).shuffle(pool); sel = pool[:64]; os.makedirs('p35', exist_ok=True)
json.dump(sel, open('p35/items_cal.json', 'w'))
print('excluded files', len(fs), 'excluded ids', len(ex_id), 'texts', len(ex_tx), 'pool', n0, '->', len(pool), 'selected', len(sel), sel[0]['id'])
assert all(x['id'] not in ex_id for x in sel)
