"""E-0163 B3 serving smoke items: 120 MATH set-A items (stratified by length bin as in set A: 140/690/219/55 of 1,104 -> 15/75/24/6, seed 163) + the 120 ZebraLogic items of E-0156. Prompts from E-0120 pool120.json (all 1,104 set-A ids with 'user')."""
import json, random
X = '/SSD/actquant_rloop'
sets = json.load(open(f'{X}/E-0163/sets162.json')); A = {x['id']: x['bin'] for x in sets['math_A']}
pool = {x['id']: x for x in json.load(open(f'{X}/E-0120/items/pool120.json'))}
rng = random.Random(163); out = []
for b, n in (('2-4K', 15), ('4-8K', 75), ('8-12K', 24), ('12-16K', 6)):
    ids = sorted(i for i, bb in A.items() if bb == b); out += [pool[i] for i in rng.sample(ids, n)]
z = json.load(open(f'{X}/E-0156/items/zebra120.json'))
items = out + z
json.dump(items, open(f'{X}/E-0163/smoke/items_serving.json', 'w')); json.dump(items[:1], open(f'{X}/E-0163/smoke/items_1.json', 'w'))
print(len(out), len(z), len(items), len({x['id'] for x in items}))
