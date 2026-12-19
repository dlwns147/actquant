"""E-0168 p3: item manifests (runs in aqrl_main). MATH: stratified 930 of E-0162 set A (bins as in set A), excluding the 120 set-A items of the E-0163 serving smoke (mkitems163.py logic, seed 163);
ZebraLogic: all 546 of zebra_A (checked disjoint from the E-0156 120, the E-0163 smoke Zebra items); seeds 162001, 162002; RULER-hard: 12 cells x 50 items = the E-0108 production rows (prod/<cell>/A0.jsonl ids), 600."""
import json, random, hashlib, os, collections
X = '/SSD/actquant_rloop'; sets = json.load(open(f'{X}/E-0163/sets162.json')); A = {x['id']: x['bin'] for x in sets['math_A']}; assert len(A) == 1104
rng = random.Random(163); smoke = set()
for b, n in (('2-4K', 15), ('4-8K', 75), ('8-12K', 24), ('12-16K', 6)):
    ids = sorted(i for i, bb in A.items() if bb == b); smoke |= set(rng.sample(ids, n))
assert len(smoke) == 120
cnt = collections.Counter(A.values()); avail = collections.Counter(b for i, b in A.items() if i not in smoke)
tot = sum(avail.values()); want = 930; q = {b: want * avail[b] / tot for b in avail}; alloc = {b: int(q[b]) for b in q}
for b in sorted(q, key=lambda b: -(q[b] - alloc[b])):
    if sum(alloc.values()) < want: alloc[b] += 1
assert sum(alloc.values()) == want and all(alloc[b] <= avail[b] for b in alloc)
rs = random.Random(168); sel = []
for b in ('2-4K', '4-8K', '8-12K', '12-16K'):
    ids = sorted(i for i, bb in A.items() if bb == b and i not in smoke); sel += rs.sample(ids, alloc[b])
sel = sorted(sel); Z = sets['zebra_A']; zid = [z['id'] for z in Z]; assert len(zid) == 546
z120 = {x['id'] for x in json.load(open(f'{X}/E-0156/items/zebra120.json'))}; assert not (set(zid) & z120)
def dims(g): a, b = g.replace('x', '*').split('*'); return int(a), int(b)
grid = collections.Counter(z['grid'] for z in Z); both46 = sum(1 for z in Z if all(4 <= d <= 6 for d in dims(z['grid'])))
room = sum(1 for z in Z if z['grid'].replace('x', '*') in ('3*5', '3*6', '5*3', '6*3'))
ru = {}
for t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2'):
    for L in ('8k', '16k', '32k'):
        c = f'{t}@{L}'; ru[c] = [json.loads(l)['id'] for l in open(f'{X}/E-0108/prod/{c}/A0.jsonl')]; assert len(ru[c]) == 50
out = dict(math=dict(ids=sel, n=len(sel), alloc_by_bin=alloc, set_A_by_bin=dict(cnt), excluded_e0163_smoke=sorted(smoke), seed_select=168),
           zebra=dict(ids=zid, n=len(zid), by_grid=dict(grid), grids_both_dims_4_6=both46, in_room_grids_3x5_3x6_5x3_6x3=room, disjoint_from_E0156_zebra120=True),
           seeds=[162001, 162002], ruler_hard=dict(cells=ru, n=sum(len(v) for v in ru.values())), source='E-0162 sets162.json (sha256 %s)' % hashlib.sha256(open(f'{X}/E-0163/sets162.json', 'rb').read()).hexdigest())
s = json.dumps(out, indent=1, sort_keys=True); os.makedirs(f'{X}/E-0168/p3', exist_ok=True); open(f'{X}/E-0168/p3/manifests.json', 'w').write(s); print(hashlib.sha256(s.encode()).hexdigest())
print('math', len(sel), alloc, 'zebra', len(zid), 'both46', both46, 'room', room, 'ruler', out['ruler_hard']['n'])
