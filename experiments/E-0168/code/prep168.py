"""E-0168 p2: NON-VERDICT item files for the smoke and the throughput measurement (never the verdict set).
MATH: E-0118 strata118 items that are in none of the E-0162 sets (math_A, math_B_extra_scored_only, math_Bplus_extra_E0132_p26_cells); bins 50/170/140/32 (only 654 non-set items exist; longer than set A's 140/690/219/55, so the throughput is conservative); random.Random(168001).
ZebraLogic: E-0156 zebra120 (0 of 120 in zebra_A, checked). RULER-hard: E-0106 raw items ru_vt@8k / ru_mk3@8k (first 2).
Writes /SSD/actquant_rloop/E-0168/items/{smoke_math,smoke_zebra,smoke_ruler,tp_mix512}.json and items_info.json."""
import json, random, collections
X = '/SSD/actquant_rloop'; O = X + '/E-0168/items'
s = json.load(open(X + '/E-0163/sets162.json'))
S = {x['id'] for k in ('math_A', 'math_B_extra_scored_only', 'math_Bplus_extra_E0132_p26_cells') for x in s[k]}; ZA = {x['id'] for x in s['zebra_A']}
st = json.load(open(X + '/E-0118/items/strata118.json'))['items']; free = [x for x in st if x['id'] not in S]
rng = random.Random(168001); sel = []
for b, n in (('2-4K', 50), ('4-8K', 170), ('8-12K', 140), ('12-16K', 32)):      # 392 math = 512 - 120 zebra
    sel += rng.sample([x for x in free if x['bin'] == b], n)
z = json.load(open(X + '/E-0156/items/zebra120.json')); assert not ({x['id'] for x in z} & ZA)
keep = lambda x: dict(id=x['id'], idx=x['idx'], user=x['user'], gold=x['gold'], level=x.get('level'), subject=x.get('subject'), bin=x.get('bin'), a0_len=x.get('a0_len'))
mix = [keep(x) for x in sel] + [dict(keep(x), bin='zebra') for x in z]
assert len({x['id'] for x in mix}) == 512 and not ({x['id'] for x in mix} & S) and not ({x['id'] for x in mix} & ZA)
json.dump(mix, open(O + '/tp_mix512.json', 'w'))
sm = min((x for x in sel if x['bin'] == '2-4K'), key=lambda x: x['a0_len']); json.dump([keep(sm)], open(O + '/smoke_math.json', 'w'))
zs = min(z, key=lambda x: len(x['user'])); json.dump([keep(zs)], open(O + '/smoke_zebra.json', 'w'))
R = X + '/work/rloop/experiments/E-0106/results/raw/items'
rl = json.load(open(R + '/ru_vt@8k.json'))[:1] + json.load(open(R + '/ru_mk3@8k.json'))[:1]
json.dump(rl, open(O + '/smoke_ruler.json', 'w'))
info = dict(math_bins=dict(collections.Counter(x['bin'] for x in sel)), n_free_math=len(free), smoke_math=sm['id'], smoke_math_a0_len=sm['a0_len'], smoke_zebra=zs['id'], smoke_ruler=[x['id'] for x in rl],
            overlap_with_sets=0, zebra_in_A=0)
json.dump(info, open(O + '/items_info.json', 'w'), indent=1); print(info)
