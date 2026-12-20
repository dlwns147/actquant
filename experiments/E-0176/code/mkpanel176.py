"""E-0176 p1 step 1: freeze the diagnostic panel. Runs in aqrl_main (python3). Outcome-blind: no model output of any arm is read; MATH items are drawn by level from the E-0120 MATH-train pool,
ZebraLogic items are the fresh E-0176 generator output (seed 176003, grids stratified small -> 6x6, large grids are the naturally capped cases).
Freshness: ids not in used172.json, not in any id mentioned in E-0132..E-0175 files (cluster_ids176.json), not in the E-0169 / E-0172 manifests or E-0172 calibration prompts; normalised text not equal to any such item or public puzzle.
Shrink rule (frozen): if the preflight projects > 32 GPU-h, keep per stratum the first ceil(f * n_stratum) items by `rank`; seeds and the 16,384 cap are never cut.
usage: python mkpanel176.py"""
import json, re, random, hashlib, collections, os
X = '/SSD/actquant_rloop'; E = f'{X}/E-0176'; L = f'{E}/lock'; os.makedirs(L, exist_ok=True)
norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower()); h = lambda s: hashlib.sha256(norm(s).encode()).hexdigest()
U = set(json.load(open(f'{X}/E-0172/lock/used172.json'))) | set(json.load(open(f'{E}/lock/cluster_ids176.json')))
pool = json.load(open(f'{X}/E-0120/items/pool120.json')); pooli = {x['id']: x for x in pool}
M172 = json.load(open(f'{X}/E-0172/lock/MATH_MANIFEST172.json')); M169 = json.load(open(f'{X}/E-0169/p3/items_final/MATH_MANIFEST169.json'))
Z172 = json.load(open(f'{X}/E-0172/zebra/ZEBRA_MANIFEST172.json')); Z169 = json.load(open(f'{X}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'))
CAL = json.load(open(f'{X}/E-0172/p1cal/prompts512_172.json')); PUB = json.load(open(f'{X}/E-0172/zebra/public.json'))
prior_ids = U | {x['id'] for x in M172 + M169 + Z172 + Z169 + CAL}
prior_txt = {h(x['user']) for x in M172 + M169 + Z172 + Z169 + CAL} | {h(pooli[i]['user']) for i in prior_ids if i in pooli}
puz = lambda u: u.split('# Puzzle to Solve')[1].split('# Instruction')[0]
pub = {h(p['puzzle']) for p in PUB}; prior_puz = {h(puz(x['user'])) for x in Z172 + Z169}
# MATH
LEV = {'Level 1': 20, 'Level 2': 50, 'Level 3': 80, 'Level 4': 100, 'Level 5': 110}
rng = random.Random(176); math = []; seen = set(); drop = collections.Counter()
for lv, k in LEV.items():
    c = sorted((x for x in pool if x['level'] == lv), key=lambda x: x['id']); rng.shuffle(c); got = 0; r = 0
    for x in c:
        if x['id'] in prior_ids: drop['id_used'] += 1; continue
        t = h(x['user'])
        if t in prior_txt or t in seen: drop['text_dup'] += 1; continue
        if got == k: break
        seen.add(t); math.append(dict(id=x['id'], idx=x['idx'], user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], stratum=lv, rank=r, bench='math')); got += 1; r += 1
    assert got == k, (lv, got)
# Zebra
Z = json.load(open(f'{E}/zebra/ZEBRA_MANIFEST176.json')); bad = []
for x in Z:
    p = h(puz(x['user']))
    if x['id'] in prior_ids or h(x['user']) in prior_txt or p in pub or p in prior_puz: bad.append(x['id'])
assert not bad, bad
assert len({h(puz(x['user'])) for x in Z}) == len(Z)
def cls(s):
    n, m = map(int, s.split('*')); c = n * m
    return 'z_small(<=8)' if c <= 8 else 'z_mid(9-15)' if c <= 15 else 'z_large(>=16)'
rng2 = random.Random(176 + 1); byc = collections.defaultdict(list)
for x in sorted(Z, key=lambda x: x['id']): byc[x['subject']].append(x)
for s, v in byc.items():
    rng2.shuffle(v)
    for r, x in enumerate(v): x['stratum'] = s; x['rank'] = r; x['class'] = cls(s)
zeb = [x for s in sorted(byc) for x in byc[s]]
json.dump(math, open(f'{L}/panel_math176.json', 'w')); json.dump(zeb, open(f'{L}/panel_zebra176.json', 'w'))
sha = {f: hashlib.sha256(open(f'{L}/{f}', 'rb').read()).hexdigest() for f in ('panel_math176.json', 'panel_zebra176.json')}
ids = {i['id'] for i in math + zeb}
audit = dict(n_math=len(math), n_zebra=len(zeb), math_by_level=dict(collections.Counter(x['level'] for x in math)), zebra_by_grid=dict(collections.Counter(x['subject'] for x in zeb)), zebra_by_class=dict(collections.Counter(x['class'] for x in zeb)),
             prior_ids=len(prior_ids), prior_texts=len(prior_txt), dropped_while_sampling=dict(drop), id_overlap=len(ids & prior_ids), text_overlap=sum(h(x['user']) in prior_txt for x in math + zeb),
             zebra_puzzle_in_public=sum(h(puz(x['user'])) in pub for x in zeb), zebra_puzzle_in_E0169_E0172=sum(h(puz(x['user'])) in prior_puz for x in zeb), all_fresh=True, sha256=sha)
assert audit['id_overlap'] == 0 and audit['text_overlap'] == 0 and audit['zebra_puzzle_in_public'] == 0
json.dump(audit, open(f'{L}/freshness176.json', 'w'), indent=1); print(json.dumps(audit))
