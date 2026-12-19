"""E-0169 p3: fresh MATH manifest (930), accuracy-blind (only the A0 length row: stopped or not, n_gen; never right or wrong). Runs in aqrl_main.
Candidates: (a) the 54 set-A items nobody used (E-0162 set A 1,104 minus the 930 of E-0168 minus the 120 E-0163 serving-smoke items minus every id in the used universe: used169.json),
(b) the E-0118-unscreened MATH-train pool items (positions 4200-6981 of the locked remaining list) screened here with the same A0 model, settings and stopping rule (seed 118000 + idx, k 0, cap 16,384).
Bins as E-0118 strata (2-4K [2048,4096), 4-8K, 8-12K, 12-16K [12288,16384); capped rows and n_gen < 2048 are outside). Allocation = the E-0168 manifest (118 / 581 / 184 / 47).
Rule: all leftover set-A items first; then per bin the remaining quota from the new strata items in a seeded shuffle (random.Random(172) over id-sorted candidates); a candidate is dropped if its
normalised problem text equals that of any used item. A bin that cannot be filled is reported as short, never filled from another bin.
usage: python mathman169.py <p3_dir> <out_dir>"""
import json, sys, glob, random, re, collections, hashlib
P, OUT = sys.argv[1:3]; X = '/SSD/actquant_rloop'
U = set(json.load(open(f'{OUT}/used172.json'))); S = json.load(open(f'{X}/E-0163/sets162.json')); A = {x['id']: x['bin'] for x in S['math_A']}
m168 = json.load(open(f'{X}/E-0168/items/MATH_MANIFEST.json')); alloc = collections.Counter(x['bin'] for x in m168); assert sum(alloc.values()) == 930
norm = lambda s: re.sub(r'\s+', ' ', s.strip().lower())
strata = {x['id']: x for x in json.load(open(f'{X}/E-0118/items/strata118.json'))['items']}
pool = json.load(open(f'{X}/E-0120/items/pool120.json')); pooli = {x['id']: x for x in pool}
used_txt = {norm(pooli[i]['user']) for i in U if i in pooli} | {norm(x['user']) for x in m168}
used_txt |= {norm(x['user']) for x in json.load(open('/SSD/actquant_rloop/E-0169/p3/items_final/MATH_MANIFEST169.json'))}
# new screen rows
R = {}
for f in sorted(glob.glob(f'{P}/screen/A0_s*_pm.jsonl')):
    for l in open(f): r = json.loads(l); R[r['id']] = r
SCR = {x['id']: x for x in json.load(open(f'{P}/items/screen118_4200_6981.json'))}
B = [(2048, 4096, '2-4K'), (4096, 8192, '4-8K'), (8192, 12288, '8-12K'), (12288, 16384, '12-16K')]
cnt = collections.Counter(); new = []
for i, r in R.items():
    if r['hit_cap']: cnt['capped'] += 1; continue
    b = next((n for lo, hi, n in B if lo <= r['n_gen'] < hi), None)
    if b is None: cnt['<2K'] += 1; continue
    cnt[b] += 1; x = SCR[i]; new.append(dict(id=i, idx=str(x['idx']), user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], bin=b, a0_len=r['n_gen'],
                                            history='E-0169 p3 A0 length-screen row only (E-0118-unscreened MATH-train pool item, not drawn by E-0169); never scored, chosen on, calibrated or smoked'))
left = [i for i in A if i not in U]; assert all(i in strata for i in left)
sel = []; hist = {}
for i in sorted(left):
    x = strata[i]; sel.append(dict(id=i, idx=str(x['idx']), user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], bin=x['bin'], a0_len=x['a0_len'],
                                  history='E-0118 A0 length-screen row only (E-0162 set A leftover); never scored, chosen on, calibrated or smoked'))
rng = random.Random(172); short = {}; dropped_dup = 0
for _, _, b in B:
    have = [x for x in sel if x['bin'] == b]; q = alloc[b] - len(have); assert q >= 0
    cand = sorted((x for x in new if x['bin'] == b and x['id'] not in U), key=lambda x: x['id'])
    ok = []
    for x in cand:
        if norm(x['user']) in used_txt: dropped_dup += 1; continue
        ok.append(x)
    rng.shuffle(ok); take = ok[:q]; sel += take
    if len(take) < q: short[b] = q - len(take)
    print(b, 'alloc', alloc[b], 'leftover set A', len(have), 'new candidates', len(cand), 'taken', len(take), 'short', short.get(b, 0))
sel.sort(key=lambda x: int(x['idx']))
json.dump(sel, open(f'{OUT}/MATH_MANIFEST172.json', 'w'))
sha = hashlib.sha256(open(f'{OUT}/MATH_MANIFEST172.json', 'rb').read()).hexdigest()
info = dict(n=len(sel), by_bin=dict(collections.Counter(x['bin'] for x in sel)), short=short, screen_counts=dict(cnt), screened_rows=len(R), screen_items=len(SCR), dropped_text_dup=dropped_dup, leftover_set_A=len(left),
            by_level=dict(collections.Counter(x['level'] for x in sel)), by_subject=dict(collections.Counter(x['subject'] for x in sel)), sha256=sha,
            e0168_by_level=dict(collections.Counter(x['level'] for x in m168)), e0168_by_subject=dict(collections.Counter(x['subject'] for x in m168)),
            mean_a0_len_new=sum(x['a0_len'] for x in sel) / max(1, len(sel)), mean_a0_len_e0168=sum(strata[x['id']]['a0_len'] for x in m168 if x['id'] in strata) / max(1, sum(1 for x in m168 if x['id'] in strata)))
json.dump(info, open(f'{OUT}/mathman172_info.json', 'w'), indent=1); print(json.dumps(info))
