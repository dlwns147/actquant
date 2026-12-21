"""E-0187 stage-2 item audit (CPU, stdlib only, rerunnable): which MATH-train / ZebraLogic items were already used for any selection, tuning or
development reading, and a FRESH frozen item set drawn from the SAME sources as the E-0178 730 MATH / 546 Zebra sets.

Identity key: the project item id (`mathtrain|<subject>|<row in the hendrycks_math train arrow file of that subject>`; `zebra|<generator id>`),
cross-checked by sha256 of the whitespace-normalised, lower-cased `user` text (MATH: problem + boxed suffix, exactly what ids_of() tokenises).

MATH pool (= the source of MATH_MANIFEST169, parent of PoC 200 + conf 730, and of MATH_MANIFEST172):
  E-0120 pool120 (MATH TRAIN, boxed gold, all levels, minus pre-E-0120 uses) items that have an accuracy-blind A0 length-screen row
  (E-0118 rows -> strata118.json; E-0169 p3 rows -> screen_A0_lengths.json) that STOPPED with n_gen in [2048, 16384): bins 2-4K/4-8K/8-12K/12-16K.
Zebra pool: generated puzzles (gen_zebra169.py, E-0168 grid mix) - every generated set ever written is listed below and every one was scored.
Used = any id in a scored / selection / calibration / smoke / panel file (see SOURCES) UNION every mathtrain|/zebra| id found in any json/jsonl of
E-0170..E-0188 (data store + repo records), minus pure listings (pool / screen / strata files). Fresh = pool - used - text duplicates of used items.
usage: python3 items187.py [--write]"""
import json, os, re, sys, hashlib, random, collections

DS = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'          # = container /SSD/actquant_rloop
RX = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'
OUT = f'{RX}/E-0187/results/items_stage2.json'
SEED = 187                                                     # random.Random(SEED) over id-sorted candidates per bin
TARGET_M, TARGET_Z = 730, 546
BINS = [(2048, 4096, '2-4K'), (4096, 8192, '4-8K'), (8192, 12288, '8-12K'), (12288, 16384, '12-16K')]
norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower())
th = lambda s: hashlib.sha256(norm(s).encode()).hexdigest()
J = lambda p: json.load(open(p))
ids_of = lambda L: {x['id'] for x in L}


def jsonl_ids(p):
    out = set()
    for l in open(p):
        r = json.loads(l); m = r.get('meta') or {}
        i = r.get('id') or r.get('item') or m.get('item')
        if i: out.add(i)
    return out


def bin_of(n):
    return next((b for lo, hi, b in BINS if lo <= n < hi), None)


# ------------------------------------------------------------------ item files
pool = J(f'{RX}/E-0120/results/gs15/items/pool120.json'); P = {x['id']: x for x in pool}
M169 = J(f'{DS}/E-0169/p3/items_final/MATH_MANIFEST169.json'); Z169 = J(f'{DS}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json')
M172 = J(f'{DS}/E-0172/lock/MATH_MANIFEST172.json'); Z172 = J(f'{RX}/E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json')
M176 = J(f'{RX}/E-0176/results/lock/panel_math176.json'); Z176 = J(f'{RX}/E-0176/results/lock/panel_zebra176.json')
M168 = J(f'{DS}/E-0168/items/MATH_MANIFEST.json'); Z168 = J(f'{DS}/E-0168/items/ZEBRA_MANIFEST.json')
POC200 = J(f'{DS}/E-0180/poc/math200.json'); Z150 = J(f'{DS}/E-0180/poc/zebra150.json')
U172 = set(J(f'{DS}/E-0172/lock/used172.json'))
m730 = jsonl_ids(f'{RX}/E-0181/results/poc730/scored.jsonl'); m200_181 = jsonl_ids(f'{RX}/E-0181/results/poc/scored.jsonl')
dev_m = jsonl_ids(f'{DS}/E-0185/ana/dev/rows_HXR0_math.jsonl'); dev_z = jsonl_ids(f'{DS}/E-0185/ana/dev/rows_HXR0_zebra.jsonl')
z546_183 = jsonl_ids(f'{DS}/E-0183/score/HX1017_zebra546.jsonl'); m200_183 = jsonl_ids(f'{DS}/E-0183/score/HX1017_math200.jsonl')
p184 = {k: ids_of(J(f'{DS}/E-0184/results/{k}.json')) for k in ('panel184', 'paneld1', 'panelq184')}
# consistency of the derived sets
assert ids_of(POC200) == m200_181 == m200_183 == dev_m and not (ids_of(POC200) & m730) and ids_of(POC200) | m730 == ids_of(M169), 'PoC200/730 != split of 930'
assert ids_of(Z150) == dev_z and z546_183 == ids_of(Z169)

SOURCES = [  # (name, experiment, path(s), ids, role)
    ('used172_universe', 'E-0162..E-0171', f'{DS}/E-0172/lock/used172.json', U172, 'used-id universe of E-0172 (E-0162 recount U_ids + every id in scoring/smoke/calibration/item files E-0132..E-0171); includes E-0168 and E-0169 manifests'),
    ('E-0168_manifests', 'E-0168', f'{DS}/E-0168/items/{{MATH,ZEBRA}}_MANIFEST.json', ids_of(M168 + Z168), 'E-0168 verdict (MATH set A 930, public Zebra set A 546)'),
    ('MATH_MANIFEST169', 'E-0169/E-0173/E-0175', f'{DS}/E-0169/p3/items_final/MATH_MANIFEST169.json', ids_of(M169), 'E-0169 8-arm verdict x2 seeds; rescored E-0173 (quad/nearest) and E-0175 (sr/weyl) - selection evidence; parent of PoC200 + 730'),
    ('ZEBRA_MANIFEST169', 'E-0169/E-0173/E-0175/E-0178/E-0181/E-0183', f'{DS}/E-0169/p3/items_final/ZEBRA_MANIFEST169.json', ids_of(Z169), 'E-0169 verdict; E-0173/E-0175 scoring; = the 546 Zebra of E-0178 conf (B2 rejection), E-0181 codec eval, E-0183 HX1017/B2T'),
    ('E-0178_poc_math200', 'E-0178/E-0180/E-0181/E-0183/E-0185', f'{DS}/E-0180/poc/math200.json (gs15 /SSD/actquant_rloop/E-0178/poc/math200.json)', ids_of(POC200), 'E-0178 PoC (B2 pick), E-0180 PoC, E-0181 PoC reject, E-0183 dev, E-0185 dev verdict'),
    ('E-0178_conf_math730', 'E-0178/E-0181', f'{RX}/E-0181/results/poc730/scored.jsonl (gs15 /SSD/actquant_rloop/E-0178/conf/math730.json)', m730, 'E-0178 confirmation (B2 rejection), E-0181 codec evaluation (F5 non-inferiority)'),
    ('E-0180_poc_zebra150', 'E-0180/E-0183/E-0185', f'{DS}/E-0180/poc/zebra150.json', ids_of(Z150), 'E-0180 PoC, E-0183 dev, E-0185 dev verdict (subset of ZEBRA_MANIFEST169)'),
    ('MATH_MANIFEST172', 'E-0172/E-0177', f'{DS}/E-0172/lock/MATH_MANIFEST172.json', ids_of(M172), 'E-0177 verdict (Eq. 8 DP vs GGA/STEP/PACE), 2 seeds - selection evidence, used once'),
    ('ZEBRA_MANIFEST172', 'E-0172/E-0177', f'{RX}/E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json', ids_of(Z172), 'E-0177 verdict, 2 seeds - used once'),
    ('E-0176_panel', 'E-0176/E-0184', f'{RX}/E-0176/results/lock/panel_{{math,zebra}}176.json', ids_of(M176 + Z176), 'E-0176 2x2 restore diagnostic (scored p5); E-0184 panel184 drew 16+15 of it'),
    ('E-0184_panels', 'E-0184', f'{DS}/E-0184/results/{{panel184,paneld1,panelq184}}.json', set().union(*p184.values()), 'E-0184 diagnostic panels'),
]

# ------------------------------------------------------------------ scan of later records (E-0170..E-0188), ids anywhere in json/jsonl
PAT = re.compile(r'"((?:mathtrain|zebra)\|[^"]+)"'); LISTING = re.compile(r'screen|pool120|strata|sets162|src162|cluster_ids')
scan = collections.defaultdict(set)
for root0 in [f'{b}/E-{n:04d}' for b in (DS, RX) for n in range(170, 189)]:
    for root, dirs, files in os.walk(root0):
        dirs[:] = [d for d in dirs if d not in ('triton', 'vllm_cache', '__pycache__', 'models', 'venvs')]
        for f in files:
            if not f.endswith(('.json', '.jsonl')) or LISTING.search(f): continue
            p = os.path.join(root, f)
            try:
                if os.path.getsize(p) > 3e8: continue
                for m in PAT.finditer(open(p, errors='ignore').read()): scan[p].add(m.group(1))
            except OSError: continue
scan_ids = set().union(*scan.values()) if scan else set()
SOURCES.append(('scan_E0170_E0188', 'E-0170..E-0188', f'{DS}/E-01{{70..88}}/**, {RX}/E-01{{70..88}}/** (*.json, *.jsonl; listings excluded)', scan_ids,
                f'every mathtrain|/zebra| id in {len(scan)} later files (safety net)'))

used = set().union(*(s[3] for s in SOURCES)); used_m = {i for i in used if i.startswith('mathtrain|')}; used_z = {i for i in used if i.startswith('zebra|')}
# text of used items (ids we can resolve)
TXT = {x['id']: x['user'] for x in pool + M168 + M169 + M172 + M176 + Z168 + Z169 + Z172 + Z176}
used_txt = {th(TXT[i]) for i in used if i in TXT}
# non-MATH-train prompts read in E-0182..E-0187 development (DeepScaleR / struct): text check only
for f in (f'{RX}/E-0185/results/prompts_c/math.json', f'{RX}/E-0185/results/prompts_d/struct.json', f'{RX}/E-0185/results/prompts_c/struct.json',
          f'{DS}/E-0172/p1cal/prompts512_172.json'):
    if os.path.exists(f): used_txt |= {th(x['user']) for x in J(f) if isinstance(x, dict) and 'user' in x}

# ------------------------------------------------------------------ MATH pool and fresh
a0 = {}
for x in J(f'{DS}/E-0118/items/strata118.json')['items']: a0[x['id']] = ('E-0118', int(x['a0_len']), False)
for r in J(f'{RX}/E-0169/results/lock/screen_A0_lengths.json'): a0[r['id']] = ('E-0169p3', int(r['n_gen']), bool(r['hit_cap']))
poolM = {i: (src, n, bin_of(n)) for i, (src, n, cap) in a0.items() if not cap and bin_of(n) and i in P}
assert ids_of(M169) <= set(poolM) and ids_of(M172) <= set(poolM)
fresh_cand = sorted(i for i in poolM if i not in used_m and th(P[i]['user']) not in used_txt)
dropped_txt = sorted(i for i in poolM if i not in used_m and th(P[i]['user']) in used_txt)
bin730 = collections.Counter(next(x['bin'] for x in M169 if x['id'] == i) for i in m730)


def rec_m(i, src):
    x = P[i]; s, n, b = poolM[i]
    return dict(id=i, idx=str(x['idx']), user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], bin=b, a0_len=n, a0_screen=s, source=src)


# stratified draw to the 730 bin mix (proportional allocation of min(target, available) per bin; never fill a bin from another)
rng = random.Random(SEED); byb = collections.defaultdict(list)
for i in fresh_cand: byb[poolM[i][2]].append(i)
fresh_m = []; short_m = {}
for _, _, b in BINS:
    c = sorted(byb[b]); rng.shuffle(c); q = bin730[b]; take = c[:q]; fresh_m += take
    if len(take) < q: short_m[b] = q - len(take)
fresh_m.sort(key=lambda i: int(P[i]['idx']))
# development-evidence fill per bin (separate list): least-used first = MATH_MANIFEST172 (E-0177 only), then the 730 (E-0169/73/75 + E-0178 conf + E-0181)
fill_m = []
for _, _, b in BINS:
    need = short_m.get(b, 0)
    for tier, L in (('MATH_MANIFEST172 (E-0177 verdict only)', sorted(x['id'] for x in M172 if x['bin'] == b)),
                    ('E-0178 conf 730 (E-0169/E-0173/E-0175 scoring, E-0178 B2 rejection, E-0181 codec eval)', sorted(i for i in m730 if poolM[i][2] == b))):
        if need <= 0: break
        L = list(L); rng.shuffle(L); t = L[:need]; need -= len(t); fill_m += [dict(rec_m(i, tier), tier=tier) for i in t]
# ------------------------------------------------------------------ Zebra
gen_sets = {'ZEBRA_MANIFEST169': Z169, 'ZEBRA_MANIFEST172': Z172, 'E-0176 panel (ZEBRA_MANIFEST176 subset; full file gs15 only)': Z176}
poolZ = set().union(*(ids_of(v) for v in gen_sets.values()))
fresh_z = sorted(i for i in poolZ if i not in used_z)
mix = collections.Counter(x['subject'] for x in Z169)
assert collections.Counter(x['subject'] for x in Z172) == mix
fill_z = []
rng_z = random.Random(SEED + 1)
for tier, L in (('ZEBRA_MANIFEST172 (E-0177 verdict only)', Z172),):
    fill_z += [dict(id=x['id'], idx=x['idx'], subject=x['subject'], gold=x['gold'], user=x['user'], tier=tier) for x in L]
fill_z = fill_z[:TARGET_Z - len(fresh_z)]

sha = lambda L: hashlib.sha256(json.dumps(sorted(L)).encode()).hexdigest()
res = dict(
    experiment='E-0187', purpose='stage-2 accuracy verdict item audit (Q9+quad vs HX1017+quad, Qwen3.5-4B, free generation, cap 16,384)', script='experiments/E-0187/code/items187.py',
    id_key='item id (mathtrain|<subject>|<row in hendrycks_math train arrow of that subject>; zebra|<generator id>); cross-checked by sha256 of whitespace-normalised lower-cased user text',
    provenance=[dict(name=n, experiment=e, path=p, count=len(s), n_math=sum(i.startswith('mathtrain|') for i in s), n_zebra=sum(i.startswith('zebra|') for i in s), role=r) for n, e, p, s, r in SOURCES],
    scan_files=len(scan), checks=dict(poc200_plus_730_eq_930=True, zebra150_subset_546=True, e0183_e0185_dev_eq_e0180_poc=True),
    pool=dict(math=dict(definition='E-0120 pool120 (MATH train, boxed gold) items with an accuracy-blind A0 length row (E-0118 strata118 / E-0169 p3 screen_A0_lengths, '
                                   'gen118 A0 bf16 KV + fp32 state, seed 118000+idx, cap 16,384) that stopped with n_gen in [2048,16384); bins 2-4K/4-8K/8-12K/12-16K '
                                   '(= source of MATH_MANIFEST169 -> PoC200 + conf730, and of MATH_MANIFEST172)',
                          size=len(poolM), by_bin=dict(collections.Counter(v[2] for v in poolM.values())), by_screen=dict(collections.Counter(v[0] for v in poolM.values())),
                          pool120_size=len(pool), screened_rows=len(a0)),
              zebra=dict(definition='generated ZebraLogic (gen_zebra169.py public clue grammar, z3-unique, E-0168 grid mix of 23 grids, E-0168 prompt template); '
                                    'the public 1,000 are all used (E-0162/E-0168). Every generated set on record: ' + ', '.join(f'{k} {len(v)}' for k, v in gen_sets.items()),
                         size=len(poolZ), grid_mix_546=dict(sorted(mix.items())))),
    used=dict(math_union=len(used_m), zebra_union=len(used_z), math_in_pool=len(set(poolM) & used_m), zebra_in_pool=len(poolZ & used_z),
              per_source={n: dict(math=sum(i.startswith('mathtrain|') for i in s), zebra=sum(i.startswith('zebra|') for i in s),
                                  math_in_pool=len(s & set(poolM)), zebra_in_pool=len(s & poolZ)) for n, _, _, s, _ in SOURCES},
              text_dup_dropped=dropped_txt, used_math_sha256=sha(used_m), used_zebra_sha256=sha(used_z)),
    selection=dict(seed=SEED, rule='per length bin: random.Random(187) shuffle of id-sorted fresh candidates, take the 730-set bin count; a bin that cannot be filled is short '
                                   '(never filled from another bin); fill = development evidence, least-used tier first (MATH_MANIFEST172, then conf730), same bin, same rng',
                   target=dict(math=TARGET_M, zebra=TARGET_Z), math730_bins=dict(bin730), fresh_math_by_bin=dict(collections.Counter(poolM[i][2] for i in fresh_m)),
                   fresh_candidates_by_bin={b: len(byb[b]) for _, _, b in BINS}, short_math=short_m),
    fresh_math=[rec_m(i, 'fresh') for i in fresh_m], fresh_math_n=len(fresh_m), fresh_math_ids_sha256=sha(fresh_m),
    fresh_zebra=fresh_z, fresh_zebra_n=len(fresh_z), fresh_zebra_ids_sha256=sha(fresh_z),
    zebra_fresh_recipe=('no fresh generated puzzle exists on record: generate in the container (vllm venv has z3 4.15.4) with the E-0172 command and a new seed, '
                        "E169_MULT='{\"not_in\":2.6,\"same\":0.85,\"left_direct\":0.8,\"right_some\":1.35,\"between2\":0.7,\"between1\":0.9}' "
                        'python gen_zebra169.py templates.json mix546.json gen.json 187003; python3 build_zebra_items169.py <dir> (needs public.json, tpl.json from '
                        'E-0172/zebra on gs15; templates.json = experiments/E-0169/results/lock/templates.json; mix546.json = grid_mix_546 above); then re-run this audit '
                        '(id + prompt + puzzle text vs all used) before freezing'),
    devfill_math=fill_m, devfill_math_n=len(fill_m), devfill_math_ids_sha256=sha([x['id'] for x in fill_m]),
    devfill_zebra=fill_z, devfill_zebra_n=len(fill_z), devfill_zebra_ids_sha256=sha([x['id'] for x in fill_z]),
    prompt_builder='mkspecs185.ids_of(tok, x): tok.apply_chat_template([{"role":"user","content":x["user"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True) '
                   '-> tok(..., add_special_tokens=False).input_ids, tok = /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; row seed 162001 + int(idx) as mkspecs185.dev; '
                   'items need id, idx, user, gold (+ task). MATH user = problem + "\\nPlease reason step by step, and put your final answer within \\\\boxed{}." (pool120 form, byte-equal to MATH_MANIFEST169 rows).',
)
print(json.dumps(dict(provenance=[(p['name'], p['n_math'], p['n_zebra']) for p in res['provenance']], scan_files=len(scan),
                      used_math=len(used_m), used_zebra=len(used_z), pool_math=len(poolM), pool_math_by_bin=res['pool']['math']['by_bin'], pool_zebra=len(poolZ),
                      fresh_candidates_by_bin=res['selection']['fresh_candidates_by_bin'], math730_bins=dict(bin730), fresh_math=len(fresh_m),
                      fresh_math_by_bin=res['selection']['fresh_math_by_bin'], short=short_m, text_dup_dropped=len(dropped_txt),
                      fresh_zebra=len(fresh_z), devfill_math=len(fill_m), devfill_math_tiers=dict(collections.Counter(x['tier'][:17] for x in fill_m)), devfill_zebra=len(fill_z),
                      sha=dict(fresh_math=res['fresh_math_ids_sha256'][:16], devfill_math=res['devfill_math_ids_sha256'][:16], devfill_zebra=res['devfill_zebra_ids_sha256'][:16])), indent=1))
if '--write' in sys.argv:
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, 'w'), indent=1); print('wrote', OUT)
