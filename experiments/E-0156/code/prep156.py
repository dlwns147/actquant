"""E-0156 p1 stage 2 (items): 120 MATH + 120 ZebraLogic items that no plan of ours was ever scored on.
used = every id found in the first 800 bytes of any line of any *_pm.jsonl / pu_*.jsonl under /SSD/actquant_rloop/E-*/ (scored rows) UNION every id in any JSON item file named
 items*/ fresh*/ pilot*/ strata-selected sets listed in E-0136 p3 section 1 (pilot118, fresh120, fresh120_p12, fresh120b, E-0121 smoke20, fresh_zebra120, zebra120, E-0106 zebra) UNION E-0111 data/used_scan_gs15.txt.
MATH pool = E-0118 strata118 items (MATH train, A0 stopped, n_gen >= 2048, bins 2-4K..12-16K) minus used; 30 per bin, random.Random(156001).
Zebra pool = E-0111 data/zebra_grid_test.parquet rows with both grid dims in 4..6 (E-0099 rule) minus used; random.Random(156002).sample(120) (item format of E-0132 prep_p5.py).
usage: python prep156.py <outdir>"""
import json, random, re, sys, os, glob, collections
import pyarrow.parquet as pq
X = '/SSD/actquant_rloop'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
byexp = collections.Counter()
pat = re.compile(r'"id": ?"((?:mathtrain|zebra)\|[^"]+)"'); used = collections.defaultdict(set); nfiles = 0
for root, dirs, files in os.walk(X):
    if root.count('/') - X.count('/') > 5 or '/venvs' in root or '/models' in root or root.startswith(X + '/E-0156'): dirs[:] = []; continue
    for f in files:
        if f.endswith('.jsonl') and ('_pm' in f or f.startswith('pu_') or 'outputs' in f):
            nfiles += 1
            try:
                for l in open(os.path.join(root, f), errors='ignore'):
                    h = l[:800]; m = pat.search(h)
                    if not m: continue
                    if re.search(r'"state": ?"fp32"', h) and re.search(r'"kv": ?"(NONE|bf16|BF16|none)"', h): used['a0_reference_rows_not_counted'].add(m.group(1)); continue
                    if '/E-0118/' in root + '/': used['e0118_screen_rows_not_counted'].add(m.group(1)); continue
                    used['scored'].add(m.group(1)); byexp[root.split('/')[3] if root.count('/') > 3 else root] += 1
            except Exception: pass
for f in glob.glob(f'{X}/E-*/**/*.json', recursive=True):
    try:
        if os.path.getsize(f) > 3e7 or '/E-0156/' in f: continue
    except OSError: continue
    if (not re.match(r'(pilot|fresh|zebra120|.*smoke|items)', os.path.basename(f))) or re.search(r'strata|pool|eligible', os.path.basename(f)): continue
    try: d = json.load(open(f))
    except Exception: continue
    ids = set()
    if isinstance(d, list): ids = {x['id'] for x in d if isinstance(x, dict) and isinstance(x.get('id'), str)}
    elif isinstance(d, dict) and isinstance(d.get('items'), list): ids = {x['id'] for x in d['items'] if isinstance(x, dict) and isinstance(x.get('id'), str)}
    used['sets'] |= {i for i in ids if i.startswith(('mathtrain|', 'zebra|'))}
for l in open(f'{X}/E-0111/data/used_scan_gs15.txt', errors='ignore'):
    for m in pat.finditer(l): used['scan'].add(m.group(1))
U = set().union(*[v for k, v in used.items() if not k.endswith('not_counted')]); rep = dict(files_scanned=nfiles, rows_by_exp=dict(byexp.most_common(40)), used={k: len(v) for k, v in used.items()}, used_total=len(U))
st = json.load(open(f'{X}/E-0118/items/strata118.json'))['items']; pool = sorted([x for x in st if x['id'] not in U], key=lambda x: x['idx'])
rep['math_strata'] = len(st); rep['math_pool'] = len(pool); rep['math_pool_by_bin'] = dict(collections.Counter(x['bin'] for x in pool))
sel = []
for b in ('2-4K', '4-8K', '8-12K', '12-16K'):
    pb = [x for x in pool if x['bin'] == b]; sel += random.Random(156001).sample(pb, min(30, len(pb)))
rep['math_sel'] = len(sel)
json.dump([dict(id=x['id'], idx=x['idx'], user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], bin=x['bin'], a0_len=x['a0_len'], bench='math') for x in sel], open(f'{OUT}/math120.json', 'w'))
# zebra
D = f'{X}/E-0111'; tab = pq.read_table(f'{D}/data/zebra_grid_test.parquet').to_pylist()
pool111 = json.load(open(f'{D}/items/pool111_zebra.json')); tpl_item = pool111[0]; u0 = tpl_item['messages'][0]['content']; r0 = next(r for r in tab if 'zebra|' + r['id'] == tpl_item['id'])
def jt(r):
    n = int(r['size'].split('*')[0]); head = r['solution']['header']
    return json.dumps(dict(reasoning='___', solution={f'House {i + 1}': {c: '___' for c in head[1:]} for i in range(n)}), indent=4)
assert u0.count(r0['puzzle']) == 1 and u0.count(jt(r0)) == 1
TPL = u0.replace(r0['puzzle'], '{puzzle}').replace(jt(r0), '{json_template}')
def zitem(r, idx): return dict(id=f'zebra|{r["id"]}', idx=idx, user=TPL.replace('{puzzle}', r['puzzle']).replace('{json_template}', jt(r)), gold=dict(header=r['solution']['header'], rows=r['solution']['rows']), level='zebra', subject=r['size'], bench='zebra')
ok = lambda s: all(4 <= int(t) <= 6 for t in s.split('*'))
unused = [(j, r) for j, r in enumerate(tab) if 'zebra|' + r['id'] not in U]
rep['zebra_unused_all_sizes_by_size'] = dict(collections.Counter(r['size'] for _, r in unused))
cand = [(j, r) for j, r in unused if ok(r['size'])]
rep['zebra_rows'] = len(tab); rep['zebra_pool_4to6_unused'] = len(cand)
# E-0132 p5 filler rule for the rest: unused grids with 15..18 cells (3*5, 5*3, 3*6, 6*3), then 12-14 cells (3*4, 4*3) if still short; 4..6 grids first
def cells(r): a, b = r['size'].split('*'); return int(a) * int(b)
rest = [(j, r) for j, r in unused if not ok(r['size']) and cells(r) >= 15]
rest2 = [(j, r) for j, r in unused if not ok(r['size']) and 12 <= cells(r) < 15]
rng = random.Random(156002); pick = rng.sample(cand, min(120, len(cand)))
if len(pick) < 120: pick += rng.sample(rest, min(120 - len(pick), len(rest)))
if len(pick) < 120: pick += rng.sample(rest2, min(120 - len(pick), len(rest2)))
rep['zebra_selected_from'] = dict(g4to6=sum(1 for x in pick if x in cand), g15plus=sum(1 for x in pick if x in rest), g12to14=sum(1 for x in pick if x in rest2))
Z = [zitem(r, 30000 + j) for j, r in pick]
assert zitem(r0, tpl_item['idx'])['user'] == u0
json.dump(Z, open(f'{OUT}/zebra120.json', 'w')); rep['zebra_sel'] = len(Z); rep['zebra_sel_by_size'] = dict(collections.Counter(z['subject'] for z in Z))
json.dump(rep, open(f'{OUT}/prep156.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
