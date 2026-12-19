"""E-0159 p1 step 5 audit (copy of E-0156 prep156 used-id rule, now counting E-0156 / E-0157 / E-0158 / E-0159 / E-0160 rows too, no item set written). Original: E-0156 p1 stage 2 (items): 120 MATH + 120 ZebraLogic items that no plan of ours was ever scored on.
used = every id found in the first 800 bytes of any line of any *_pm.jsonl / pu_*.jsonl under /SSD/actquant_rloop/E-*/ (scored rows) UNION every id in any JSON item file named
 items*/ fresh*/ pilot*/ strata-selected sets listed in E-0136 p3 section 1 (pilot118, fresh120, fresh120_p12, fresh120b, E-0121 smoke20, fresh_zebra120, zebra120, E-0106 zebra) UNION E-0111 data/used_scan_gs15.txt.
MATH pool = E-0118 strata118 items (MATH train, A0 stopped, n_gen >= 2048, bins 2-4K..12-16K) minus used; 30 per bin, random.Random(156001).
Zebra pool = E-0111 data/zebra_grid_test.parquet rows with both grid dims in 4..6 (E-0099 rule) minus used; random.Random(156002).sample(120) (item format of E-0132 prep_p5.py).
E-0162: verbatim copy of E-0159 audit159.py plus a final dump of the used-id set U so the 2,148 can be split by universe. usage: python audit_recount162.py <outdir>"""
import json, random, re, sys, os, glob, collections
import pyarrow.parquet as pq
X = '/SSD/actquant_rloop'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
byexp = collections.Counter(); FILES = {}; SETFILES = {}
pat = re.compile(r'"id": ?"((?:mathtrain|zebra)\|[^"]+)"'); used = collections.defaultdict(set); nfiles = 0
for root, dirs, files in os.walk(X):
    if root.count('/') - X.count('/') > 5 or '/venvs' in root or '/models' in root or root.startswith(X + '/E-0159'): dirs[:] = []; continue
    for f in files:
        if f.endswith('.jsonl') and ('_pm' in f or f.startswith('pu_') or 'outputs' in f):
            nfiles += 1
            try:
                for l in open(os.path.join(root, f), errors='ignore'):
                    h = l[:800]; m = pat.search(h)
                    if not m: continue
                    if re.search(r'"state": ?"fp32"', h) and re.search(r'"kv": ?"(NONE|bf16|BF16|none)"', h): used['a0_reference_rows_not_counted'].add(m.group(1)); continue
                    if '/E-0118/' in root + '/': used['e0118_screen_rows_not_counted'].add(m.group(1)); continue
                    used['scored'].add(m.group(1)); byexp[root.split('/')[3] if root.count('/') > 3 else root] += 1; FILES.setdefault(os.path.join(root, f), set()).add(m.group(1))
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
    if ids: SETFILES[f] = len({i for i in ids if i.startswith(('mathtrain|', 'zebra|'))})
for l in open(f'{X}/E-0111/data/used_scan_gs15.txt', errors='ignore'):
    for m in pat.finditer(l): used['scan'].add(m.group(1))
# E-0159 addition: every other JSON / JSONL item or trace file under E-0132 .. E-0160 that names MATH / Zebra ids (plan choice sets such as E-0157 c24_items, E-0154 streams), counted as used
OTHER = {}
for root, dirs, files in os.walk(X):
    if '/venvs' in root or '/models' in root or root.startswith(X + '/E-0159') or root.count('/') - X.count('/') > 6: dirs[:] = []; continue
    ex_ = root.split('/')[3] if root.count('/') > 3 else ''
    if ex_ < 'E-0132': continue
    for f in files:
        if re.search(r'strata|pool|eligible|audit|prep156|used_scan|plans|screen118', f): continue
        if f.endswith('.json') and os.path.getsize(os.path.join(root, f)) < 3e7 and os.path.join(root, f) not in SETFILES:
            try: txt = open(os.path.join(root, f), errors='ignore').read()
            except Exception: continue
            ids = {m.group(1) for m in pat.finditer(txt)}
            if ids: OTHER[os.path.join(root, f)] = ids; used['other_json'] = used.get('other_json', set()) | ids
U = set().union(*[v for k, v in used.items() if not k.endswith('not_counted')])
rep = dict(files_scanned=nfiles, rows_by_exp=dict(byexp.most_common(60)), used={k: len(v) for k, v in used.items()}, used_total=len(U))
st = json.load(open(f'{X}/E-0118/items/strata118.json'))['items']; pool = [x for x in st if x['id'] not in U]
rep['math_strata_items'] = len(st); rep['math_unused'] = len(pool); rep['math_unused_by_bin'] = dict(collections.Counter(x['bin'] for x in pool))
tab = pq.read_table(f'{X}/E-0111/data/zebra_grid_test.parquet').to_pylist(); ok = lambda s: all(4 <= int(t) <= 6 for t in s.split('*'))
def cells(r): a, b = r['size'].split('*'); return int(a) * int(b)
unused = [r for r in tab if 'zebra|' + r['id'] not in U]
rep['zebra_rows'] = len(tab); rep['zebra_unused_by_size'] = dict(collections.Counter(r['size'] for r in unused)); rep['zebra_unused_4to6'] = sum(1 for r in unused if ok(r['size'])); rep['zebra_unused_ge15cells'] = sum(1 for r in unused if not ok(r['size']) and cells(r) >= 15)
rep['zebra_unused_12to14cells'] = sum(1 for r in unused if not ok(r['size']) and 12 <= cells(r) < 15)
byfile = {k: len(v) for k, v in FILES.items()}
os.makedirs(OUT, exist_ok=True)
json.dump(dict(other_json_files={k: len(v) for k, v in OTHER.items()}, rep=rep, scored_files={k: v for k, v in sorted(byfile.items())}, set_files=SETFILES), open(f'{OUT}/audit159.json', 'w'), indent=1)
print(json.dumps(rep, indent=1)); print('scored files', len(byfile), 'set files', len(SETFILES))
json.dump(sorted(U), open(f'{OUT}/U_ids.json', 'w'))
json.dump({k: sorted(v) for k, v in used.items()}, open(f'{OUT}/used_by_source.json', 'w'))
