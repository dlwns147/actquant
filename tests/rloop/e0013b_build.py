"""E-0022 (rloop iter 60, S7): step 0 wrapper (CPU only). New file; every probe it calls is run unchanged.
  1. inventory: ls tests/rloop and the knapsack arm dir; archs.csv and the scorer must exist (else outcome I).
  2. band frame + KA tests (e0013b_sample.py frame) and the two band draw sets (e0013b_sample.py draw, seeds 515501 / 576201), each draw set
     built twice (determinism of the draw).
  3. fresh cluster keys rebuilt here (e0013_fresh_keys.py, SKIP_RESCORE=1; E-0001 v3 inventory logic; nothing read from E-0013/results).
  4. P1 = e0013_prep.py --max_m M (one task per process, merged by e0013_prep_merge.py), built TWICE (sha256 must agree).
     P12 = e0013_prep.py --max_m 2M; P2 = its ranks M..2M-1 (the next panel-eligible keys in the frozen E-0013 split order, never the
     reserved two thirds). Ranks < M of P12 must equal P1 row for row.
  5. json_kv P2 top-up: if fewer than M eligible json_kv clusters remain, new items are generated with the json_kv generator format
     (220 uuid4 key-value pairs, 'JSON data:\\n' + json.dumps(indent=4), query at one of the six HELMET depths, five in-dict demos) with a
     new seed (PI-proxy directive 12-03), and loaded through HELMET's own load_json_kv (shots 2).
  6. overlap checks: cluster keys of the historical HELMET-200 items (rebuilt as pred_helmet did: seed 42, 200 rows) and the stored prompt
     sha256 of the archived HELMET-200 runs (all helmet_* dirs of the knapsack finals) versus P1 and P2; P1 vs P2 by key and by prompt
     sha256; regenerated json_kv keys versus the whole json_kv source pool. The hash pipeline is validated by reproducing the stored
     hashes of the rebuilt historical items.
    python3 -u tests/rloop/e0013b_build.py <results_dir> [--max_m 100]"""
import argparse, glob, hashlib, json, os, random, re, subprocess, sys, time, uuid
from types import SimpleNamespace
sys.path.insert(0, '.')
ap = argparse.ArgumentParser(); ap.add_argument('res'); ap.add_argument('--max_m', type=int, default=100)
ap.add_argument('--jsonkv_seed', type=int, default=2026120460); ap.add_argument('--skip_fresh', action='store_true'); a = ap.parse_args()
R = a.res; S0 = os.path.join(R, 'step0'); os.makedirs(S0, exist_ok=True); M = a.max_m; t0 = time.time()
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'json_kv': 'jsonkv', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
REP = {}
def P(*x): print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)
def sh(cmd, log, env=None):
    P('$', cmd)
    with open(os.path.join(S0, log), 'w') as f:
        rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
    P(f'  rc={rc} ({log})'); return rc
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def fail(msg):
    REP['outcome'] = 'I'; REP['failure'] = msg; json.dump(REP, open(os.path.join(R, 'panels.json'), 'w'), indent=1); P('FAIL', msg); sys.exit(1)

# ---- 1. inventory
inv = dict(tests_rloop=sorted(os.listdir('tests/rloop')), knap_dir=sorted(os.listdir(KN)) if os.path.isdir(KN) else None)
need = ['e0013_frame.py', 'e0013_sample.py', 'e0013_prep.py', 'e0013_mkcfgs.py', 'e0013_analyze.py', 'e0013_score2.py', 'e0013_fresh_keys.py', 'e0013_prep_merge.py']
inv['missing_probes'] = [x for x in need if x not in inv['tests_rloop']]; inv['archs_csv'] = os.path.isfile(KN + '/archs.csv')
inv['scorer_sha256'] = sha('tests/rloop/e0013_score2.py') if os.path.isfile('tests/rloop/e0013_score2.py') else None
json.dump(inv, open(os.path.join(S0, 'inventory.json'), 'w'), indent=0); REP['inventory'] = dict(missing=inv['missing_probes'], archs_csv=inv['archs_csv'])
P('[inventory]', json.dumps(REP['inventory']))
if not inv['archs_csv'] or inv['missing_probes']: fail('inventory: missing archs.csv or probes')

# ---- 2. frame + draws
D = os.path.join(R, 'draws')
if sh(f'python3 -u tests/rloop/e0013b_sample.py frame {S0} --delta_gib 0.05', 'frame.log') != 0: fail('frame / sampler KA tests failed (see step0/frame.log)')
for b, s in (('5.155', 515501), ('5.762', 576201)):
    for d in (D, os.path.join(S0, 'draws_repeat')):
        if sh(f'python3 -u tests/rloop/e0013b_sample.py draw {d} --seed {s} --budget {b} --n 20 --tag band_{b} --delta_gib 0.05',
              f'draw_{b}_{os.path.basename(d)}.log') != 0: fail(f'draw {b} failed (sanity 3)')
    k1 = [x['key'] for x in json.load(open(f'{D}/draws_band_{b}.json'))['draws']]
    k2 = [x['key'] for x in json.load(open(f'{S0}/draws_repeat/draws_band_{b}.json'))['draws']]
    REP[f'draw_determinism_{b}'] = k1 == k2
    if k1 != k2: fail(f'draws at {b} not deterministic')

# ---- 3. fresh keys
FK = os.path.join(S0, 'fresh')
if not (a.skip_fresh and os.path.isfile(f'{FK}/fresh_keys.json')):
    os.makedirs(FK, exist_ok=True)
    if sh(f'python3 -u tests/rloop/e0013_fresh_keys.py {FK}', 'fresh_keys.log', env=dict(SKIP_RESCORE='1')) != 0: fail('fresh keys: counts differ from the verified counts')
REP['fresh_keys_sha256'] = sha(f'{FK}/fresh_keys.json')

# ---- 4. panels via the unchanged e0013_prep.py
def build(out, m):
    for t in TASKS:
        if sh(f'python3 -u tests/rloop/e0013_prep.py {FK}/fresh_keys.json {out}/part_{t} --max_m {m} --tasks {t}', f'prep_{os.path.basename(out)}_{t}.log') != 0:
            fail(f'prep {out} {t} failed')
    if sh(f'python3 -u tests/rloop/e0013_prep_merge.py {out}', f'merge_{os.path.basename(out)}.log') != 0: fail(f'merge {out} failed')
    return os.path.join(out, 'panel_items.jsonl')
p1a = build(os.path.join(S0, 'p1_a'), M); p1b = build(os.path.join(S0, 'p1_b'), M); p12 = build(os.path.join(S0, 'p12'), 2 * M)
REP['P1_sha256_build_a'], REP['P1_sha256_build_b'] = sha(p1a), sha(p1b); REP['P1_determinism'] = REP['P1_sha256_build_a'] == REP['P1_sha256_build_b']
if not REP['P1_determinism']: fail('P1 rebuild hash differs')
L1 = [json.loads(x) for x in open(p1a)]; L12 = [json.loads(x) for x in open(p12)]
pre = [r for r in L12 if r['rank'] < M]; REP['P12_prefix_equals_P1'] = pre == L1
if pre != L1: fail('ranks < M of the 2M build differ from P1')
P2 = [dict(r, rank=r['rank'] - M, source='fresh_pool') for r in L12 if r['rank'] >= M]
SPLIT = json.load(open(os.path.join(S0, 'p12', 'split.json')))

# ---- 5. json_kv top-up
import utils.helmet as UH
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[16384]
def norm(s):
    s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def item_key(task, it): return FAMILY[task] + '|' + norm(it.get('question', it.get('query', '')))
n_kv = sum(r['task'] == 'json_kv' for r in P2); need_kv = M - n_kv; REP['json_kv_P2_from_pool'] = n_kv; REP['json_kv_P2_regenerated'] = max(need_kv, 0)
kvsrc = os.path.join(UH.HELMET_DIR, mm['json_kv'][lk]['test_files']); src_rows = [json.loads(x) for x in open(kvsrc)]
if need_kv > 0:
    rng = random.Random(a.jsonkv_seed); DEP = sorted({r['depth'] for r in src_rows}); NKV = src_rows[0]['num_kvs']
    def u(): return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    raw = []
    for j in range(need_kv):
        kv = {}
        while len(kv) < NKV:
            k = u()
            if k not in kv: kv[k] = u()
        keys = list(kv); dep = DEP[j % len(DEP)]; qi = min(int(round(dep * NKV)), NKV - 1); q = keys[qi]
        demo_keys = rng.sample([k for k in keys if k != q], 5)
        raw.append(dict(context='JSON data:\n' + json.dumps(kv, indent=4), demos=[[k, kv[k]] for k in demo_keys], question=q, answer=kv[q], depth=dep, num_kvs=NKV))
    rawp = os.path.join(S0, 'jsonkv_regen_raw.jsonl')
    with open(rawp, 'w') as f:
        for r in raw: f.write(json.dumps(r) + '\n')
    shots = UH.TASKS['json_kv'][1]
    dk = hdata.load_json_kv(rawp, shots, None, 42)['data']
    src_keys = {item_key('json_kv', r) for r in src_rows}
    gen = [dict(task='json_kv', rank=n_kv + j, cluster=item_key('json_kv', it), item=dict(it), source=f'regenerated_seed{a.jsonkv_seed}') for j, it in enumerate(dk)]
    REP['json_kv_regen'] = dict(seed=a.jsonkv_seed, n=len(gen), raw_sha256=sha(rawp), depths=DEP, num_kvs=NKV, shots=shots,
                                keys_in_source_pool=sum(g['cluster'] in src_keys for g in gen), distinct=len({g['cluster'] for g in gen}))
    if REP['json_kv_regen']['keys_in_source_pool'] or REP['json_kv_regen']['distinct'] != len(gen): fail('regenerated json_kv keys collide')
    P2 = [r for r in P2 if r['task'] != 'json_kv'] + [dict(r, source='fresh_pool') for r in P2 if r['task'] == 'json_kv'] + gen
P2 = sorted(P2, key=lambda r: (TASKS.index(r['task']), r['rank']))

# ---- 6. overlap checks (cluster key + prompt sha256)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
import datasets
def load(task, S):
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, int(c['generation_max_length'])
def phash(item, data, gen): return hashlib.sha256(UH._tokenize(dict(item), data, tok, 16384, gen).input_ids.numpy().tobytes()).hexdigest()
OV = {}
for t in TASKS:
    data, gen = load(t, 200); items = data['data']
    if len(items) > 200:
        bb = len(items) // 200; sel = [j * bb + j % bb for j in range(200)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
    hist = [dict(items[i]) for i in range(len(items))]; hk = {item_key(t, it) for it in hist}
    stored = {}
    for f in glob.glob(f'{KN}/m_helmet200_a100/helmet_*_len16384/{t}.jsonl'):
        for x in open(f):
            r = json.loads(x); stored.setdefault(int(r['i']), set()).add(r['input_sha256'])
    hh = [phash(it, data, gen) for it in hist]; repro = sum(h in stored.get(i, set()) for i, h in enumerate(hh))
    sh_all = set().union(*stored.values()) if stored else set()
    p1 = [r for r in L1 if r['task'] == t]; p2 = [r for r in P2 if r['task'] == t]
    if t == 'json_kv' and need_kv > 0:
        dkv = hdata.load_json_kv(rawp, UH.TASKS['json_kv'][1], None, 42)
    p1h = [phash(r['item'], data, gen) for r in p1]
    p2h = [phash(r['item'], dkv if (t == 'json_kv' and r.get('source', '').startswith('regen')) else data, gen) for r in p2]
    for r, h in zip(p1, p1h): r['input_sha256'] = h
    for r, h in zip(p2, p2h): r['input_sha256'] = h
    OV[t] = dict(n_P1=len(p1), n_P2=len(p2), n_hist=len(hist), hist_hash_reproduced=f'{repro}/{len(hist)}', n_stored_hashes=len(sh_all),
                 P1_key_overlap_hist=sum(r['cluster'] in hk for r in p1), P2_key_overlap_hist=sum(r['cluster'] in hk for r in p2),
                 P1_hash_overlap_hist=sum(h in sh_all or h in set(hh) for h in p1h), P2_hash_overlap_hist=sum(h in sh_all or h in set(hh) for h in p2h),
                 P1_P2_key_overlap=len({r['cluster'] for r in p1} & {r['cluster'] for r in p2}), P1_P2_hash_overlap=len(set(p1h) & set(p2h)),
                 P1_distinct_keys=len({r['cluster'] for r in p1}), P2_distinct_keys=len({r['cluster'] for r in p2}),
                 n_panel_eligible=SPLIT[t]['n_panel_eligible'], n_reserved=SPLIT[t]['n_reserved'],
                 P2_replication_available=len(p2) >= 50)
    P('[overlap]', t, json.dumps(OV[t]))
REP['overlap'] = OV
# write the panels (P1 rows are the e0013_prep rows unchanged; the prompt hash is stored in a side file)
for nm, rows in (('panel', L1), ('panel2', P2)):
    d = os.path.join(R, nm); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'panel_items.jsonl'), 'w') as f:
        for r in rows: f.write(json.dumps({k: v for k, v in r.items() if k != 'input_sha256'}, default=str) + '\n')
    json.dump({f"{r['task']}|{r['cluster']}": r['input_sha256'] for r in rows}, open(os.path.join(d, 'prompt_sha256.json'), 'w'), indent=0)
REP['P1_sha256'] = sha(os.path.join(R, 'panel', 'panel_items.jsonl')); REP['P2_sha256'] = sha(os.path.join(R, 'panel2', 'panel_items.jsonl'))
REP['P1_equals_build_a'] = REP['P1_sha256'] == REP['P1_sha256_build_a']
bad = [t for t, v in OV.items() if v['P1_key_overlap_hist'] or v['P2_key_overlap_hist'] or v['P1_hash_overlap_hist'] or v['P2_hash_overlap_hist']
       or v['P1_P2_key_overlap'] or v['P1_P2_hash_overlap']]
small = [t for t, v in OV.items() if v['n_P1'] < 60]
REP['checks_ok'] = bool(not bad and not small and REP['P1_equals_build_a'] and REP['P1_determinism'])
REP['P1_tasks_below_60'] = small; REP['overlap_failures'] = bad
REP['P2_replication_not_available'] = [t for t, v in OV.items() if not v['P2_replication_available']]
REP['outcome'] = None if REP['checks_ok'] else 'I'
json.dump(REP, open(os.path.join(R, 'panels.json'), 'w'), indent=1)
P('[step0]', 'ALL OK' if REP['checks_ok'] else 'FAILURE', json.dumps({k: REP[k] for k in ('P1_sha256', 'P2_sha256', 'P1_determinism', 'overlap_failures', 'P1_tasks_below_60')}))
sys.exit(0 if REP['checks_ok'] else 1)
