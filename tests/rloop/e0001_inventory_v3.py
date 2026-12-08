"""E-0001 (rloop iter 3, S7) -- S0 fresh-item inventory + HELMET archived-output rescoring.  CPU only, run in the actquant container.
Prereg: rloop/experiments/E-0001/prereg.md (hash-locked).  Reads only stored artifacts: save/ outputs, HELMET + LongBench(-E) source files.
    python3 -u tests/rloop/e0001_inventory.py <out_dir>
Writes <out_dir>/inventory.json (per-task pools / exposure / eligibility, exposure-group resolution, KA1) and
<out_dir>/helmet_rescore.json (rescored archived HELMET generations of the 7 intact Qwen3 arms) and <out_dir>/cluster_map.json
(prompt hash / LongBench _id -> cluster key, consumed by e0001_audit.py).
v2 (audit round 0 fixes): a HELMET output group is resolved only from row identities (every stored prompt hash reproduced, or every stored
source id matched to one candidate setting) or when EVERY candidate setting with the right row count selects the identical key multiset and no
candidate failed to load; partial hash agreement maps only the matching rows and counts the rest as unresolved; ambiguous groups expose the
union of candidate keys AND count as unresolved; unreadable files / lines count as unresolved; demo-seen questions are excluded from the
verified-fresh tally; cluster_map.json exports the inventory cluster id (LongBench: document / query union-find cluster).
SKIP_RESCORE=1 skips the (unchanged) archived-output rescoring step.
v3 (audit round 1 fixes): (1) identity is verified PER FILE: files without a complete hash vector are never grouped with other files;
a group is mapped only by reproducing its stored prompt hashes at the file's OWN length (any length, no time cut-off) or, failing that,
by every file's own stored source ids equal to one candidate's selected ids; the former count-only route ("all candidate settings select
the identical key multiset") is removed -- such rows expose the union of candidate keys AND are counted unresolved.  (2) demo exclusions
need a verified prompt-to-question link: a question is demo-seen only if it is a demonstration inside a prompt whose stored hash was
reproduced (HELMET output rows or hash-mapped other files); one link (file, row, hash, setting) is kept per excluded question; demo
questions of candidate settings for unverified prompts are counted as demo-unresolved (excluded from eligible, counted unresolved).
HASH_CACHE=<dir> caches (hashes, keys, demos) per (model, task, length, S, R); ONLY_TASKS=a,b (shard mode) only resolves those HELMET
tasks' groups to fill the cache, then exits."""
import os, sys, re, json, hashlib, random, time, collections, glob
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, '.')
import utils.helmet as UH
import datasets
from transformers import AutoTokenizer

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:7.1f}s]', *a, flush=True)
L0 = 16384; SEED = 42
HT = list(UH.TASKS)                       # 10 HELMET tasks
LBT = ['qasper', 'trec', 'triviaqa', 'samsum', 'qmsum', 'multi_news', 'lcc', 'repobench-p']
LBDIR = 'utils/longbench_data'
TOK = {'Qwen3-8B': '/SSD/huggingface/Qwen/Qwen3-8B', 'Qwen3-4B': '/SSD/huggingface/Qwen/Qwen3-4B',
       'Qwen2.5-7B-Instruct': '/SSD/huggingface/Qwen/Qwen2.5-7B-Instruct', 'Llama-3.1-8B-Instruct': '/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct',
       'Mistral-7B-Instruct-v0.3': '/SSD/huggingface/mistralai/Mistral-7B-Instruct-v0.3'}
SMOKE = os.environ.get('SMOKE') == '1'
if SMOKE: HT = ['msmarco_rerank_psg', 'json_kv']; LBT = ['qmsum', 'trec']
SHARD = [t for t in os.environ.get('ONLY_TASKS', '').split(',') if t]
if SHARD: HT = SHARD; LBT = []
CACHE = os.environ.get('HASH_CACHE')
if CACHE: os.makedirs(CACHE, exist_ok=True)
MODEL_RE = re.compile(r'(Llama-3\.1-8B-Instruct|Qwen3-8B|Qwen3-4B|Qwen2\.5-7B-Instruct|Mistral-7B-Instruct-v0\.3)')
FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'kilt_popqa': 'popqa', 'msmarco_rerank_psg': 'msmarco',
          'json_kv': 'jsonkv', 'icl_trec_coarse': 'trec', 'icl_trec_fine': 'trec', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}

def norm(s):
    s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

hdata, mm = UH.load_helmet(UH.HELMET_DIR)

# ------------------------------------------------------------------ HELMET: full loader (exactly pred_helmet's path) and lightweight replication
FULL = {}; BASE = {}
def full_items(task, L, S, R):
    k = (task, L, S, R)
    if k in FULL: return FULL[k]
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][UH.LENGTH_KEY[L]]
    name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
    if (task, L, S) not in BASE:
        args = SimpleNamespace(max_test_samples=S, shots=shots, seed=SEED)
        tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
        df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
        random.seed(SEED); _map = datasets.Dataset.map
        datasets.Dataset.map = lambda self, *a, **kw: _map(self, *a, **{kk: v for kk, v in kw.items() if kk != 'num_proc'})
        try: data = hdata.load_data(args, name, tf, df)
        finally: datasets.Dataset.map = _map
        BASE[(task, L, S)] = (data, [dict(x) for x in data['data']]); log('loaded', task, L, S, len(BASE[(task, L, S)][1]))
    data, items = BASE[(task, L, S)]
    if R and len(items) > R:
        b = len(items) // R; items = [items[j * b + j % b] for j in range(R)]
    FULL[k] = (data, items, gen); return FULL[k]

ICL_SRC = {'icl_trec_coarse': ('CogComp/trec', None, 'test'), 'icl_trec_fine': ('CogComp/trec', None, 'test'),
           'icl_banking77': ('PolyAI/banking77', None, 'test'), 'icl_clinic150': ('clinc/clinc_oos', 'plus', 'validation')}
def icl_test_texts(task):
    p, cfg, split = ICL_SRC[task]
    d = hdata.load_dataset(p, cfg) if cfg else hdata.load_dataset(p)
    return list(d[split]['text'])

def item_query(task, it):
    return it.get('question', it.get('query', ''))      # msmarco: HELMET's update() moves query -> question

def item_key(task, it):
    """cluster key: family + normalized query (TREC coarse / fine share the TREC family -> shared query = one cluster)."""
    return FAMILY[task] + '|' + norm(item_query(task, it))

RAW = {}
def raw_rows(path):
    """(selection key, normalized query, extra) for every line of a HELMET kilt / msmarco test file, in file order."""
    if path in RAW: return RAW[path]
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if 'qid' in d: out.append((str(d['qid']), d.get('query', ''), None))
            else: out.append((str(d['id']) if 'id' in d else d['question'], d['question'], d.get('s_pop')))
    RAW[path] = out; log('read', path, len(out)); return out

def light_keys(task, L, S, R):
    """lightweight replication of the HELMET selection -> list of cluster keys (row order).  ICL: test selection does not depend on L."""
    c = mm[task][UH.LENGTH_KEY[L]]
    if task.startswith('icl_'):
        _, items, _ = full_items(task, L0, S, R); return [item_key(task, it) for it in items], None
    if task == 'json_kv':
        cat, shots, *_ = UH.TASKS[task]
        d = hdata.load_json_kv(os.path.join(UH.HELMET_DIR, c['test_files']), shots, S, SEED)['data']
        items = [dict(x) for x in d]
        if R and len(items) > R:
            b = len(items) // R; items = [items[j * b + j % b] for j in range(R)]
        return [item_key(task, it) for it in items], None
    rows = raw_rows(os.path.join(UH.HELMET_DIR, c['test_files']))
    if task == 'kilt_popqa':
        thr = float((task + c.get('name_postfix', '')).split('_')[-1]); rows = [r for r in rows if np.log10(float(r[2])) < thr]
    random.seed(SEED)
    keys = sorted(set(r[0] for r in rows)); sel = set(random.sample(keys, min(S, len(keys))))
    rows = [r for r in rows if r[0] in sel]
    if R and len(rows) > R:
        b = len(rows) // R; rows = [rows[j * b + j % b] for j in range(R)]
    return [FAMILY[task] + '|' + norm(r[1]) for r in rows], [r[0] for r in rows]

TOKS = {}
def tok_of(model):
    if model not in TOKS:
        try: TOKS[model] = AutoTokenizer.from_pretrained(TOK[model], use_fast=True)
        except Exception as e: log('tokenizer unavailable', model, repr(e)); TOKS[model] = None
    return TOKS[model]
HASHES = {}; KD = {}                     # (model, task, L, S, R) -> hashes ; (task, L, S, R) -> (cluster keys, per-item demo keys)
DEMO_RE = re.compile(r'Question: (.*?)\nAnswer:')
def _cpath(k): return os.path.join(CACHE, hashlib.sha256(repr(k).encode()).hexdigest()[:24] + '.json') if CACHE else None
def keys_demos(task, L, S, R):
    k = (task, L, S, R)
    if k not in KD:
        p = _cpath(('kd',) + k)
        if p and os.path.exists(p): d = json.load(open(p)); KD[k] = (d['keys'], d['demos'])
        else:
            _, items, _ = full_items(task, L, S, R)
            KD[k] = ([item_key(task, it) for it in items], [[FAMILY[task] + '|' + norm(q) for q in DEMO_RE.findall(it.get('demos', '') or '')] for it in items])
            if p: json.dump(dict(key=repr(k), keys=KD[k][0], demos=KD[k][1]), open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    return KD[k]
def hashes_of(model, task, L, S, R):
    k = (model, task, L, S, R)
    if k not in HASHES:
        p = _cpath(k)
        if p and os.path.exists(p): HASHES[k] = json.load(open(p))['H']; log('hash cache hit', k); return HASHES[k]
        tok = tok_of(model); data, items, gen = full_items(task, L, S, R)
        HASHES[k] = None if tok is None else [hashlib.sha256(UH._tokenize(it, data, tok, L, gen).input_ids.cpu().numpy().tobytes()).hexdigest() for it in items]
        if p and HASHES[k] is not None: json.dump(dict(key=repr(k), H=HASHES[k]), open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
        keys_demos(task, L, S, R)
        log('hashed', k, None if HASHES[k] is None else len(HASHES[k]))
    return HASHES[k]

# ------------------------------------------------------------------ HELMET pool at 16K
POOL = {}            # task -> {cluster_key: n_rows_in_source}
POOL_NOTE = {}
for task in HT:
    c = mm[task][UH.LENGTH_KEY[L0]]
    if task.startswith('icl_'):
        tx = icl_test_texts(task)                             # HELMET's test split for the task (clinc: validation, as HELMET uses)
        POOL[task] = collections.Counter(FAMILY[task] + '|' + norm(t) for t in tx); POOL_NOTE[task] = f'HELMET ICL test split ({len(tx)} rows)'
    elif task == 'json_kv':
        rows = [json.loads(l) for l in open(os.path.join(UH.HELMET_DIR, c['test_files']))]
        POOL[task] = collections.Counter(FAMILY[task] + '|' + norm(r['question']) for r in rows); POOL_NOTE[task] = f"{c['test_files']} ({len(rows)} rows)"
    else:
        rows = raw_rows(os.path.join(UH.HELMET_DIR, c['test_files']))
        if task == 'kilt_popqa':
            thr = float((task + c.get('name_postfix', '')).split('_')[-1]); rows = [r for r in rows if np.log10(float(r[2])) < thr]
        POOL[task] = collections.Counter(FAMILY[task] + '|' + norm(r[1]) for r in rows); POOL_NOTE[task] = f"{c['test_files']} ({len(rows)} rows after HELMET filters)"
    log('pool', task, len(POOL[task]), 'clusters')
gen_scripts = [p for p in glob.glob(os.path.join(UH.HELMET_DIR, '**', '*.py'), recursive=True) if 'json_kv' in open(p, errors='ignore').read() and 'uuid' in open(p, errors='ignore').read()]

# ------------------------------------------------------------------ walk save/: HELMET output files, LongBench pred files, other hash-bearing jsonl
HFILES = []; LBFILES = []; OTHER = []; UNREAD_FILES = []
UNRES = collections.defaultdict(list)                                     # task -> [(file, n_rows, reason)]
for dp, dn, fn in os.walk('save'):
    base = os.path.basename(dp)
    for f in fn:
        if not f.endswith('.jsonl'): continue
        p = os.path.join(dp, f); stem = f[:-6]
        m = re.match(r'helmet_\d+_len(\d+)$', base)
        if m and stem in UH.TASKS:
            if stem in HT: HFILES.append((p, int(m.group(1)), stem))
            continue
        if False: HFILES.append((p, int(m.group(1)), stem)); continue
        if base in ('pred', 'pred_e'): LBFILES.append(p); continue
        first = None
        try:
            with open(p) as fh: first = fh.readline()
            d = json.loads(first)
        except Exception as e:
            if first is None or first.strip(): UNREAD_FILES.append((p, 'unreadable / first line unparseable: ' + repr(e)[:120]))
            continue
        if isinstance(d, dict) and (('h' in d) or ('input_sha256' in d) or ('recs' in d) or ('_id' in d)): OTHER.append(p)
if SMOKE: OTHER = [p for p in OTHER if 'logit' in p or 'rename' in p][:20]; LBFILES = [p for p in LBFILES if 'Qwen3-8B' in p][:300]
log('files: helmet', len(HFILES), 'longbench', len(LBFILES), 'other hash-bearing', len(OTHER))

# group HELMET files: files with a complete hash vector are grouped by (model, L, task, n, hash vector) -- identical vectors = identical prompts;
# a file WITHOUT a complete hash vector is its own group (identity is verified per file, never by count alone)
GROUPS = collections.defaultdict(list)
for p, L, task in HFILES:
    mm_ = MODEL_RE.search(p); model = mm_.group(1) if mm_ else 'unknown'
    try: rows = [json.loads(l) for l in open(p)]
    except Exception as e: UNRES[task].append((p, 1, 'unreadable HELMET output file: ' + repr(e)[:120])); continue
    hs = tuple(r.get('input_sha256') for r in rows)
    GROUPS[(model, L, task, len(rows), hs if all(hs) else ('file', p))].append(p)
log('helmet groups', len(GROUPS))

CANDS = lambda task: [(UH.TASKS[task][3], 50), (200, 200), (UH.TASKS[task][3], 0), (UH.TASKS[task][3], 100), (100, 100), (200, 0), (100, 0), (50, 0), (500, 0), (50, 50)]
EXPOSED = collections.defaultdict(lambda: collections.defaultdict(set))   # family -> cluster key -> set(source tags)
GROUP_REPORT = []; HASH2KEY = {}                                          # Qwen3-8B 16K prompt hash -> (task, cluster key)
LIGHT_CHECK = {}
VLINK = collections.defaultdict(dict)       # task -> demo key -> first verified link (prompt hash reproduced; the demo is inside that prompt)
DEMO_UNVER = collections.defaultdict(dict)  # task -> demo key -> an unverified prompt group whose candidate settings would show it as a demo
def add_demo_links(task, L, S, R, rows_idx, hs_or_none, src):
    _, demos = keys_demos(task, L, S, R)
    for i in rows_idx:
        for dk in demos[i]:
            VLINK[task].setdefault(dk, dict(source=src, row=i, prompt_sha256=(hs_or_none[i] if hs_or_none else None), length=L, setting=[S, R]))
for (model, L, task, n, hsk), files in sorted(GROUPS.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3], str(x[0][4])[:80])):
    hs = hsk if (hsk and hsk[0] != 'file') else None
    status = None; frac = None; exposed_keys = []; n_unres_rows = 0; fails = []; matches = []; setting = None
    for S, R in CANDS(task):
        try: keys, ids = light_keys(task, L, S, R)
        except Exception as e: log('light_keys failed', task, L, S, R, repr(e)); fails.append([S, R, repr(e)[:200]]); continue
        if len(keys) == n: matches.append((S, R, keys, ids))
    # route 1: reproduce the stored prompt hashes at the file's own length (every length; no time cut-off)
    if hs is not None and tok_of(model) is not None and matches:
        best = None
        for S, R, keys, ids in matches:
            try: H = hashes_of(model, task, L, S, R)
            except Exception as e: fails.append([S, R, 'hash rebuild failed: ' + repr(e)[:150]]); continue
            f_ = float(np.mean([a == b for a, b in zip(H, hs)]))
            if best is None or f_ > best[0]: best = (f_, S, R, H)
            if f_ == 1.0: break
        if best is not None and best[0] > 0:
            frac, S, R, H = best; fk = keys_demos(task, L, S, R)[0]
            if L == L0: LIGHT_CHECK[(task, S, R)] = fk == [k for s_, r_, k, _ in matches if (s_, r_) == (S, R)][0]
            ok_rows = [i for i in range(n) if H[i] == hs[i]]
            exposed_keys = [fk[i] for i in ok_rows]; n_unres_rows = n - len(ok_rows); setting = [S, R]
            status = (f'hash-verified at L{L} (all rows)' if n_unres_rows == 0 else f'hash-partial at L{L} ({len(ok_rows)}/{n} rows mapped; rest unresolved)')
            if model == 'Qwen3-8B' and L == L0:
                for i in ok_rows: HASH2KEY[H[i]] = (task, fk[i])
            add_demo_links(task, L, S, R, ok_rows, hs, files[0])
            if n_unres_rows:                                           # unmatched rows: union of candidate keys exposed, rows unresolved
                exposed_keys += sorted({m[2][i] for m in matches for i in range(n) if H[i] != hs[i]})
    # route 2: every file's own stored source ids equal one candidate's selected ids, row by row
    if status is None and matches:
        per_file = []
        for f in files:
            try: rid = [str(json.loads(l).get('id')) for l in open(f)]
            except Exception as e: fails.append(['read', f, repr(e)[:200]]); rid = None
            hit = next(((m[0], m[1]) for m in matches if m[3] is not None and rid is not None and m[3] == rid), None); per_file.append(hit)
        if all(h is not None for h in per_file) and len(set(per_file)) == 1:
            S, R = per_file[0]; exposed_keys = next(m[2] for m in matches if (m[0], m[1]) == (S, R)); setting = [S, R]
            status = f'id-verified (each of {len(files)} files: stored source ids equal the selected ids row by row)'
    # otherwise: unverified -- union of candidate keys exposed, every row unresolved
    if status is None:
        if matches:
            exposed_keys = sorted({k for m in matches for k in m[2]}); setting = [[m[0], m[1]] for m in matches]
            status = f'UNVERIFIED ({len(matches)} count-matching settings; hashes {"absent" if hs is None else "not reproduced"}; ids not matched); union exposed, rows unresolved'
            if task == 'kilt_popqa':                                    # demos those prompts may contain: unresolved, not verified exclusions
                for m in matches:
                    try:
                        for ds in keys_demos(task, L, m[0], m[1])[1]:
                            for dk in ds: DEMO_UNVER[task].setdefault(dk, dict(source=files[0], length=L, setting=[m[0], m[1]]))
                    except Exception as e: fails.append([m[0], m[1], 'demo rebuild failed: ' + repr(e)[:150]])
        else: status = 'UNRESOLVED (no candidate setting reproduces the row count)'
        n_unres_rows = n
    for k_ in exposed_keys: EXPOSED[k_.split('|')[0]][k_].add(f'helmet:{model}:L{L}:S{setting}')
    if n_unres_rows: UNRES[task].append((files[0], n_unres_rows * len(files), status))
    GROUP_REPORT.append(dict(model=model, length=L, task=task, n_rows=n, n_files=len(files), has_hashes=hs is not None, setting=setting,
                             status=status, hash_match=frac, unresolved_rows=n_unres_rows * len(files), failed_candidates=fails, example=files[0]))
log('groups resolved:', collections.Counter(g['status'].split(' (')[0].split(';')[0] for g in GROUP_REPORT))
if SHARD: log('shard done (cache filled)', SHARD); sys.exit(0)
# any-model hash -> (task, key, L, S, R, row) for mapping other files (only settings whose hashes were rebuilt)
ALLH = {}
for (model, task, L, S, R), H in HASHES.items():
    if H is None: continue
    fk = keys_demos(task, L, S, R)[0]
    for i, (h_, k_) in enumerate(zip(H, fk)): ALLH[h_] = (task, k_, L, S, R, i)
DEMO_NOTE = {t: 'demo exclusions only from prompts whose stored hash was reproduced (one link per excluded question kept)' for t in HT}

# other hash-bearing jsonl (R17 rename, logit passes, probes): map by prompt hash
OTHER_REPORT = []; UNATTR = collections.Counter()      # hash rows with no task name that map to no HELMET prompt
for p in OTHER:
    n = nm = 0; tasks = collections.Counter()
    for l in open(p):
        try: d = json.loads(l)
        except Exception:
            if l.strip(): UNREAD_FILES.append((p, 'unparseable line in hash-bearing file'))
            continue
        recs = d['recs'] if isinstance(d.get('recs'), list) else [d]
        for r in recs:
            if not isinstance(r, dict): continue
            h = r.get('h', r.get('input_sha256'))
            if '_id' in r and h is None: continue                     # LongBench-like rows handled below
            if h is None: continue
            n += 1; task = d.get('task', r.get('task'))
            if h in ALLH:
                nm += 1; t_, k_, L_, S_, R_, i_ = ALLH[h]; EXPOSED[k_.split('|')[0]][k_].add('file:' + p.split('/')[1]); tasks[t_] += 1
                if t_ in HT:
                    for dk in keys_demos(t_, L_, S_, R_)[1][i_]: VLINK[t_].setdefault(dk, dict(source=p, row=n - 1, prompt_sha256=h, length=L_, setting=[S_, R_]))
            elif task in UH.TASKS: UNRES[task].append((p, 1, 'prompt hash not reproduced by any reconstructed HELMET setting'))
            elif task is None: tasks['?'] += 1; UNATTR[p] += 1
            else: tasks['other:' + str(task)] += 1
    OTHER_REPORT.append(dict(file=p, hash_rows=n, mapped=nm, tasks=dict(tasks)))
log('other files mapped')

# ------------------------------------------------------------------ LongBench / LongBench-E pools
def lb_query(ds, x):
    s = x.get('input', '') or ''
    if ds.startswith('trec'): s = re.sub(r'^\s*Question:\s*', '', s); s = re.sub(r'\s*Type:\s*$', '', s)
    elif ds.startswith('triviaqa'):
        m = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', s, flags=re.S); s = m[-1] if m else s
    elif ds.startswith('hotpotqa') or ds.startswith('2wikimqa'): pass
    return norm(s)
LB_FAMILY = {'trec': 'trec', 'triviaqa': 'triviaqa', 'hotpotqa': 'hotpotqa'}
DOC_TASKS = {'qasper', 'qmsum', 'multi_news', 'lcc', 'repobench-p', 'gov_report', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en'}
LBSRC = {}; ID2 = {}
for cfg in sorted(glob.glob(f'{LBDIR}/*.jsonl')):
    ds = os.path.basename(cfg)[:-6]; base = ds[:-2] if ds.endswith('_e') else ds
    rows = [json.loads(l) for l in open(cfg)]
    for j, x in enumerate(rows):
        q = lb_query(ds, x); src = sha(x.get('context', '')) if base in DOC_TASKS else None
        rec = dict(cfg=ds, base=base, j=j, _id=x['_id'], q=q, src=src, content=sha(q + '\x00' + (x.get('context', '') if base in DOC_TASKS else '')),
                   len_words=x.get('length'), x=x)
        LBSRC.setdefault(base, []).append(rec); ID2.setdefault(x['_id'], []).append(rec)
log('longbench configs', sorted(LBSRC))
LB_EXP_ID = collections.defaultdict(set); LB_UNRES = collections.defaultdict(list)
for p in LBFILES + [q for q in OTHER]:
    try: rows = [json.loads(l) for l in open(p)]
    except Exception as e:
        st = os.path.basename(p)[:-6]; LB_UNRES[st].append(p); UNREAD_FILES.append((p, 'unreadable LongBench/other file: ' + repr(e)[:120])); continue
    for r in rows:
        if not isinstance(r, dict) or '_id' not in r: continue
        if r['_id'] in ID2: LB_EXP_ID[r['_id']].add(p.split('/')[2] if p.startswith('save/awq_table') else p.split('/')[1])
        else: LB_UNRES[str(r.get('dataset', '?'))].append(p)
log('longbench exposed ids', len(LB_EXP_ID))
# exposed keys: query (family-level for trec / triviaqa / hotpotqa), source text, exact content
LB_EXP_Q = collections.defaultdict(set); LB_EXP_SRC = set(); LB_EXP_CONTENT = set()
for i_ in LB_EXP_ID:
    for rec in ID2[i_]:
        LB_EXP_CONTENT.add(rec['content'])
        if rec['src']: LB_EXP_SRC.add(rec['src'])
        LB_EXP_Q[rec['base']].add(rec['q'])
        if rec['base'] in LB_FAMILY: EXPOSED[LB_FAMILY[rec['base']]][LB_FAMILY[rec['base']] + '|' + rec['q']].add('longbench:' + rec['cfg'])

tokq = tok_of('Qwen3-8B')
D2P = json.load(open('utils/longbench_config/dataset2prompt.json')); D2M = json.load(open('utils/longbench_config/dataset2maxlen.json'))
INV = {}; LB_CLUSTER = {}
def lb_classify(task, extra=()):
    recs = LBSRC[task] + list(extra)
    # clusters: union of items sharing an exact content key, a source-text hash (doc tasks) or a normalized query (non-doc tasks)
    parent = list(range(len(recs)))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    seen = {}
    for i, r in enumerate(recs):
        for k in (('c', r['content']), ('s', r['src']) if r['src'] else None, ('q', r['q']) if task not in DOC_TASKS else None):
            if k is None: continue
            if k in seen: parent[find(i)] = find(seen[k])
            else: seen[k] = i
    cl = collections.defaultdict(list)
    for i, r in enumerate(recs): cl[find(i)].append(r)
    fam = LB_FAMILY.get(task)
    def exposed(r):
        return (r['_id'] in LB_EXP_ID or r['content'] in LB_EXP_CONTENT or (r['src'] and r['src'] in LB_EXP_SRC)
                or (task not in DOC_TASKS and r['q'] in LB_EXP_Q[task]) or (fam and (fam + '|' + r['q']) in EXPOSED[fam]))
    for k, rs in cl.items():
        cid = task + '|cl:' + min(r['_id'] for r in rs)
        for r in rs: LB_CLUSTER.setdefault(r['_id'], cid)
    out = dict(pool_items=len(recs), pool_clusters=len(cl), exposed_clusters=0, eligible_clusters=0, eligible_items=0, eligible_ids=[])
    for k, rs in cl.items():
        if any(exposed(r) for r in rs): out['exposed_clusters'] += 1
        else:
            out['eligible_clusters'] += 1; out['eligible_items'] += len(rs); out['eligible_ids'] += [r['_id'] for r in rs]
    return out
for task in LBT:
    o = lb_classify(task)
    fit = 0
    for i_ in o['eligible_ids']:
        x = ID2[i_][0]['x']; ds = ID2[i_][0]['base']
        n_tok = len(tokq(D2P[ds].format(**x)).input_ids); fit += int(n_tok <= L0)
    o['eligible_items_fit_16k_untruncated'] = fit
    o['unresolved_rows'] = len(LB_UNRES.get(task, [])) + len(LB_UNRES.get(task + '_e', []))
    o['splits'] = sorted(set(r['cfg'] for r in LBSRC[task]))
    o['note'] = 'eligible = verdict pipeline at LONGBENCH_MAXLEN=16384 (middle truncation, as in the historical verdict); fit_16k_untruncated is the stricter count'
    INV['L:' + task] = o; log('LB', task, {k: v for k, v in o.items() if k != 'eligible_ids'})

# ------------------------------------------------------------------ HELMET classification
def h_classify(task, extra_pool=()):
    pool = collections.Counter(POOL[task]); [pool.update([k]) for k in extra_pool]
    fam = FAMILY[task]
    exp = [k for k in pool if k in EXPOSED[fam]]
    elig = [k for k in pool if k not in EXPOSED[fam]]
    dseen = [k for k in elig if k in VLINK[task]]
    dunver = [k for k in elig if k not in VLINK[task] and k in DEMO_UNVER[task]]
    fresh = [k for k in elig if k not in VLINK[task] and k not in DEMO_UNVER[task]]
    return dict(pool_clusters=len(pool), pool_rows=sum(pool.values()), exposed_clusters=len(exp), eligible_clusters=len(fresh),
                eligible_rows=sum(pool[k] for k in fresh), not_exposed_incl_demo_seen=len(elig), demo_seen_excluded=len(dseen),
                demo_seen_links={k: VLINK[task][k] for k in dseen}, demo_unresolved_excluded=len(dunver),
                demo_unresolved_examples={k: DEMO_UNVER[task][k] for k in dunver[:20]},
                demo_scan_note=DEMO_NOTE.get(task, ''),
                unresolved_rows=sum(n for _, n, _ in UNRES[task]) + sum(pool[k] for k in dunver), unresolved_files=sorted(set(f for f, _, _ in UNRES[task]))[:20],
                exposure_sources=dict(collections.Counter(s.split(':')[0] + ':' + s.split(':')[1] for k in exp for s in EXPOSED[fam][k])), note=POOL_NOTE[task])
for task in HT: INV['H:' + task] = h_classify(task); log('H', task, {k: v for k, v in INV['H:' + task].items() if k not in ('unresolved_files',)})
INV['_trec_shared'] = dict(note='icl_trec_coarse and icl_trec_fine draw from the same TREC test questions: one cluster set (family trec)',
                           eligible_shared=len([k for k in POOL.get('icl_trec_coarse', {}) if k not in EXPOSED['trec']]))
INV['_json_kv_regenerable'] = dict(generator_scripts_found=gen_scripts,
                                   note='json_kv items are synthetic UUID key-value pairs; regenerability = a generator script present in the HELMET checkout')
INV['_qmsum_ppl_corpus'] = 'utils/data.py LONGBENCH_PPL_SUBSETS includes qmsum/qasper/multi_news/lcc/repobench-p source documents (PPL corpora; longbench:qmsum referenced in tests/bench_selection_regret.py and tests/rescore_archive.py). Which documents any run drew is not recorded in save/ outputs; not counted as exposure here.'

# ------------------------------------------------------------------ known-answer test 1
rng = np.random.default_rng(0)
ka = {}
# (a) 20 seeded used rows from the stored Qwen3 verdict outputs must all be flagged as used
T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals'
cand = []
for task in HT:
    for l in open(f'{KN}/m_helmet200_a100/helmet_13_len16384/{task}.jsonl'): cand.append(('H', task, json.loads(l)['input_sha256']))
for task in LBT:
    for l in open(f'{KN}/m_lb16k_a100/longbench_13/pred/{task}.jsonl'): cand.append(('L', task, json.loads(l)['_id']))
pick = [cand[i] for i in rng.choice(len(cand), 20, replace=False)]
flag = []
for kind, task, h in pick:
    if kind == 'H':
        t_, k_ = HASH2KEY.get(h, (None, None)); flag.append(bool(k_ and k_ in EXPOSED[FAMILY[task]]))
    else: flag.append(h in LB_EXP_ID)
ka['seeded_used_flagged'] = f'{sum(flag)}/20'; ka['seeded_items'] = [list(p) for p in pick]
# (b) an exposed item re-inserted under a different split id adds 0 fresh items
tb = 'kilt_nq' if 'kilt_nq' in HT else HT[0]; lb_ = 'qasper' if 'qasper' in LBT else LBT[0]
before_h = INV['H:' + tb]['eligible_clusters']; ek = next(iter(EXPOSED[FAMILY[tb]]))
after_h = h_classify(tb, extra_pool=[ek])['eligible_clusters']
exp_id = next(i_ for i_ in LB_EXP_ID if ID2[i_][0]['base'] == lb_); r0 = dict(ID2[exp_id][0]); r0.update(_id='reinserted_' + exp_id, cfg=lb_ + '_x')
before_l = lb_classify(lb_)['eligible_clusters']; after_l = lb_classify(lb_, extra=[r0])['eligible_clusters']
ka['reinsert'] = {f'helmet_{tb}': [before_h, after_h], f'longbench_{lb_}': [before_l, after_l]}
ka['passed'] = sum(flag) == 20 and before_h == after_h and before_l == after_l
INV['_KA1'] = ka; log('KA1', ka)
INV['_light_vs_full_16k'] = {f'{k[0]}|S{k[1]}|R{k[2]}': v for k, v in LIGHT_CHECK.items()}

# ------------------------------------------------------------------ HELMET rescoring of the 7 intact Qwen3 arms (archived generations)
ARMS = {'knapsack': f'2611101700_Qwen3-8B_{T_}_finals', 'grid': f'2611230600_Qwen3-8B_{T_}_grid', 's0le': f'2611231600_Qwen3-8B_{T_}_s0le',
        'rjsd': f'2611261930_Qwen3-8B_{T_}_rjsdpick', 'sgap': f'2611270330_Qwen3-8B_{T_}_sgappick', 'genome': f'2611271930_Qwen3-8B_{T_}_genomepick',
        'cpf': f'2611301900_Qwen3-8B_{T_}_cpfpick'}
RES = {}; RSV = {}
def resolve(task, hs):
    """the HELMET (samples, rows) setting whose Qwen3-8B 16K prompt hashes reproduce this stored file (>= 95 % of rows, by row index)"""
    k = (task, len(hs), hs[0])
    if k in RSV: return RSV[k]
    RSV[k] = None
    for S, R in CANDS(task):
        try:
            if len(full_items(task, L0, S, R)[1]) != len(hs): continue
            H = hashes_of('Qwen3-8B', task, L0, S, R)
        except Exception: continue
        if np.mean([a == b for a, b in zip(H, hs)]) >= 0.95: RSV[k] = (S, R); break
    return RSV[k]
for arm, d in ({} if os.environ.get('SKIP_RESCORE') == '1' else ARMS).items():
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        for rd in sorted(glob.glob(f'save/awq_table/{d}/{hd}/helmet_*_len16384')):
            idx = int(re.search(r'helmet_(\d+)_len', rd).group(1)); rj = json.load(open(rd + '/result.json')) if os.path.exists(rd + '/result.json') else {}
            for task in HT:
                f = f'{rd}/{task}.jsonl'
                if not os.path.exists(f): continue
                rows = [json.loads(l) for l in open(f)]
                setting = resolve(task, [r['input_sha256'] for r in rows])
                if setting is None:
                    RES[f'{arm}|{hd}|{idx}|{task}'] = dict(n=len(rows), hash_match=0, score_is_metric=0, rescore_equal=0, mean=None, recorded=rj.get(task), recorded_equal=False, setting=None); continue
                data, items, gen = full_items(task, L0, *setting); H = hashes_of('Qwen3-8B', task, L0, *setting)
                metric = UH.TASKS[task][4]; eq = hm = 0; conv = 0
                for r in rows:
                    i = int(r['i']); hm += int(i < len(H) and H[i] == r['input_sha256'])
                    conv += int(abs(float(r['score']) - float(eval(r['metrics'])[metric] if isinstance(r['metrics'], str) else r['metrics'][metric])) < 1e-9)
                    if i < len(items):
                        it = items[i]; o = {'output': data['system_template'].format(**it) + r['output'], 'input_len': int(r['context_tokens']), 'output_len': int(r['generated_tokens'])}
                        try: mets, _ = data['post_process'](o, it); eq += int(abs(float(mets[metric]) - float(r['score'])) < 1e-9)
                        except Exception as e: pass
                mean = round(100 * float(np.mean([float(r['score']) for r in rows])), 2)
                RES[f'{arm}|{hd}|{idx}|{task}'] = dict(setting=list(setting), n=len(rows), hash_match=hm, score_is_metric=conv, rescore_equal=eq, mean=mean, recorded=rj.get(task),
                                                       recorded_equal=(rj.get(task) is not None and abs(mean - rj[task]) < 0.006))
    log('rescored', arm)
if os.environ.get('SKIP_RESCORE') != '1': json.dump(RES, open(f'{OUT}/helmet_rescore.json', 'w'), indent=0)

# ------------------------------------------------------------------ outputs
CM = {'helmet_hash': {h: list(v) for h, v in HASH2KEY.items()},
      'lb_id': {i_: LB_CLUSTER[i_] for i_ in ID2 if i_ in LB_CLUSTER},
      'note': 'helmet_hash -> [task, family|normalized query]; lb_id -> inventory union-find cluster id (shared document or query = one cluster)'}
json.dump(CM, open(f'{OUT}/cluster_map.json', 'w'))
INV['_unreadable_files'] = UNREAD_FILES; INV['_unattributed_hash_rows'] = dict(total=int(sum(UNATTR.values())), n_files=len(UNATTR),
    note='rows carrying a prompt hash but no task name that match no reconstructed HELMET prompt (RULER / probe files); reported, not counted as HELMET-unresolved because no task can be attributed', top=UNATTR.most_common(10))
INV['_groups'] = GROUP_REPORT; INV['_other_files'] = OTHER_REPORT; INV['_lb_unresolved'] = {k: [len(v), sorted(set(v))[:10]] for k, v in LB_UNRES.items()}
INV['_runtime_s'] = round(time.time() - t0, 1)
for k in list(INV):
    if isinstance(INV[k], dict) and 'eligible_ids' in INV[k]: INV[k]['eligible_ids'] = INV[k]['eligible_ids'][:2000]
json.dump(INV, open(f'{OUT}/inventory.json', 'w'), indent=1, default=str)
log('done')
