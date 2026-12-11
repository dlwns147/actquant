"""E-0004 (rloop iter 12, thread T03, S7): joint query-clustered resampling of the archived knapsack - s0le verdict.
Prereg: rloop/experiments/E-0004/prereg.md (hash-locked).  CPU only; reads stored artifacts only.
    python3 -u tests/rloop/e0004_cluster_boot.py <out_dir> [cluster_map.json]
Order: (1) known-answer / sanity tests (abort on failure); (2) freeze instance / query / document keys and write them BEFORE any
paired difference is computed; (3) pairing validation + duplicate-prompt consistency; (4) exact replay of the archived reader
(tests/analysis/power_read.py: per-task row bootstrap over unique prompt hashes, rng(0), 2000 draws, helmet50 then helmet200);
(5) row / row-control / query / document bootstraps, seeds 17 31 53 x 10,000; (6) per-task tables, variance contributions,
leave-one-family-out at 5.155, ten-budget inventory, discordant-pair output types and gold log-prob coverage."""
import os, sys, re, json, math, hashlib, collections, itertools, csv
import numpy as np
sys.path.insert(0, os.getcwd())          # run from the search dir: utils.* importable

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CMAP = sys.argv[2] if len(sys.argv) > 2 else '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json'
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
S0 = f'save/awq_table/2611231600_{m}_{T}_s0le'; KN = f'save/awq_table/2611101700_{m}_{T}_finals'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]
W = {t: 1.0 / len(FAM) / len(ts) for ts in FAM.values() for t in ts}           # archived macro weights
BUD = {'4.548': 0, '4.750': 1, '4.953': 2, '5.155': 3, '5.357': 4, '5.559': 5, '5.762': 6, '5.964': 7, '6.165': 8, '6.368': 9}
MAIN = ['4.548', '5.155', '5.357', '5.762']; TARGETS = ['5.155', '5.762']
SEEDS = (17, 31, 53); NR = int(os.environ.get('E4_NR', 10000))
LOG = open(f'{OUT}/log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def jdump(o, f): json.dump(o, open(f'{OUT}/{f}', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
# fix1: job-linked execution record (script version + Slurm job + output dir) written by the run itself
MAN = dict(script=os.path.abspath(__file__), script_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
           slurm_job_id=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, cwd=os.getcwd(), argv=sys.argv, out_dir=os.path.abspath(OUT), NR=NR)
P('RUN MANIFEST', json.dumps(MAN)); jdump(MAN, 'run_manifest.json')

# ===================================================================== generic engine
# A "design" = list of units (clusters) with a stratum label; per task, per unit: summed paired difference and row count.
# One replicate = multinomial(n_g, uniform) counts within each stratum g; task mean = sum_u c_u S_tu / sum_u c_u N_tu.
def draw_counts(strata, R, rng):
    """strata: list of index arrays (units per stratum) -> R x U int32 counts"""
    U = sum(len(s) for s in strata); C = np.zeros((R, U), np.int32)
    for s in strata:
        n = len(s)
        if n == 0: continue
        C[:, s] = rng.multinomial(n, np.full(n, 1.0 / n), size=R)
    return C
def task_means(C, S, N):
    """C: R x U counts; S, N: dict task -> U vectors -> dict task -> R means (nan where the task got zero rows)"""
    out = {}
    for t in S:
        num = C @ S[t]; den = C @ N[t]
        with np.errstate(invalid='ignore', divide='ignore'): out[t] = np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    return out
def macro(tm, w, drop=None):
    fams = [f for f in FAM if f != drop]
    return np.mean([np.mean([tm[t] for t in FAM[f]], axis=0) for f in fams], axis=0)

# ===================================================================== (1) known-answer / sanity tests
P('=== (1) sanity tests')
SAN = {}
rng0 = np.random.default_rng(123)
# KA1: one ID per row, identical strata and draws -> row and query replicates identical
d = rng0.normal(size=50); U = len(d)
S1 = {'a': d.copy()}; N1 = {'a': np.ones(U)}
Ca = draw_counts([np.arange(U)], 2000, np.random.default_rng(7)); Cb = draw_counts([np.arange(U)], 2000, np.random.default_rng(7))
SAN['KA1_singleton_row_eq_query'] = bool(np.array_equal(task_means(Ca, S1, N1)['a'], task_means(Cb, S1, N1)['a']))
# KA2: doubling every row under its existing ID leaves each clustered replicate unchanged
S2 = {'a': 2 * d}; N2 = {'a': 2 * np.ones(U)}
SAN['KA2_duplicate_rows_same_id_invariant'] = bool(np.allclose(task_means(Ca, S1, N1)['a'], task_means(Ca, S2, N2)['a'], rtol=0, atol=1e-12))
# KA3: large task, rows doubled as independent rows -> row interval shrinks by ~1/sqrt(2)
dd = rng0.normal(size=4000)
w1 = np.diff(np.percentile(task_means(draw_counts([np.arange(4000)], 4000, np.random.default_rng(1)), {'a': dd}, {'a': np.ones(4000)})['a'], [2.5, 97.5]))[0]
d2 = np.concatenate([dd, dd])
w2 = np.diff(np.percentile(task_means(draw_counts([np.arange(8000)], 4000, np.random.default_rng(2)), {'a': d2}, {'a': np.ones(8000)})['a'], [2.5, 97.5]))[0]
SAN['KA3_width_ratio'] = float(w2 / w1); SAN['KA3_pass'] = bool(abs(w2 / w1 - 2 ** -0.5) < 0.04)
# KA4: cross-task covariance.  units: 0 coarse-only (d=0), 1 fine-only (d=0), 2 shared (d=0), 3 shared (d=1)
S4 = {'c': np.array([0., 0., 0., 1.]), 'f': np.array([0., 0., 0., 1.])}; N4 = {'c': np.array([1., 0., 1., 1.]), 'f': np.array([0., 1., 1., 1.])}
strata4 = [np.array([0]), np.array([1]), np.array([2, 3])]
# exact enumeration over the shared-group multinomial (counts (2,0),(1,1),(0,2) w.p. 1/4,1/2,1/4)
ex = []
for c2, pr in ((2, .25), (1, .5), (0, .25)):
    C = np.array([[1, 1, c2, 2 - c2]]); tm = task_means(C, S4, N4); ex.append((pr, tm['c'][0], tm['f'][0], (2 - c2) / 3))
SAN['KA4_means_equal_K_over_3'] = all(abs(a - k) < 1e-12 and abs(b - k) < 1e-12 for _, a, b, k in ex)
mc = sum(p * a for p, a, _, _ in ex); mf = sum(p * b for p, _, b, _ in ex)
cov = sum(p * (a - mc) * (b - mf) for p, a, b, _ in ex); SAN['KA4_exact_cov'] = cov; SAN['KA4_cov_pass'] = bool(abs(cov - 1 / 18) < 1e-12)
C4 = draw_counts(strata4, 200000, np.random.default_rng(3)); tm4 = task_means(C4, S4, N4)
SAN['KA4_engine_mc_cov'] = float(np.cov(tm4['c'], tm4['f'])[0, 1]); SAN['KA4_engine_mc_pass'] = bool(abs(SAN['KA4_engine_mc_cov'] - 1 / 18) < 0.003)
# independent per-task draws (what a per-task bootstrap does) lose the covariance
ci_ = draw_counts(strata4, 200000, np.random.default_rng(4)); cf_ = draw_counts(strata4, 200000, np.random.default_rng(5))
SAN['KA4_independent_cov'] = float(np.cov(task_means(ci_, S4, N4)['c'], task_means(cf_, S4, N4)['f'])[0, 1])
# KA5 (fix1): shared-question toy, 30 IDs shared by coarse+fine (one row per task per ID).  Row-control strata must be
# (task, membership group): every draw then gives exactly 30 coarse and 30 fine rows.  The old pooled stratum (60 rows) does not.
def rc_strata(unit_task, unit_group):
    g = collections.defaultdict(list)
    for i, (t, m) in enumerate(zip(unit_task, unit_group)): g[(t, m)].append(i)
    return [np.array(v) for _, v in sorted(g.items())]
ut = ['c'] * 30 + ['f'] * 30; ug = [('c', 'f')] * 60
C5 = draw_counts(rc_strata(ut, ug), 5000, np.random.default_rng(9))
SAN['KA5_rowcontrol_task_counts_fixed'] = bool((C5[:, :30].sum(1) == 30).all() and (C5[:, 30:].sum(1) == 30).all())
C5p = draw_counts([np.arange(60)], 5000, np.random.default_rng(9))
SAN['KA5_pooled_coarse_count_range'] = [int(C5p[:, :30].sum(1).min()), int(C5p[:, :30].sum(1).max())]
SAN['all_pass'] = bool(SAN['KA5_rowcontrol_task_counts_fixed'] and SAN['KA1_singleton_row_eq_query'] and SAN['KA2_duplicate_rows_same_id_invariant'] and SAN['KA3_pass'] and SAN['KA4_means_equal_K_over_3'] and SAN['KA4_cov_pass'] and SAN['KA4_engine_mc_pass'])
P(json.dumps(SAN, indent=1)); jdump(SAN, 'sanity.json')
if not SAN['all_pass']: P('SANITY FAILED -> abort'); sys.exit(2)

# ===================================================================== (2) load rows and freeze keys (no differences yet)
P('=== (2) load + freeze keys')
def fpath(D, i, hd, t):
    return f'{D}/{hd}/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
REQ = {'H': ['task', 'dataset', 'id', 'i', 'score', 'metrics', 'output', 'generated_tokens', 'input_sha256', 'idx', 'arch_sha8'],
       'L': ['_id', 'dataset', 'answers', 'all_classes', 'length', 'pred', 'score', 'generated_tokens', 'input_sha256', 'idx', 'arch_sha8']}
RAWINV = {}
def load_raw(D, i, hd):
    """task -> list of rows with a score.  None if any file missing.  fix1: every raw line is inventoried BEFORE filtering."""
    o = {}
    for t in TASKS:
        f = fpath(D, i, hd, t)
        if not os.path.exists(f): RAWINV[f] = 'missing'; return None
        lines = [l for l in open(f) if l.strip()]; xs = []; bad = 0
        for l in lines:
            try: xs.append(json.loads(l))
            except Exception: bad += 1
        miss = collections.Counter(k for x in xs for k in REQ[t[0]] if k not in x)
        RAWINV[f] = dict(lines=len(lines), unparseable=bad, scored=sum('score' in x for x in xs), unscored=sum('score' not in x for x in xs),
                         missing_required=dict(miss), idx_values=sorted({str(x.get('idx')) for x in xs}), arch_sha8=sorted({str(x.get('arch_sha8')) for x in xs}))
        o[t] = [x for x in xs if 'score' in x]
    return o
RAW = {}
for B, b in BUD.items():
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        RAW[(B, hd, 's0le')] = load_raw(S0, b, hd); RAW[(B, hd, 'knap')] = load_raw(KN, 2 * b + 1, hd)
INVENT = {f'{B}|{hd}|{a}': (None if RAW[(B, hd, a)] is None else {t: len(v) for t, v in RAW[(B, hd, a)].items()}) for (B, hd, a) in RAW}
jdump(INVENT, 'inventory_files.json'); jdump(RAWINV, 'raw_inventory.json')
P('raw inventory: files', len(RAWINV), 'unscored rows', sum(v['unscored'] for v in RAWINV.values() if isinstance(v, dict)),
  'unparseable', sum(v['unparseable'] for v in RAWINV.values() if isinstance(v, dict)),
  'files missing a required field', sum(1 for v in RAWINV.values() if isinstance(v, dict) and v['missing_required']))
# LongBench source -> query / document keys
def norm(s): s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
DOC_TASKS = {'qasper', 'qmsum', 'multi_news', 'lcc', 'repobench-p'}
def lb_query(ds, x):
    s = x.get('input', '') or ''
    if ds == 'trec': s = re.sub(r'^\s*Question:\s*', '', s); s = re.sub(r'\s*Type:\s*$', '', s)
    elif ds == 'triviaqa': mm = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', s, flags=re.S); s = mm[-1] if mm else s
    return norm(s)
LBQ = {}; LBD = {}
for ds in [t[2:] for t in TASKS if t[0] == 'L']:
    for x in map(json.loads, open(f'utils/longbench_data/{ds}.jsonl')):
        q = lb_query(ds, x)
        if ds in DOC_TASKS:
            src = sha(x.get('context', '')); LBD[x['_id']] = f'doc:{ds}|{src}'; LBQ[x['_id']] = f'{ds}|{q}|{src}'   # question within its document
        else:
            fam = {'trec': 'trec', 'triviaqa': 'triviaqa'}.get(ds, ds); LBQ[x['_id']] = f'{fam}|{q}'; LBD[x['_id']] = None
cm = json.load(open(CMAP)); HQ = cm['helmet_hash']
KEYS = {}; KEYNOTE = collections.Counter()
def qkey(t, x):
    if t[0] == 'H':
        v = HQ.get(x['input_sha256'])
        if v is None: KEYNOTE[f'{t}:unmapped_hash'] += 1; return f'{t}|hash:{x["input_sha256"]}', None
        if v[0] != t[2:]: KEYNOTE[f'{t}:task_mismatch_in_map'] += 1
        return v[1], None
    if x.get('_id') not in LBQ: KEYNOTE[f'{t}:unmapped_id'] += 1; return f'{t}|id:{x.get("_id")}', None
    return LBQ[x['_id']], LBD[x['_id']]
# instance key = (task, input_sha256) as in the archive; record the query / document keys of every stored row of both arms
for (B, hd, a), R in RAW.items():
    if R is None: continue
    for t, rows in R.items():
        for x in rows:
            k = (t, x['input_sha256']); q, dk = qkey(t, x)
            if k in KEYS and KEYS[k][0] != q: KEYNOTE['instance_with_two_query_keys'] += 1
            KEYS.setdefault(k, (q, dk))
P('key notes', dict(KEYNOTE))
jdump({'n_instances': len(KEYS), 'notes': dict(KEYNOTE), 'cluster_map': CMAP,
       'rule': 'HELMET: E-0001 round1 cluster_map hash -> family|normalized query (TREC coarse/fine share family trec); '
               'LongBench trec/triviaqa: family|normalized question (joins HELMET same-family questions); samsum: samsum|normalized dialogue; '
               'doc tasks (qasper qmsum multi_news lcc repobench-p): question within its source document; document key = sha256(context) for doc tasks only; '
               'HELMET has no single source document (KILT prompts hold many passages, json_kv synthetic) -> document sensitivity uses query key there',
       'keys': {f'{t}|{h}': v for (t, h), v in KEYS.items()}}, 'keys_frozen.json')

# ===================================================================== (2b) fix1: provenance of shared / repeated question keys
P('=== (2b) key provenance')
PROV = {'helmet_key_origin': 'E-0001 inventory_v2 re-ran the HELMET loader (pred_helmet path, seed 42) and re-tokenized each item; '
                             'cluster_map maps the resulting prompt sha256 -> (task, family|normalized question).'}
# (a) within-task partition vs stored source ids (HELMET kilt/msmarco/json_kv: row `id`; LongBench: `_id`).  ICL rows store a row index as id.
SRC = collections.defaultdict(lambda: collections.defaultdict(set)); KSRC = collections.defaultdict(lambda: collections.defaultdict(set))
IDX_LIKE = {}                                   # HELMET `id` == row position i in every row -> a row index, not a source id
for (B, hd, a), R in RAW.items():
    if R is None or hd != 'm_helmet200_a100': continue     # analysed frame only (HELMET-200 + LB16K); HELMET-50 row indices differ
    for t, rows in R.items():
        if t[0] == 'H': IDX_LIKE[t] = IDX_LIKE.get(t, True) and all(str(x.get('id')) == str(x.get('i')) for x in rows)
        for x in rows:
            q = KEYS[(t, x['input_sha256'])][0]; MEMB_ = None
            sid = x.get('_id') if t[0] == 'L' else x.get('id')
            if sid is None: continue
            q = KEYS[(t, x['input_sha256'])][0]; SRC[t][str(sid)].add(q); KSRC[t][q].add(str(sid))
PROV['partition'] = {}; PROV['helmet_id_is_row_index'] = IDX_LIKE
for t in TASKS:
    if IDX_LIKE.get(t): PROV['partition'][t] = 'stored id equals row position i (no source id stored); identity rests on the prompt-hash map'; continue
    if t not in SRC: PROV['partition'][t] = 'no source id stored (ICL rows: id = row index); identity rests on the prompt-hash map'; continue
    spl = {k: sorted(v) for k, v in SRC[t].items() if len(v) > 1}; mer = {k: sorted(v) for k, v in KSRC[t].items() if len(v) > 1}
    PROV['partition'][t] = dict(source_ids=len(SRC[t]), query_keys=len(KSRC[t]), splits=len(spl), merges=len(mer),
                                split_examples=dict(list(spl.items())[:5]), merge_examples=dict(list(mer.items())[:5]))
    P(f'partition {t}: ids {len(SRC[t])} keys {len(KSRC[t])} splits {len(spl)} merges {len(mer)}')
# (b) cross-task / cross-benchmark keys against the source datasets
MEMB = collections.defaultdict(set)              # analysed frame only (HELMET-200 at the 4 main budgets + LB16K)
for B in MAIN:
    for a in ('s0le', 'knap'):
        for t, rows in RAW[(B, 'm_helmet200_a100', a)].items():
            for x in rows: MEMB[KEYS[(t, x['input_sha256'])][0]].add(t)
shared = {q: sorted(ts) for q, ts in MEMB.items() if len(ts) > 1}
PROV['shared_keys'] = dict(collections.Counter('+'.join(v) for v in shared.values()))
LBRAW = collections.defaultdict(set)              # normalized LB key -> raw LB question strings
for ds in ('trec', 'triviaqa'):
    for x in map(json.loads, open(f'utils/longbench_data/{ds}.jsonl')):
        sraw = x.get('input', '') or ''
        if ds == 'trec': sraw = re.sub(r'^\s*Question:\s*', '', sraw); sraw = re.sub(r'\s*Type:\s*$', '', sraw)
        else: mm_ = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', sraw, flags=re.S); sraw = mm_[-1] if mm_ else sraw
        LBRAW[LBQ[x['_id']]].add(sraw.strip())
try:
    import utils.helmet as UH
    hdata, mmap = UH.load_helmet(UH.HELMET_DIR)
    dtrec = hdata.load_dataset('CogComp/trec')
    SPL = {sp: list(dtrec[sp]['text']) for sp in dtrec.keys()}
    TRAWN = {sp: collections.defaultdict(set) for sp in SPL}
    for sp, tx in SPL.items():
        for r in tx: TRAWN[sp]['trec|' + norm(r)].add(r.strip())
    PROV['trec_splits'] = {sp: dict(rows=len(tx), normalized_keys=len(TRAWN[sp]),
                                    collisions=sum(1 for v in TRAWN[sp].values() if len(v) > 1),
                                    collision_examples=[sorted(v) for v in TRAWN[sp].values() if len(v) > 1][:5]) for sp, tx in SPL.items()}
    lbt = [q for q in LBRAW if q.startswith('trec|')]
    PROV['lb_trec_frame'] = {sp: dict(norm_in_split=sum(q in TRAWN[sp] for q in lbt),
                                      raw_exact_in_split=sum(bool(LBRAW[q] & TRAWN[sp].get(q, set())) for q in lbt)) for sp in SPL}
    PROV['lb_trec_frame']['n_lb_trec_keys'] = len(lbt)
    hk = sorted({q for q, ts in MEMB.items() if q.startswith('trec|') and any(t.startswith('H:icl_trec') for t in ts)})
    PROV['helmet_trec_frame'] = {sp: sum(q in TRAWN[sp] for q in hk) for sp in SPL}; PROV['helmet_trec_frame']['n_helmet_trec_keys'] = len(hk)
    tri = os.path.join(UH.HELMET_DIR, mmap['kilt_triviaqa'][UH.LENGTH_KEY[16384]]['test_files'])
    TRI = collections.defaultdict(set)
    for l in open(tri):
        d_ = json.loads(l); TRI['triviaqa|' + norm(d_['question'])].add(d_['question'].strip())
    PROV['helmet_triviaqa_file'] = dict(path=tri, normalized_keys=len(TRI), collisions=sum(1 for v in TRI.values() if len(v) > 1))
    # every cross-benchmark shared key: does the raw text match exactly on both sides?
    xb = {}
    for q, ts in shared.items():
        if not ({t[0] for t in ts} >= {'H', 'L'}): continue
        hraw = set().union(*[TRAWN[sp].get(q, set()) for sp in SPL]) if q.startswith('trec|') else TRI.get(q, set())
        xb[q] = dict(tasks=ts, raw_exact=bool(hraw & LBRAW.get(q, set())), helmet_raw=sorted(hraw)[:3], lb_raw=sorted(LBRAW.get(q, set()))[:3])
    PROV['cross_benchmark'] = dict(n=len(xb), raw_exact=sum(v['raw_exact'] for v in xb.values()),
                                   ambiguous=[{'key': q, **v} for q, v in xb.items() if not v['raw_exact'] or len(v['helmet_raw']) > 1 or len(v['lb_raw']) > 1][:40])
    PROV['source_check_ok'] = True
except Exception as e:
    import traceback; PROV['source_check_ok'] = False; PROV['source_check_error'] = traceback.format_exc()[-2000:]
P('provenance:', json.dumps({k: v for k, v in PROV.items() if k not in ('partition',)}, default=str)[:4000])
jdump(PROV, 'key_provenance.json')

# ===================================================================== (3) pairing validation + duplicates
P('=== (3) pairing / duplicates')
def items(R, excl=()):
    """archive semantics: dict by input_sha256 (last row wins) -> (score*100, gen_tokens, output).  Also duplicate-consistency report."""
    o = {}; dup = collections.Counter(); bad = []
    for t, rows in R.items():
        o[t] = {}
        for x in rows:
            h = x['input_sha256']; v = (100 * float(x['score']), x['generated_tokens'], str(x.get('output', x.get('pred', ''))))
            if h in o[t]:
                dup[t] += 1
                if o[t][h][0] != v[0]: bad.append((t, h, o[t][h][0], v[0]))
            o[t][h] = v
    for (t, h) in excl: o[t].pop(h, None)
    return o, dict(dup), bad
# fix1: strict pair validation.  A missing field is MISSING (never equal to another missing field).  Checks per benchmark schema:
#  HELMET rows carry no gold answer; the gold is fixed by the prompt: same input_sha256 (token ids of the full prompt incl. question)
#  + same task + same dataset variant + same source id.  Scorer: metrics keys identical across arms and score == metrics[registered metric].
#  LongBench: same _id, dataset, answers (gold), all_classes, length; scorer: stored score == utils.longbench.score_one(pred, answers) in each arm.
#  Arm: row idx equals the expected config index (s0le b, knapsack 2b+1) and one arch_sha8 per file.  Output: output/pred is a string.
MISSING = object()
HMET = {'json_kv': 'substring_exact_match', 'kilt_nq': 'substring_exact_match', 'kilt_triviaqa': 'substring_exact_match',
        'kilt_hotpotqa': 'substring_exact_match', 'kilt_popqa': 'substring_exact_match', 'msmarco_rerank_psg': 'NDCG@10',
        'icl_trec_coarse': 'exact_match', 'icl_trec_fine': 'exact_match', 'icl_banking77': 'exact_match', 'icl_clinic150': 'exact_match'}
try:
    sys.path.insert(0, os.getcwd()); from utils.longbench import score_one as LB_SCORE; LB_SCORER_OK = True
except Exception as e:
    LB_SCORE = None; LB_SCORER_OK = repr(e)
P('LongBench scorer import:', LB_SCORER_OK)
def g(x, k): return x[k] if k in x else MISSING
def same(a, b): return a is not MISSING and b is not MISSING and a == b
def row_checks(t, x, exp_idx):
    """per-row (single-arm) checks -> list of failure names"""
    f = []
    if str(g(x, 'idx')) != str(exp_idx): f.append('arm_idx')
    if t[0] == 'H':
        if not isinstance(g(x, 'output'), str): f.append('output_missing')
        m = g(x, 'metrics')
        if not isinstance(m, dict) or HMET[t[2:]] not in m: f.append('metric_missing')
        elif abs(float(m[HMET[t[2:]]]) - float(x['score'])) > 1e-9: f.append('score_ne_registered_metric')
        if g(x, 'task') != t[2:]: f.append('task_field')
    else:
        if not isinstance(g(x, 'pred'), str): f.append('output_missing')
        if g(x, 'dataset') != t[2:]: f.append('dataset_field')
        if LB_SCORE is not None and isinstance(g(x, 'pred'), str) and g(x, 'answers') is not MISSING:
            try:
                if abs(float(LB_SCORE(t[2:], x['pred'], x['answers'], x.get('all_classes'))) - float(x['score'])) > 1e-6: f.append('rescore_mismatch')
            except Exception: f.append('rescore_error')
        elif LB_SCORE is None: f.append('rescore_unavailable')
    if g(x, 'generated_tokens') is MISSING: f.append('gen_tokens_missing')
    return f
PAIRFIELDS = {'H': ['task', 'dataset', 'id'], 'L': ['_id', 'dataset', 'answers', 'all_classes', 'length']}
VALID = {}; EXCL = collections.defaultdict(set)        # (B, hd) -> {(t, h)} pairs failing validation (removed from the paired set)
for B, b in BUD.items():
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        if RAW[(B, hd, 's0le')] is None or RAW[(B, hd, 'knap')] is None: continue
        I0, d0, b0 = items(RAW[(B, hd, 's0le')]); I1, d1, b1 = items(RAW[(B, hd, 'knap')])
        rep = {'dup_rows_s0le': d0, 'dup_rows_knap': d1, 'dup_inconsistent_s0le': b0[:20], 'dup_inconsistent_knap': b1[:20],
               'n_dup_inconsistent': len(b0) + len(b1), 'arch_sha8': {}, 'per_task': {}}
        for arm, R in (('s0le', RAW[(B, hd, 's0le')]), ('knap', RAW[(B, hd, 'knap')])):
            rep['arch_sha8'][arm] = sorted({str(x.get('arch_sha8')) for rows in R.values() for x in rows})
        for t in TASKS:
            ks = set(I0[t]) & set(I1[t]); only0 = len(set(I0[t]) - ks); only1 = len(set(I1[t]) - ks)
            by0 = collections.defaultdict(list); by1 = collections.defaultdict(list)
            for x in RAW[(B, hd, 's0le')][t]: by0[x['input_sha256']].append(x)
            for x in RAW[(B, hd, 'knap')][t]: by1[x['input_sha256']].append(x)
            fails = collections.Counter()
            for h in ks:
                ff = set()
                for x in by0[h]: ff.update('s0le:' + z for z in row_checks(t, x, b))
                for x in by1[h]: ff.update('knap:' + z for z in row_checks(t, x, 2 * b + 1))
                # pairwise: the archive keeps the LAST row per hash; compare it and the full multiset of duplicates' fields
                x0, x1 = by0[h][-1], by1[h][-1]
                for k in PAIRFIELDS[t[0]]:
                    if not same(g(x0, k), g(x1, k)): ff.add('pair:' + k)
                if t[0] == 'H' and (not isinstance(g(x0, 'metrics'), dict) or not isinstance(g(x1, 'metrics'), dict) or set(x0['metrics']) != set(x1['metrics'])):
                    ff.add('pair:metric_keys')
                if sorted(json.dumps([g(x, k) for k in PAIRFIELDS[t[0]]], default=str) for x in by0[h]) != \
                   sorted(json.dumps([g(x, k) for k in PAIRFIELDS[t[0]]], default=str) for x in by1[h]): ff.add('pair:duplicate_multiset')
                if len(by0[h]) != len(by1[h]): ff.add('pair:duplicate_count')
                fails.update(ff)
                if ff: EXCL[(B, hd)].add((t, h))
            rep['per_task'][t] = dict(paired=len(ks), only_s0le=only0, only_knap=only1, failures=dict(fails),
                                      excluded=sum(1 for (tt, _) in EXCL[(B, hd)] if tt == t),
                                      gold_source=('prompt hash + task + dataset variant + source id (HELMET rows store no gold field)' if t[0] == 'H'
                                                   else 'stored answers field, equal across arms'),
                                      scorer=(f'score == metrics[{HMET[t[2:]]}]' if t[0] == 'H' else 'utils.longbench.score_one rescore'))
        rep['n_excluded'] = len(EXCL[(B, hd)])
        VALID[f'{B}|{hd}'] = rep
        P(B, hd, 'dup-inconsistent', rep['n_dup_inconsistent'], 'excluded pairs', rep['n_excluded'],
          'failure kinds', dict(sum((collections.Counter(v['failures']) for v in rep['per_task'].values()), collections.Counter())),
          'unpaired', sum(v['only_s0le'] + v['only_knap'] for v in rep['per_task'].values()), 'arch', rep['arch_sha8'])
jdump(VALID, 'pairing_validation.json')

# ===================================================================== (4) exact replay of the archived reader
P('=== (4) archive replay (power_read.py logic, rng(0), 2000 draws)')
def arch_diff(I0, I1, rs=None):
    ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in I0}
    return np.array([np.mean([np.mean([I1[t][ks[t][j]][0] - I0[t][ks[t][j]][0] for j in (range(len(ks[t])) if rs is None else rs[t])]) for t in ts]) for ts in FAM.values()]), ks
rng = np.random.default_rng(0); ARCH = {}
ARCH_REPORTED = {('4.548', 'm_helmet200_a100'): (-1.31, -2.62, 0.04), ('5.155', 'm_helmet200_a100'): (0.87, 0.11, 1.60),
                 ('5.357', 'm_helmet200_a100'): (-0.74, -1.40, -0.07), ('5.762', 'm_helmet200_a100'): (1.06, 0.38, 1.75),
                 ('4.548', 'm_helmet50_a100'): (-2.59, -5.14, -0.24), ('5.155', 'm_helmet50_a100'): (1.28, 0.25, 2.38),
                 ('5.357', 'm_helmet50_a100'): (-1.63, -2.61, -0.65), ('5.762', 'm_helmet50_a100'): (1.07, 0.17, 2.02)}
for B in MAIN:
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        I0, _, _ = items(RAW[(B, hd, 's0le')]); I1, _, _ = items(RAW[(B, hd, 'knap')])
        d_, ks = arch_diff(I0, I1)
        bs = np.array([arch_diff(I0, I1, {t: rng.integers(0, len(ks[t]), len(ks[t])) for t in ks})[0].mean() for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5]); rep = ARCH_REPORTED[(B, hd)]
        ok = all(abs(round(v, 2) - r) < 0.005 for v, r in zip((d_.mean(), lo, hi), rep))
        ARCH[f'{B}|{hd}'] = dict(est=d_.mean(), lo=lo, hi=hi, reported=rep, reproduced_at_2dp=ok, families=dict(zip(FAM, d_)))
        P(f'{B} {hd}: {d_.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] reported {rep} reproduced={ok}')
jdump(ARCH, 'archive_replay.json')
ARCH_OK = all(ARCH[f'{B}|m_helmet200_a100']['reproduced_at_2dp'] for B in MAIN)

# ===================================================================== (5) designs and bootstraps (HELMET-200 + LB16K, 4 main budgets)
P('=== (5) bootstraps')
DATA = {}       # B -> task -> list of (hash, diff, s0, s1, tok0, tok1, out0, out1)
for B in MAIN:
    ex = EXCL[(B, 'm_helmet200_a100')]
    I0, _, _ = items(RAW[(B, 'm_helmet200_a100', 's0le')], ex); I1, _, _ = items(RAW[(B, 'm_helmet200_a100', 'knap')], ex); DATA[B] = {}
    for t in TASKS:
        DATA[B][t] = [(h, I1[t][h][0] - I0[t][h][0], I0[t][h][0], I1[t][h][0], I0[t][h][1], I1[t][h][1], I0[t][h][2], I1[t][h][2]) for h in sorted(set(I0[t]) & set(I1[t]))]
def build(unit_of, strata_of_unit):
    """unit_of(B, t, h) -> unit id; strata: membership.  Returns per-budget S, N (task -> U vec), strata index arrays, unit list."""
    units = sorted({unit_of(B, t, r[0]) for B in MAIN for t in TASKS for r in DATA[B][t]}); ix = {u: i for i, u in enumerate(units)}; U = len(units)
    mem = collections.defaultdict(set)
    for B in MAIN:
        for t in TASKS:
            for r in DATA[B][t]: mem[unit_of(B, t, r[0])].add(t)
    g = collections.defaultdict(list)
    for u in units: g[strata_of_unit(u, mem[u])].append(ix[u])
    strata = [np.array(v) for _, v in sorted(g.items())]
    SN = {}
    for B in MAIN:
        S = {t: np.zeros(U) for t in TASKS}; N = {t: np.zeros(U) for t in TASKS}
        for t in TASKS:
            for r in DATA[B][t]: i = ix[unit_of(B, t, r[0])]; S[t][i] += r[1]; N[t][i] += 1
        SN[B] = (S, N)
    return dict(units=units, ix=ix, strata=strata, SN=SN, mem=mem, groups={str(k): len(v) for k, v in sorted(g.items())})
QK = lambda B, t, h: KEYS[(t, h)][0]
DK = lambda B, t, h: KEYS[(t, h)][1] or KEYS[(t, h)][0]
DESIGNS = {
    'row': build(lambda B, t, h: f'{t}|{h}', lambda u, ms: tuple(sorted(ms))),                       # archive strata (one task per row)
    'query': build(QK, lambda u, ms: tuple(sorted(ms))),
    'document': build(DK, lambda u, ms: tuple(sorted(ms))),
    # fix1: benchmark frames kept separate -- HELMET and LongBench question keys are never joined (prefix with benchmark)
    'query_sepframe': build(lambda B, t, h: f'{t[0]}#' + KEYS[(t, h)][0], lambda u, ms: tuple(sorted(ms))),
}
# row-control: row units, but stratified by the membership group of their query cluster (matches query conditioning)
qmem = DESIGNS['query']['mem']
def _rc():
    # fix1: strata = (task, query-membership group), so each task's row count is fixed in every draw (as in the query design)
    units = DESIGNS['row']['units']; ix = DESIGNS['row']['ix']; g = collections.defaultdict(list)
    for u in units:
        t, h = u.split('|', 1); g[(t, tuple(sorted(qmem[KEYS[(t, h)][0]])))].append(ix[u])
    return dict(DESIGNS['row'], strata=[np.array(v) for _, v in sorted(g.items())], groups={str(k): len(v) for k, v in sorted(g.items())})
DESIGNS['row_control'] = _rc()
# fix1: verify on the real design that every row-control stratum holds one task, and that a draw gives each task its observed row count
RC_CHECK = {}
_Crc = draw_counts(DESIGNS['row_control']['strata'], 200, np.random.default_rng(11))
for B in MAIN:
    S_, N_ = DESIGNS['row_control']['SN'][B]
    RC_CHECK[B] = {t: bool((_Crc @ N_[t] == N_[t].sum()).all()) for t in TASKS}
RC_CHECK['one_task_per_stratum'] = all(len({DESIGNS['row']['units'][i].split('|', 1)[0] for i in st}) == 1 for st in DESIGNS['row_control']['strata'])
RC_CHECK['all_ok'] = RC_CHECK['one_task_per_stratum'] and all(all(v.values()) for k, v in RC_CHECK.items() if k in MAIN)
P('row-control task-count check', RC_CHECK['all_ok']); jdump(RC_CHECK, 'row_control_check.json')
for k, D in DESIGNS.items(): P(k, 'units', len(D['units']), 'strata', len(D['strata']), 'multi-task groups', {g: n for g, n in D['groups'].items() if g.count("'") > 2})
jdump({k: D['groups'] for k, D in DESIGNS.items()}, 'strata.json')

def binom_q_bounds(n, p, conf=0.95):
    """exact distribution-free CI for the p-quantile: ranks (l, u) with P(l <= rank < u) >= conf"""
    from scipy.stats import binom
    a = (1 - conf) / 2; l = int(binom.ppf(a, n, p)); u = int(binom.ppf(1 - a, n, p)) + 1
    return max(l, 1), min(u, n)
RES = {}; REPS = {}
for name, D in DESIGNS.items():
    for B in MAIN:
        S, N = D['SN'][B]
        point = macro(task_means(np.ones((1, len(D['units'])), np.int32), S, N), W)[0]
        allm = []; per = {}; tms = collections.defaultdict(list)
        for sd in SEEDS:
            C = draw_counts(D['strata'], NR, np.random.default_rng(sd)); tm = task_means(C, S, N); mc = macro(tm, W)
            nan = int(np.isnan(mc).sum()); mc_ = mc[~np.isnan(mc)]
            lo, hi = np.percentile(mc_, [2.5, 97.5]); per[sd] = dict(lo=lo, hi=hi, nan=nan); allm.append(mc_)
            for t in TASKS: tms[t].append(tm[t])
        A = np.sort(np.concatenate(allm)); n = len(A)
        lo, hi = np.percentile(A, [2.5, 97.5])
        l1, u1 = binom_q_bounds(n, .025); l2, u2 = binom_q_bounds(n, .975)
        tmA = {t: np.concatenate(tms[t]) for t in TASKS}
        RES[f'{name}|{B}'] = dict(design=name, budget=B, point=point, lo=lo, hi=hi, width=hi - lo, var=float(A.var()),
                                 lo_sim_bounds=(A[l1 - 1], A[u1 - 1]), hi_sim_bounds=(A[l2 - 1], A[u2 - 1]), seeds=per, n_reps=n)
        REPS[(name, B)] = (np.concatenate([macro({t: tms[t][i] for t in TASKS}, W) for i in range(len(SEEDS))]), tmA)
        P(f'{name:11s} {B}: {point:+.4f} [{lo:+.4f}, {hi:+.4f}] width {hi - lo:.4f} lo-simCI [{A[l1-1]:+.4f}, {A[u1-1]:+.4f}] seeds ' +
          ' '.join(f'{sd}:{v["lo"]:+.3f}/{v["hi"]:+.3f}' for sd, v in per.items()))
for B in MAIN:
    r, q = RES[f'row|{B}'], RES[f'query|{B}']
    for k in ('query', 'document', 'row_control', 'query_sepframe'):
        RES[f'{k}|{B}']['width_ratio_vs_row'] = RES[f'{k}|{B}']['width'] / r['width']; RES[f'{k}|{B}']['var_ratio_vs_row'] = RES[f'{k}|{B}']['var'] / r['var']
    RES[f'query|{B}']['width_ratio_vs_row_control'] = q['width'] / RES[f'row_control|{B}']['width']
    RES[f'query|{B}']['var_ratio_vs_row_control'] = q['var'] / RES[f'row_control|{B}']['var']
jdump(RES, 'endpoints.json')

# ===================================================================== (6) per-task tables, variance contributions, LOFO, agreement
P('=== (6) per-task')
TAB = {}
for B in MAIN:
    rowsB = {}
    for t in TASKS:
        dd = np.array([r[1] for r in DATA[B][t]]); qs = collections.defaultdict(list)
        for r in DATA[B][t]: qs[KEYS[(t, r[0])][0]].append(r[1])
        sizes = collections.Counter(len(v) for v in qs.values())
        rowsB[t] = dict(paired_rows=len(dd), unique_query_ids=len(qs), cluster_sizes=dict(sizes), mean_diff=float(dd.mean()) if len(dd) else None,
                        discordant=int((dd != 0).sum()), knap_better=int((dd > 0).sum()), s0le_better=int((dd < 0).sum()))
        for nm in ('row', 'query', 'document'):
            rowsB[t][f'var_{nm}'] = float(np.nanvar(REPS[(nm, B)][1][t]))
        rowsB[t]['var_ratio_query_row'] = rowsB[t]['var_query'] / rowsB[t]['var_row'] if rowsB[t]['var_row'] > 0 else None
    # within-query agreement across ALL tasks (cross-task clusters included)
    allq = collections.defaultdict(list)
    for t in TASKS:
        for r in DATA[B][t]: allq[KEYS[(t, r[0])][0]].append((t, r[1]))
    multi = [v for v in allq.values() if len(v) > 1]; nz = [[d for _, d in v if d != 0] for v in multi]; nz2 = [x for x in nz if len(x) >= 2]
    agree = sum(1 for x in nz2 if all(np.sign(y) == np.sign(x[0]) for y in x))
    cross = [v for v in multi if len({t for t, _ in v}) > 1]
    # variance contribution of each task: w_t Cov(m_t, macro) under the query design
    mcQ, tmQ = REPS[('query', B)]; ok = ~np.isnan(mcQ); contrib = {}
    for t in TASKS:
        contrib[t] = float(W[t] * np.cov(tmQ[t][ok], mcQ[ok])[0, 1])
    TAB[B] = dict(tasks=rowsB, multi_row_query_clusters=len(multi), cross_task_clusters=len(cross),
                  cross_task_by_tasks=dict(collections.Counter(tuple(sorted({t for t, _ in v})) and '+'.join(sorted({t for t, _ in v})) for v in cross)),
                  clusters_with_2plus_discordant=len(nz2), same_winner_in_those=agree, query_var_contrib=contrib, query_macro_var=float(np.var(mcQ[ok])))
    P(B, 'multi-row clusters', len(multi), 'cross-task', len(cross), TAB[B]['cross_task_by_tasks'], 'agree', agree, '/', len(nz2))
jdump(TAB, 'per_task.json')
# LOFO at 5.155 (query design + row design)
LOFO = {}
for nm in ('row', 'query'):
    S, N = DESIGNS[nm]['SN']['5.155']
    for f in FAM:
        pt = macro(task_means(np.ones((1, len(DESIGNS[nm]['units'])), np.int32), S, N), W, drop=f)[0]
        tm = REPS[(nm, '5.155')][1]; mc = macro(tm, W, drop=f); mc = mc[~np.isnan(mc)]
        lo, hi = np.percentile(mc, [2.5, 97.5]); LOFO[f'{nm}|drop {f}'] = dict(point=pt, lo=lo, hi=hi)
        P(f'LOFO 5.155 {nm:5s} drop {f:8s}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]')
jdump(LOFO, 'lofo_5155.json')
# ten-budget per-task inventory (archive semantics, unique-hash rows, row bootstrap seed 17, 10k)
TEN = {}
for B in BUD:
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        if RAW[(B, hd, 's0le')] is None or RAW[(B, hd, 'knap')] is None: TEN[f'{B}|{hd}'] = 'missing'; continue
        I0, _, _ = items(RAW[(B, hd, 's0le')], EXCL[(B, hd)]); I1, _, _ = items(RAW[(B, hd, 'knap')], EXCL[(B, hd)]); o = {}
        for t in TASKS:
            ks = sorted(set(I0[t]) & set(I1[t])); dd = np.array([I1[t][h][0] - I0[t][h][0] for h in ks])
            bs = dd[np.random.default_rng(17).integers(0, len(dd), (2000, len(dd)))].mean(1)
            o[t] = dict(n=len(dd), diff=float(dd.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
        TEN[f'{B}|{hd}'] = o
jdump(TEN, 'ten_budget_per_task.json')
P('ten-budget availability:', {k: ('missing' if v == 'missing' else 'ok') for k, v in TEN.items()})
# discordant pairs: output types and generated tokens; gold log-prob coverage
def otype(s):
    s = s.strip()
    if not s: return 'empty'
    w = s.split()
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    if re.search(r'\[answer\]|\[.*?\]$', s): return 'placeholder'
    return 'other'
LP = collections.defaultdict(dict)
for f in os.listdir('save/logit'):
    if not f.startswith('Qwen3-8B'): continue
    for l in open(f'save/logit/{f}'):
        x = json.loads(l)
        for r in x.get('recs', []): LP[(f, x.get('tag'), x.get('task'))][r.get('h')] = r.get('lp')
DISC = {}
for B in TARGETS:
    o = {}
    for t in TASKS:
        rs = [r for r in DATA[B][t] if r[1] != 0]
        o[t] = dict(n=len(rs), knap_win_s0le_out=dict(collections.Counter(otype(r[6]) for r in rs if r[1] > 0)),
                    s0le_win_knap_out=dict(collections.Counter(otype(r[7]) for r in rs if r[1] < 0)),
                    mean_dtok=float(np.mean([float(r[5]) - float(r[4]) for r in rs])) if rs else None,
                    gold_lp_rows=sum(1 for r in rs for k in LP if k[2] == t[2:] and r[0] in LP[k]))
    DISC[B] = o
DISC['logit_files'] = {f'{k[0]}|{k[1]}|{k[2]}': len(v) for k, v in LP.items()}
jdump(DISC, 'discordant.json')

# ===================================================================== decision inputs (factual)
DEC = dict(sanity_all_pass=SAN['all_pass'], archive_replay_ok=ARCH_OK,
           query_lo={B: RES[f'query|{B}']['lo'] for B in MAIN}, query_lo_sim_bounds={B: RES[f'query|{B}']['lo_sim_bounds'] for B in MAIN},
           document_lo={B: RES[f'document|{B}']['lo'] for B in MAIN},
           query_sepframe_lo={B: RES[f'query_sepframe|{B}']['lo'] for B in MAIN}, row_control_ok=RC_CHECK['all_ok'],
           n_excluded_pairs_helmet200={B: len(EXCL[(B, 'm_helmet200_a100')]) for B in MAIN}, row_lo={B: RES[f'row|{B}']['lo'] for B in MAIN},
           point={B: RES[f'query|{B}']['point'] for B in MAIN})
jdump(DEC, 'decision_inputs.json'); P(json.dumps(DEC, indent=1, default=str)); P('done')
