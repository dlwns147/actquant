"""E-0010 (rloop iter 23, S7): historical panel portability (C-0036) and memory eligibility recount (C-0037).
Prereg: rloop/experiments/E-0010/prereg.md (hash-locked).  CPU only, reads stored artifacts only.
    python3 -u tests/rloop/e0010_panel_memory.py <out_dir>
Order: (1) fixtures / known answers (abort on failure); (2) load archived rows of both arms at 10 budgets and freeze query keys;
(3) published-contrast replay at 4 budgets + TREC coarse identity accuracies; (4) eight-family vs six-task contrasts, joint query-cluster
bootstrap (one count vector per replicate shared by both arms, both panels and all 10 budgets), seeds 17/31/53 x NR; (5) per-task
contributions; (6) independent integer byte recount of every comparator at all budgets; (7) auxiliary FP16 / stop-evidence inventory.
Audit round 1 fixes: rows are paired by dataset row index (HELMET 'i', LongBench '_id') and EVERY scored row is kept, as the official
scorer does (utils/helmet.py: task score = mean over all rows); repeated prompts stay inside their query cluster.  The identical-weight
check runs through the production bootstrap path, with a hand-counted positive control.  Budget caps are the 3-decimal strings used
by the selection code (twin/qwen3_finals.py lines 28/41: knapsack feasible iff memory_GiB <= float(budget)).  Eligibility loss =
feasible under the project formula AND infeasible under the recount."""
import os, sys, re, json, math, hashlib, collections, csv
import numpy as np
sys.path.insert(0, os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NR = int(os.environ.get('E10_NR', 10000)); CH = 1000
CMAP = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json'
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
S0 = f'save/awq_table/2611231600_{m}_{T}_s0le'; KN = f'save/awq_table/2611101700_{m}_{T}_finals'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]
W8 = {t: 1.0 / len(FAM) / len(ts) for ts in FAM.values() for t in ts}
SIX = ['H:json_kv', 'H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:icl_banking77', 'H:icl_clinic150']
W6 = {t: (1.0 / 6 if t in SIX else 0.0) for t in TASKS}
BUD = {'4.548': 0, '4.750': 1, '4.953': 2, '5.155': 3, '5.357': 4, '5.559': 5, '5.762': 6, '5.964': 7, '6.165': 8, '6.368': 9}
BL = list(BUD); TARGETS = ['5.155', '5.762']; SEEDS = (17, 31, 53)
LOG = open(f'{OUT}/log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def jdump(o, f): json.dump(o, open(f'{OUT}/{f}', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
MAN = dict(script=os.path.abspath(__file__), script_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
           slurm_job_id=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, cwd=os.getcwd(), NR=NR, seeds=SEEDS,
           run_nonce=hashlib.sha256(os.urandom(16)).hexdigest()[:16],
           job_id_note='SLURM_JOB_ID is not exported into the docker container; the scheduler log links job id, container id (= host) and this run_nonce')
P('RUN MANIFEST', json.dumps(MAN)); jdump(MAN, 'run_manifest.json')

# ---------------------------------------------------------------- engine
def draw_counts(strata, R, rng, U):
    C = np.zeros((R, U), np.int32)
    for s in strata:
        n = len(s)
        if n: C[:, s] = rng.multinomial(n, np.full(n, 1.0 / n), size=R)
    return C
def task_means(C, S, N):
    o = {}
    for t in S:
        num = C @ S[t]; den = C @ N[t]
        with np.errstate(invalid='ignore', divide='ignore'): o[t] = np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    return o
def macro(tm, w): return sum(w[t] * tm[t] for t in w if w[t] > 0)
def macro8(tm): return np.mean([np.mean([tm[t] for t in ts], axis=0) for ts in FAM.values()], axis=0)
def panel_pair(C, S, N, wa, wb):
    """PRODUCTION paired-panel path (used by section 4 and by fixture F1): task means under one count matrix, both macros, difference."""
    tm = task_means(C, S, N); ca = macro(tm, wa); cb = macro(tm, wb); return tm, ca, cb, cb - ca

# ---------------------------------------------------------------- (1) fixtures
P('=== (1) fixtures'); FX = {}
rng0 = np.random.default_rng(5)
# F1 identical weights -> panel difference exactly zero in every replicate
U = 40; Sx = {t: rng0.normal(size=U) for t in TASKS}; Nx = {t: (rng0.random(U) < .6).astype(float) + 1 for t in TASKS}
Cx = draw_counts([np.arange(U)], 500, np.random.default_rng(1), U); tmx = task_means(Cx, Sx, Nx)
W8copy = {t: float(v) for t, v in W8.items()}                       # a distinct weight object fed through the production path
_, _, _, dx = panel_pair(Cx, Sx, Nx, W8, W8copy)
FX['F1_identical_weights_zero_diff'] = bool(np.all(dx == 0))
# positive control (hand-counted): task A diffs {unit0: +100, unit1: 0} -> mean 50; task B diffs {0, 0} -> mean 0;
# panel a = all weight on A, panel b = all weight on B  ->  b - a = -50 exactly with the all-ones count vector
_, _, _, dpc = panel_pair(np.ones((1, 2), np.int32), {'A': np.array([100., 0.]), 'B': np.zeros(2)}, {'A': np.ones(2), 'B': np.ones(2)},
                          {'A': 1.0, 'B': 0.0}, {'A': 0.0, 'B': 1.0})
FX['F1d_positive_control_minus50'] = dict(got=float(dpc[0]), hand=-50.0, ok=bool(dpc[0] == -50.0))
FX['F1b_W8_equals_family_macro'] = bool(np.allclose(macro(tmx, W8), macro8(tmx), atol=1e-12))
FX['F1c_weights_sum_to_one'] = bool(abs(sum(W8.values()) - 1) < 1e-12 and abs(sum(W6.values()) - 1) < 1e-12)
# memory fixtures (independent byte formula, defined in section 6)
def packed_bytes(n_codes, bits, word=32):           # codes packed into 32-bit words, last word padded
    return int(math.ceil(n_codes * bits / word)) * (word // 8)
FX['F2_odd_4bit_codes'] = dict(n=7, bits=4, got=packed_bytes(7, 4), hand=4, ok=packed_bytes(7, 4) == 4)      # 28 bits -> one 32-bit word
FX['F2b_33_4bit_codes'] = dict(got=packed_bytes(33, 4), hand=20, ok=packed_bytes(33, 4) == 20)               # 132 bits -> 5 words
def kivi_packed_bytes(n_codes, bits):              # KIVI runtime layout (quant/kivi_utils/new_pack.py): 32//bits codes per int32 word
    return int(math.ceil(n_codes / (32 // bits))) * 4
def group_meta_bytes(n, gs, per_group=4): return int(math.ceil(n / gs)) * per_group   # fp16 scale + fp16 zero per (partial) group
FX['F3_partial_group'] = dict(n=200, gs=128, got=group_meta_bytes(200, 128), hand=8, ok=group_meta_bytes(200, 128) == 8)
def mask_bytes(n_heads, head_dim): return n_heads * packed_bytes(head_dim, 1)          # one keep-bit per channel per head, word padded
FX['F4_padded_mask'] = dict(heads=3, dim=40, got=mask_bytes(3, 40), hand=24, ok=mask_bytes(3, 40) == 24)        # 40 bits -> 2 words = 8 B per head
fx_bytes = packed_bytes(7, 4) + group_meta_bytes(200, 128) + mask_bytes(3, 40)
def eligible(b, budget_bytes): return b <= budget_bytes
FX['F4b_kivi_word_3bit'] = dict(n10=kivi_packed_bytes(10, 3), n11=kivi_packed_bytes(11, 3), hand=(4, 8), ok=(kivi_packed_bytes(10, 3), kivi_packed_bytes(11, 3)) == (4, 8))
FX['F5_boundary'] = dict(bytes=fx_bytes, at=eligible(fx_bytes, fx_bytes), one_below=eligible(fx_bytes, fx_bytes - 1))
FX['F5_ok'] = FX['F5_boundary']['at'] and not FX['F5_boundary']['one_below']
# stop-diagnostic fixtures: classifier requires an explicit stop record; planted greedy stop and length cutoff after correct partial answer
def stop_class(row, max_new):
    fr = row.get('finish_reason', row.get('stop_reason'))
    if fr is None: return 'no_stop_record'
    if fr in ('stop', 'eos'): return 'greedy_stop'
    if fr == 'length' or row.get('generated_tokens') == max_new: return 'length_cutoff'
    return 'other'
FX['F6_planted_greedy_stop'] = stop_class({'finish_reason': 'eos', 'generated_tokens': 5}, 100) == 'greedy_stop'
FX['F6_planted_length_cutoff'] = stop_class({'finish_reason': 'length', 'generated_tokens': 100, 'output': 'correct-uuid then more'}, 100) == 'length_cutoff'
FX['F6_no_record'] = stop_class({'generated_tokens': 100}, 100) == 'no_stop_record'
FX['F6_note'] = ('the stop classifier reads only finish-reason labels; it never inspects the answer or its reference, so it cannot '
                 'recognise a correct partial answer. It is NOT used for score attribution; the archive stop diagnostic stays inconclusive.')
FX['all_pass'] = bool(FX['F1_identical_weights_zero_diff'] and FX['F1d_positive_control_minus50']['ok'] and FX['F1b_W8_equals_family_macro'] and FX['F1c_weights_sum_to_one'] and
                      all(FX[k]['ok'] for k in ('F2_odd_4bit_codes', 'F2b_33_4bit_codes', 'F3_partial_group', 'F4_padded_mask', 'F4b_kivi_word_3bit')) and FX['F5_ok'] and
                      FX['F6_planted_greedy_stop'] and FX['F6_planted_length_cutoff'] and FX['F6_no_record'])
P(json.dumps(FX, indent=1)); jdump(FX, 'fixtures.json')
if not FX['all_pass']: P('FIXTURES FAILED -> abort'); sys.exit(2)

# ---------------------------------------------------------------- (2) load + keys
P('=== (2) load')
MAIN4 = ['4.548', '5.155', '5.357', '5.762']          # HELMET-200 (enlarged verdict) exists only here; other budgets: HELMET-50
HD = {B: ('m_helmet200_a100' if B in MAIN4 else 'm_helmet50_a100') for B in BUD}
def fpath(D, i, t, B):
    return f'{D}/{HD[B]}/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
def rowkey(t, x): return f"i:{x['i']}" if t[0] == 'H' else f"id:{x['_id']}"      # dataset row identity (HELMET item index / LongBench _id)
def load(D, i, B):
    """Every scored row is kept (official rule: utils/helmet.py pred_helmet scores a task as the mean over ALL rows; repeated prompts are
    distinct dataset items with their own 'i'/'id').  Duplicate prompt hashes are inventoried, and their outputs/scores compared."""
    o = {}; inv = {}
    for t in TASKS:
        f = fpath(D, i, t, B)
        if not os.path.exists(f): return None, {t: 'missing'}
        xs = [json.loads(l) for l in open(f) if l.strip()]; sc = [x for x in xs if 'score' in x]
        o[t] = {}
        for x in sc:
            k = rowkey(t, x); assert k not in o[t], (f, k); o[t][k] = x
        g = collections.defaultdict(list)
        for x in sc: g[x['input_sha256']].append(x)
        dup = {h: v for h, v in g.items() if len(v) > 1}
        inv[t] = dict(rows=len(xs), scored=len(sc), unique_prompt_hashes=len(g), dup_hashes=len(dup), dup_extra_rows=sum(len(v) - 1 for v in dup.values()),
                      dup_identical_output=sum(len({str(x.get('output', x.get('pred'))) for x in v}) == 1 for v in dup.values()),
                      dup_identical_score=sum(len({float(x['score']) for x in v}) == 1 for v in dup.values()),
                      dup_distinct_row_ids=sum(len({rowkey(t, x) for x in v}) == len(v) for v in dup.values()),
                      dup_same_run_id=sum(len({x.get('run_id') for x in v}) == 1 for v in dup.values()))
        rj = os.path.join(os.path.dirname(f), 'result.json') if t[0] == 'H' else None     # official per-task score (HELMET only)
        if rj and os.path.exists(rj):
            off = json.load(open(rj)).get(t[2:]); mine = round(100 * float(np.mean([float(x['score']) for x in sc])), 2)
            inv[t]['official_score'] = off; inv[t]['all_rows_mean'] = mine; inv[t]['official_matches_all_rows'] = (off is not None and abs(off - mine) < 0.006)
    return o, inv
RAW = {}; INV = {}
for B, b in BUD.items():
    for arm, D, i in (('s0le', S0, b), ('knap', KN, 2 * b + 1)):
        RAW[(B, arm)], INV[f'{B}|{arm}'] = load(D, i, B)
        if RAW[(B, arm)] is None: P('MISSING', B, arm, INV[f'{B}|{arm}'])
DUPSUM = dict(total_dup_extra_rows=sum(v['dup_extra_rows'] for a in INV.values() for v in a.values()),
              dup_groups=sum(v['dup_hashes'] for a in INV.values() for v in a.values()),
              dup_groups_identical_output=sum(v['dup_identical_output'] for a in INV.values() for v in a.values()),
              dup_groups_identical_score=sum(v['dup_identical_score'] for a in INV.values() for v in a.values()),
              dup_groups_distinct_row_ids=sum(v['dup_distinct_row_ids'] for a in INV.values() for v in a.values()),
              dup_groups_same_run=sum(v['dup_same_run_id'] for a in INV.values() for v in a.values()),
              helmet_official_scores_checked=sum('official_matches_all_rows' in v for a in INV.values() for v in a.values()),
              helmet_official_scores_matching_all_rows_mean=sum(bool(v.get('official_matches_all_rows')) for a in INV.values() for v in a.values()),
              rule='official scorer (utils/helmet.py pred_helmet): one row per dataset item i, task score = mean over all rows; no deduplication')
P('duplicate-prompt inventory', json.dumps(DUPSUM))
jdump(INV, 'inventory.json'); jdump(DUPSUM, 'duplicates.json')
def norm(s): s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
DOC_TASKS = {'qasper', 'qmsum', 'multi_news', 'lcc', 'repobench-p'}
LBQ = {}
for ds in [t[2:] for t in TASKS if t[0] == 'L']:
    for x in map(json.loads, open(f'utils/longbench_data/{ds}.jsonl')):
        s = x.get('input', '') or ''
        if ds == 'trec': s = re.sub(r'^\s*Question:\s*', '', s); s = re.sub(r'\s*Type:\s*$', '', s)
        elif ds == 'triviaqa': mm = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', s, flags=re.S); s = mm[-1] if mm else s
        q = norm(s)
        LBQ[x['_id']] = f'{ds}|{q}|' + hashlib.sha256(x.get('context', '').encode()).hexdigest() if ds in DOC_TASKS else f'{ds}|{q}'
HQ = json.load(open(CMAP))['helmet_hash']; KN_ = collections.Counter()
def qkey(t, h, x):
    if t[0] == 'H':
        v = HQ.get(h)
        if v is None: KN_['unmapped_helmet'] += 1; return f'{t}|hash:{h}'
        return v[1]
    if x.get('_id') not in LBQ: KN_['unmapped_lb'] += 1; return f'{t}|id:{x.get("_id")}'
    return LBQ[x['_id']]
# Two pairing rules over the same archived rows (audit r0, blocking 4):
#   'all'   (PRIMARY) = official scorer rule: every dataset row (HELMET 'i' / LongBench '_id') is one observation, paired across arms by row id;
#                       repeated prompts are distinct items and stay inside their query cluster (same cluster key -> same resampling unit).
#   'dedup' (published-replay) = tests/analysis/power_read.py:14 rule that produced the charter's published contrasts: a dict keyed by
#                       input_sha256, i.e. one row per distinct prompt (last row wins), paired by prompt hash.
DATA = {'all': {}, 'dedup': {}}; PAIR = {}
for B in BL:
    R0, R1 = RAW[(B, 's0le')], RAW[(B, 'knap')]; DATA['all'][B] = {}; DATA['dedup'][B] = {}; PAIR[B] = {}
    for t in TASKS:
        ks = sorted(set(R0[t]) & set(R1[t]))
        H0 = {x['input_sha256']: x for x in R0[t].values()}; H1 = {x['input_sha256']: x for x in R1[t].values()}; hs = sorted(set(H0) & set(H1))
        PAIR[B][t] = dict(paired_rows=len(ks), only_s0le=len(set(R0[t]) - set(ks)), only_knap=len(set(R1[t]) - set(ks)),
                          prompt_hash_mismatch=sum(R0[t][k]['input_sha256'] != R1[t][k]['input_sha256'] for k in ks),
                          paired_unique_prompts=len(hs))
        DATA['all'][B][t] = [(qkey(t, R0[t][k]['input_sha256'], R0[t][k]), 100 * float(R1[t][k]['score']) - 100 * float(R0[t][k]['score'])) for k in ks]
        DATA['dedup'][B][t] = [(qkey(t, h, H0[h]), 100 * float(H1[h]['score']) - 100 * float(H0[h]['score'])) for h in hs]
P('key notes', dict(KN_)); jdump(PAIR, 'pairing.json')
units = sorted({q for B in BL for t in TASKS for q, _ in DATA['all'][B][t]}); ix = {u: i for i, u in enumerate(units)}; U = len(units)
assert {q for B in BL for t in TASKS for q, _ in DATA['dedup'][B][t]} <= set(units)
mem = collections.defaultdict(set)
for B in BL:
    for t in TASKS:
        for q, _ in DATA['all'][B][t]: mem[q].add(t)
g = collections.defaultdict(list)
for u in units: g[tuple(sorted(mem[u]))].append(ix[u])
STRATA = [np.array(v) for _, v in sorted(g.items())]
SN = {}
for rule in DATA:
    SN[rule] = {}
    for B in BL:
        S = {t: np.zeros(U) for t in TASKS}; N = {t: np.zeros(U) for t in TASKS}
        for t in TASKS:
            for q, d in DATA[rule][B][t]: S[t][ix[q]] += d; N[t][ix[q]] += 1
        SN[rule][B] = (S, N)
P('units', U, 'strata', len(STRATA), 'multi-task strata', {'+'.join(k): len(v) for k, v in g.items() if len(k) > 1})
jdump({'n_units': U, 'strata': {'+'.join(k): len(v) for k, v in sorted(g.items())}, 'key_notes': dict(KN_),
       'repeat_units': {f'{B}|{t}': int(sum(1 for c in collections.Counter(q for q, _ in DATA['all'][B][t]).values() if c > 1)) for B in TARGETS for t in TASKS}}, 'units.json')

# ---------------------------------------------------------------- (3) known answers
P('=== (3) known answers')
KA = {}
PUB = {'4.548': -1.31, '5.155': 0.87, '5.357': -0.74, '5.762': 1.06}
POINT = {}
for rule in DATA:
    POINT[rule] = {}
    for B in BL:
        S, N = SN[rule][B]; tm = task_means(np.ones((1, U), np.int32), S, N)
        POINT[rule][B] = dict(c8=float(macro(tm, W8)[0]), c6=float(macro(tm, W6)[0]), task={t: float(tm[t][0]) for t in TASKS})
        POINT[rule][B]['diff'] = POINT[rule][B]['c6'] - POINT[rule][B]['c8']
for B, v in PUB.items():   # the published numbers were computed under the dedup rule (power_read.py); gate on that replay
    KA[f'contrast_{B}'] = dict(reproduced_dedup_rule=round(POINT['dedup'][B]['c8'], 4), published=v, match_2dp=abs(round(POINT['dedup'][B]['c8'], 2) - v) < 0.005,
                               all_rows_rule=round(POINT['all'][B]['c8'], 4))
REN = 'save/rename'
def ident_acc(f, task='icl_trec_coarse'):
    for x in map(json.loads, open(f)):
        if x['task'] == task:
            return float(np.mean([r['maps'][0]['ok'] for r in x['recs']])), len(x['recs'])
    return None, 0
for tag, f in (('fp16', 'Qwen3-8B_fp16.jsonl'), ('knap_5.155', 'Qwen3-8B_finals_7.jsonl'), ('knap_5.762', 'Qwen3-8B_finals_13.jsonl'),
               ('s0le_5.155', 'Qwen3-8B_s0le_3.jsonl'), ('s0le_5.762', 'Qwen3-8B_s0le_6.jsonl')):
    a, n = ident_acc(f'{REN}/{f}'); KA[f'trec_coarse_identity_{tag}'] = dict(acc=a, n=n)
KA['trec_knap_0.789'] = all(abs(round(KA[f'trec_coarse_identity_knap_{b}']['acc'], 3) - 0.789) < 5e-4 for b in TARGETS)
KA['trec_fp16_0.680'] = abs(round(KA['trec_coarse_identity_fp16']['acc'], 3) - 0.680) < 5e-4
# archived HELMET-200 TREC coarse rows (A100 verdict) for the same arms, for comparison only (all rows)
for B in TARGETS:
    KA[f'trec_coarse_helmet200_acc_{B}'] = {a: float(np.mean([float(x['score']) for x in RAW[(B, a)]['H:icl_trec_coarse'].values()])) for a in ('knap', 's0le')}
KA['all_contrasts_match'] = all(KA[f'contrast_{B}']['match_2dp'] for B in PUB)
KA['all_pass'] = KA['all_contrasts_match'] and KA['trec_knap_0.789'] and KA['trec_fp16_0.680']
KA['budget_labels'] = {B: dict(archive_index=b, s0le_arch_idx=b, knap_arch_idx=2 * b + 1, label_source='archs.csv budget string (twin/qwen3_finals.py f"{x:.3f}")',
                               charter_label={'5.559': '5.560', '6.165': '6.166'}.get(B, B)) for B, b in BUD.items()}
P(json.dumps(KA, indent=1)); jdump(KA, 'known_answers.json')
if not KA['all_pass']: P('KNOWN ANSWERS NOT REPRODUCED (contrasts or TREC accuracies) -> abort'); sys.exit(3)

# ---------------------------------------------------------------- (4) joint bootstrap, (5) per-task contributions -- per pairing rule
ZERO_OK = True; RESALL = {}; SUMMALL = {}; CONALL = {}
for rule in ('all', 'dedup'):
    sfx = '' if rule == 'all' else '_dedup'
    P(f'=== (4) joint query-cluster bootstrap [rule={rule}]')
    REP = {B: dict(c8=[], c6=[], d=[]) for B in BL}; TM = {B: {t: [] for t in TASKS} for B in BL}; SEEDQ = {}
    for sd in SEEDS:
        rng = np.random.default_rng(sd); per = {B: dict(d=[]) for B in BL}       # same seeds -> identical count vectors for both rules
        for c0 in range(0, NR, CH):
            C = draw_counts(STRATA, min(CH, NR - c0), rng, U)
            for B in BL:
                S, N = SN[rule][B]; tm, c8, c6, _ = panel_pair(C, S, N, W8, W6)
                ZERO_OK &= bool(np.all(panel_pair(C, S, N, W8, W8copy)[3] == 0))     # same production path, identical weights
                REP[B]['c8'].append(c8); REP[B]['c6'].append(c6); REP[B]['d'].append(c6 - c8); per[B]['d'].append(c6 - c8)
                for t in TASKS: TM[B][t].append(tm[t])
        SEEDQ[sd] = {B: list(np.nanpercentile(np.concatenate(per[B]['d']), [2.5, 97.5])) for B in BL}
    RES = {}
    for B in BL:
        r = {k: np.concatenate(v) for k, v in REP[B].items()}; nan = {k: int(np.isnan(v).sum()) for k, v in r.items()}
        q = {k: list(np.nanpercentile(v, [2.5, 97.5])) for k, v in r.items()}
        p = POINT[rule][B]
        RES[B] = dict(c8=p['c8'], c8_ci=q['c8'], c6=p['c6'], c6_ci=q['c6'], diff=p['diff'], diff_ci=q['d'], diff_covers_zero=bool(q['d'][0] <= 0 <= q['d'][1]),
                      sign8=int(np.sign(round(p['c8'], 10))), sign6=int(np.sign(round(p['c6'], 10))), sign_match=bool(np.sign(p['c8']) == np.sign(p['c6'])),
                      nan=nan, seed_diff_ci={sd: SEEDQ[sd][B] for sd in SEEDS}, n_reps=len(r['d']))
        P(f'[{rule}] {B}: 8fam {p["c8"]:+.3f} [{q["c8"][0]:+.3f},{q["c8"][1]:+.3f}]  6task {p["c6"]:+.3f} [{q["c6"][0]:+.3f},{q["c6"][1]:+.3f}]  '
          f'6-8 {p["diff"]:+.3f} [{q["d"][0]:+.3f},{q["d"][1]:+.3f}] covers0={RES[B]["diff_covers_zero"]} signmatch={RES[B]["sign_match"]}')
    PR = int(sum(bool(RES[B]['diff_covers_zero']) for B in TARGETS))
    SUMM1 = dict(rule=rule, zero_diff_identical_weights_every_replicate=ZERO_OK, target_budgets_with_interval_covering_zero=PR,
                 ten_budget_sign_matches=int(sum(RES[B]['sign_match'] for B in BL)),
                 targets={B: {k: RES[B][k] for k in ('c8', 'c6', 'diff', 'diff_ci', 'diff_covers_zero', 'sign_match')} for B in TARGETS})
    P(json.dumps(SUMM1, indent=1, default=str)); jdump(RES, f'panel_results{sfx}.json'); jdump(SUMM1, f'panel_summary{sfx}.json')
    for B in TARGETS:
        np.savez_compressed(f'{OUT}/reps_{B}{sfx}.npz', c8=np.concatenate(REP[B]['c8']), c6=np.concatenate(REP[B]['c6']), d=np.concatenate(REP[B]['d']))
    P(f'=== (5) per-task contributions [rule={rule}]')
    CON = {}
    with open(f'{OUT}/per_task{sfx}.csv', 'w') as f:
        wr = csv.writer(f); wr.writerow(['budget', 'task', 'n_pairs', 'mean_diff_pts', 'ci_lo', 'ci_hi', 'w8', 'contrib8', 'w6', 'contrib6'])
        for B in BL:
            CON[B] = {}
            for t in TASKS:
                mt = POINT[rule][B]['task'][t]; a = np.concatenate(TM[B][t]); lo, hi = np.nanpercentile(a, [2.5, 97.5])
                CON[B][t] = dict(mean=mt, ci=[lo, hi], c8=W8[t] * mt, c6=W6[t] * mt)
                wr.writerow([B, t, len(DATA[rule][B][t]), f'{mt:.4f}', f'{lo:.4f}', f'{hi:.4f}', f'{W8[t]:.5f}', f'{W8[t]*mt:.4f}', f'{W6[t]:.5f}', f'{W6[t]*mt:.4f}'])
            CON[B]['json_kv_contrib8'] = CON[B]['H:json_kv']['c8']; CON[B]['json_kv_contrib6'] = CON[B]['H:json_kv']['c6']
            CON[B]['remaining8_after_json_kv'] = POINT[rule][B]['c8'] - CON[B]['json_kv_contrib8']; CON[B]['remaining6_after_json_kv'] = POINT[rule][B]['c6'] - CON[B]['json_kv_contrib6']
            P(rule, B, 'json_kv contrib 8fam %+.3f 6task %+.3f | remaining 8fam %+.3f 6task %+.3f' % (CON[B]['json_kv_contrib8'], CON[B]['json_kv_contrib6'],
                                                                                             CON[B]['remaining8_after_json_kv'], CON[B]['remaining6_after_json_kv']))
    jdump(CON, f'contributions{sfx}.json'); RESALL[rule] = RES; SUMMALL[rule] = SUMM1; CONALL[rule] = CON
PRIMARY1 = SUMMALL['all']['target_budgets_with_interval_covering_zero']; RES = RESALL['all']

# ---------------------------------------------------------------- (6) memory recount
P('=== (6) memory recount')
from utils.func import get_net_info, layer_tokens, THINK_RESIDUAL
cfg = json.load(open('config/qwen3.json'))[m]
NT, RES_L, SINK, GS = 16384, 128, 8, {'w': 128, 'k': 128, 'v': 128}
def recount(a, const='code', kvpack='dense'):
    """Independent integer byte count.  Weights: per output row, codes packed in 32-bit words (padded), fp16 scale + fp16 zero per
    (partial) input group of 128.  KV: per layer, token partitions sink(oldest 8, fp16 full dim) / residual(newest 128, fp16) / ThinK
    newest 32 at full dim / older tokens pruned; quantized K: per channel, codes packed along tokens per group of gs, meta per (channel,
    token-group); quantized V: per token, codes packed along channels per group of gs, meta per (token, channel-group).  Pruned channels
    carry one keep-bit mask per head (32-bit padded).  Constants: embed + lm_head (untied) + norms (+ q/k norms) [+ rotary cache if const='code']."""
    br = collections.Counter(); kp = packed_bytes if kvpack == 'dense' else kivi_packed_bytes
    for lin in cfg['linear']:
        od, idim = map(int, cfg['linear_shape'][lin])
        for bits in a['q']['w'][lin]:
            if bits >= 16: br['w_fp16'] += od * idim * 2; continue
            br['w_codes'] += od * packed_bytes(idim, bits); br['w_meta'] += od * group_meta_bytes(idim, GS['w'])
    H = int(cfg['head_dim'])
    for tg in ('k', 'v'):
        nh = int(cfg['linear_shape'][cfg[f'{tg}_linear']][0]) // H
        for li, ((bits, gs), pd) in enumerate(zip(a['q'][tg], a.get('p', {}).get(tg, [0] * 36))):
            n = layer_tokens(cfg, li, NT); s = min(SINK, n); r = min(RES_L, n - s); t = min(THINK_RESIDUAL, n) if pd > 0 else n
            # newest-first: positions n-1 ... ; full-dim newest t; fp16 newest r; sink oldest s fp16 full
            nq = n - s - r                                          # quantized tokens (all older than residual)
            fp_full = s + min(r, t); fp_pru = r - min(r, t)
            q_full = max(0, t - r) if pd > 0 else nq; q_pru = nq - q_full
            dfull, dpru = nh * H, nh * (H - pd)
            br[f'{tg}_fp16'] += 2 * (fp_full * dfull + fp_pru * dpru)
            for ntok, dim in ((q_full, dfull), (q_pru, dpru)):
                if ntok <= 0 or dim <= 0: continue
                if bits >= 16: br[f'{tg}_fp16'] += 2 * ntok * dim; continue
                if tg == 'k':
                    ng = int(math.ceil(ntok / gs)); full_g = ntok // gs; rem = ntok - full_g * gs
                    br['k_codes'] += dim * (full_g * kp(gs, bits) + (kp(rem, bits) if rem else 0)); br['k_meta'] += dim * ng * 4
                else:
                    br['v_codes'] += ntok * nh * sum(kp(min(gs, (H - pd) - j), bits) for j in range(0, H - pd, gs)); br['v_meta'] += ntok * nh * group_meta_bytes(H - pd, gs)
            if pd > 0: br[f'{tg}_mask'] += mask_bytes(nh, H)
    br['embed_lmhead'] = int(cfg['vocab_size']) * int(cfg['hidden_size']) * 2 * 2
    br['norms'] = int(cfg['n_norm']) * int(cfg['hidden_size']) * 2 + 36 * 2 * H * 2
    if const == 'code': br['rotary_cache'] = int(cfg['max_position_embeddings']) * H * 2
    else: br['rotary_inv_freq'] = (H // 2) * 4
    return sum(br.values()), dict(br)
ARCHS = []
for arm, D in (('s0le', S0), ('knap', KN)):
    for r in csv.DictReader(open(f'{D}/archs.csv')):
        i = int(r['idx'])
        if arm == 'knap' and i % 2 == 0: continue                  # finals even idx = an older 'ours' arm, not a comparator here
        ARCHS.append(dict(arm=arm, idx=i, budget=r['budget'], reported_gib=float(r['memory_gib']) if r.get('memory_gib') else None, a=json.loads(r['arch_json'])))
MEM = []
for x in ARCHS:
    code = int(round(get_net_info(x['a'], cfg, GS, n_token=NT, residual_length=RES_L, attn_sink=SINK)['memory']))
    rc, br = recount(x['a'], 'code'); rd, _ = recount(x['a'], 'deployed'); rk, _ = recount(x['a'], 'deployed', 'kivi')
    bb = int(math.floor(float(x['budget']) * 2 ** 30))   # cap = float(3-decimal string) GiB exactly (twin/qwen3_finals.py:41); bytes <= B*2^30 <=> bytes <= floor
    ref = code if x['reported_gib'] is None else int(round(x['reported_gib'] * 2 ** 30))
    MEM.append(dict(arm=x['arm'], idx=x['idx'], budget=x['budget'], budget_bytes=bb, reported_gib_field=x['reported_gib'], code_bytes=code,
                    recount_bytes=rc, recount_deployed_bytes=rd, recount_kivi_word_bytes=rk, disc_bytes=rc - code, disc_deployed_pct_budget=100 * (rd - code) / bb, disc_kivi_word_pct_budget=100 * (rk - code) / bb, disc_pct_budget=100 * (rc - code) / bb,
                    disc_reported_field_pct=None if x['reported_gib'] is None else 100 * (ref - code) / bb,
                    feasible_code=code <= bb, feasible_recount=rc <= bb, feasible_recount_deployed=rd <= bb, feasible_recount_kivi_word=rk <= bb,
                    slack_code=bb - code, slack_recount=bb - rc, slack_deployed=bb - rd, slack_kivi_word=bb - rk, breakdown=br))
ORD = {}
for B in BL:
    k = next(r for r in MEM if r['arm'] == 'knap' and r['budget'] == B); s = next(r for r in MEM if r['arm'] == 's0le' and r['budget'] == B)
    ORD[B] = dict(knap_minus_s0le_code=k['code_bytes'] - s['code_bytes'], knap_minus_s0le_recount=k['recount_bytes'] - s['recount_bytes'],
                  knap_minus_s0le_deployed=k['recount_deployed_bytes'] - s['recount_deployed_bytes'], knap_minus_s0le_kivi_word=k['recount_kivi_word_bytes'] - s['recount_kivi_word_bytes'])
    ORD[B]['order_reversed'] = bool(np.sign(ORD[B]['knap_minus_s0le_code']) != np.sign(ORD[B]['knap_minus_s0le_recount']))
    ORD[B]['order_reversed_any_convention'] = bool(any(np.sign(ORD[B]['knap_minus_s0le_code']) != np.sign(ORD[B][k]) for k in ('knap_minus_s0le_recount', 'knap_minus_s0le_deployed', 'knap_minus_s0le_kivi_word')))
QUAL = [r for r in MEM if r['budget'] in TARGETS and abs(r['disc_pct_budget']) > 0.5 and
        ((r['feasible_code'] and not r['feasible_recount']) or ORD[r['budget']]['order_reversed'])]     # eligibility LOSS only (audit r0)
SUMM2 = dict(configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal=len(QUAL), qualifying=[(r['arm'], r['budget']) for r in QUAL],
             max_abs_disc_pct_targets=max(abs(r['disc_pct_budget']) for r in MEM if r['budget'] in TARGETS),
             any_target_order_reversed=any(ORD[B]['order_reversed'] for B in TARGETS), ordering=ORD,
             eligibility_under_each_convention={f"{r['arm']}@{r['budget']}": dict(code=r['feasible_code'], recount_rotary_cache=r['feasible_recount'],
                 recount_inv_freq_only=r['feasible_recount_deployed'], recount_kivi_word=r['feasible_recount_kivi_word']) for r in MEM if r['budget'] in TARGETS},
             eligibility_status='UNRESOLVED: the target knapsack configurations are feasible under the project formula (the accounting the selection used) '
                                'and under the inv_freq-only recount, infeasible under the rotary-cache recount; no recount matches the runtime layout',
             cap_source='twin/qwen3_finals.py: budgets are the 3-decimal strings f"{a + p*(b-a):.3f}" (line 28) and the knapsack is selected with '
                        'TOT <= float(bb) in GiB (line 41); the cap is therefore exactly float(budget) * 2^30 bytes, and budget_bytes = floor of that is exact '
                        'for integer byte counts (no rounding uncertainty)',
             runtime_layout_facts=['weights are NOT packed at runtime (model/replace.py: packing=False, simulated quantization in fp16), so no deployed weight layout exists to verify',
                                   'KIVI KV codes are packed 32//bits per int32 word (quant/kivi_utils/new_pack.py: feat_per_int = 32 // bits), i.e. 10 codes per word at 3 bits; variant recount_kivi_word uses this',
                                   'the KIVI attention sink is rounded up to a multiple of residual_length (model/KIVICache.py _sink_len: 8 -> 128 tokens) and the K residual is T mod residual_length; none of the recounts models this',
                                   'transformers 4.51.3 Qwen3RotaryEmbedding registers only inv_freq (non-persistent) and computes cos/sin per forward; the project formula counts a max_position_embeddings x head_dim fp16 table'])
with open(f'{OUT}/memory.csv', 'w') as f:
    cols = ['arm', 'idx', 'budget', 'budget_bytes', 'reported_gib_field', 'code_bytes', 'recount_bytes', 'recount_deployed_bytes', 'disc_bytes', 'disc_pct_budget',
            'feasible_code', 'feasible_recount', 'feasible_recount_deployed', 'recount_kivi_word_bytes', 'feasible_recount_kivi_word', 'slack_code', 'slack_recount', 'slack_deployed', 'slack_kivi_word']
    wr = csv.writer(f); wr.writerow(cols)
    for r in MEM: wr.writerow([r[c] for c in cols])
for r in MEM:
    if r['budget'] in TARGETS:
        P(f"{r['arm']:5s} {r['budget']}: budget {r['budget_bytes']} code {r['code_bytes']} recount {r['recount_bytes']} ({r['disc_pct_budget']:+.4f}% of budget) "
          f"deployed {r['recount_deployed_bytes']} feasible code/recount/deployed {r['feasible_code']}/{r['feasible_recount']}/{r['feasible_recount_deployed']}")
P(json.dumps(SUMM2, indent=1, default=str)); jdump(MEM, 'memory_recount.json'); jdump(SUMM2, 'memory_summary.json')

# ---------------------------------------------------------------- (7) auxiliary inventory
P('=== (7) auxiliary')
AUX = {}
fp = 'save/awq_table/2611262340_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_fp16ref'
AUX['fp16_archive_subdirs'] = sorted(os.listdir(fp))
AUX['fp16_helmet200_present'] = os.path.isdir(f'{fp}/m_helmet200_a100'); AUX['fp16_lb16k_present'] = os.path.isdir(f'{fp}/m_lb16k_a100')
AUX['fp16_rename_probe_tasks'] = sorted({x['task'] for x in map(json.loads, open(f'{REN}/Qwen3-8B_fp16.jsonl'))})
keys = collections.Counter(k for B in TARGETS for a in ('s0le', 'knap') for t in TASKS for x in RAW[(B, a)][t].values() for k in x)
AUX['row_fields'] = dict(keys); AUX['stop_record_fields_present'] = [k for k in keys if k in ('finish_reason', 'stop_reason', 'eos')]
AUX['stop_diagnostic'] = 'unresolved: no stored stop record' if not AUX['stop_record_fields_present'] else 'records present'
AUX['exclusive_win_counts'] = 'not computed: FP16 verdict outputs for HELMET-200 / LongBench-16K are not archived (only LongBench-E and the TREC/ICL rename probe)' \
    if not (AUX['fp16_helmet200_present'] and AUX['fp16_lb16k_present']) else 'available'
jkv = {B: dict(knap_100tok=sum(x['generated_tokens'] == 100 for x in RAW[(B, 'knap')]['H:json_kv'].values()),
               s0le_100tok=sum(x['generated_tokens'] == 100 for x in RAW[(B, 's0le')]['H:json_kv'].values()), n=len(RAW[(B, 'knap')]['H:json_kv'])) for B in TARGETS}
AUX['json_kv_rows_at_100_generated_tokens'] = jkv
P(json.dumps({k: v for k, v in AUX.items() if k != 'row_fields'}, indent=1)); jdump(AUX, 'auxiliary.json')

# ---------------------------------------------------------------- metrics.json
json.dump({'target_budgets_with_paired_95pct_panel_difference_interval_covering_zero': {'historical_six_minus_eight': [PRIMARY1]},
           'configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal': {'target_budget_archive': [len(QUAL)]}},
          open(f'{OUT}/metrics.json', 'w'), indent=1)
P('DONE')
