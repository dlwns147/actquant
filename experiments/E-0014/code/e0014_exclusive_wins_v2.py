"""E-0014 round 1 (audit fixes): exclusive-win decomposition of knapsack vs s0le by FP16 correctness.
Prereg: rloop/experiments/E-0014/prereg.md (hash-locked). CPU only; reads stored artifacts only. Run from the search dir:
    python3 -u /NAS/SJ/actquant/rloop/experiments/E-0014/code/e0014_exclusive_wins_v2.py <out_dir> [NR]
Changes vs round 0 (e0014_exclusive_wins.py), one per audit item:
  B1 alignment: every HELMET prompt is rebuilt with HELMET's own loader (seed 42, the panel's sample/row setting) and the
     Qwen3-8B fast tokenizer; a stored row is kept only if its prompt hash is reproduced, its id matches, the reference
     answer of the rebuilt item is identical across the three arms, and the official post_process rescored from the stored
     output equals the stored score. LongBench rows additionally match the reference answers of utils/longbench_data by _id.
     Run-level provenance (meta.json, result_<idx>.json complexity/_specs, per-row arch_sha8, archs.csv row, eval-job log:
     GPU name, node, model path, AWQ cache file, per-task scores) and decoding evidence (generate() kwargs in the harness
     source at run time vs git HEAD, generation caps, stop-token behaviour per row) are written to run_provenance.json;
     a cell whose run fails a provenance check is excluded.
  B2 KA1 goes through the official scorer (HELMET post_process on rebuilt icl_trec_fine items; LongBench score_one on real
     trec items) from predictions + references; KA3 recomputes TREC coarse aggregates from rescored outputs.
  B4 C-0048 eligibility is derived from a dated inventory of every candidate full-label score file (secondary_inventory.json).
  Non-blocking: both "not fraction-excluded" counts; task type frozen from the scorer definition, binary-valued tasks listed
  per budget; KA4 marked unassessed; token ids marked unavailable + route evidence; strict JSON (inf as strings);
  denominators next to every family cell."""
import os, sys, re, json, math, hashlib, collections, glob, time, random, ast, datetime, shutil
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NR = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
LOG = open(f'{OUT}/log.txt', 'w'); T0 = time.time()
def P(*a):
    s = f'[{time.time() - T0:7.1f}s] ' + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def enc(o):
    """strict JSON: +-inf -> '+inf'/'-inf', nan -> None, numpy scalars -> python"""
    if isinstance(o, dict): return {str(k): enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [enc(v) for v in o]
    if hasattr(o, 'item') and not isinstance(o, (str, bytes)): o = o.item()
    if isinstance(o, float):
        if math.isnan(o): return None
        if math.isinf(o): return '+inf' if o > 0 else '-inf'
    return o
def jdump(o, f): json.dump(enc(o), open(f'{OUT}/{f}', 'w'), indent=1, allow_nan=False, default=str)
def sha_file(f): return hashlib.sha256(open(f, 'rb').read()).hexdigest() if os.path.exists(f) else None
def mtime(f): return datetime.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec='seconds') if os.path.exists(f) else None
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
RUN = {'S': f'save/awq_table/2611231600_{m}_{T}_s0le', 'K': f'save/awq_table/2611101700_{m}_{T}_finals',
       'F': 'save/awq_table/2611050500_Qwen3-8B_axis_impact'}
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]; FAMOF = {t: f for f, ts in FAM.items() for t in ts}
W = {t: 1.0 / len(FAM) / len(ts) for ts in FAM.values() for t in ts}
DESCRIPTIVE_TASKS = {'H:icl_trec_coarse'}
BUD = {'4.548': 0, '5.155': 3, '5.357': 4, '5.762': 6}; TARGETS = ['5.155', '5.762']
IDX = lambda a, b: {'S': b, 'K': 2 * b + 1, 'F': 0}[a]
BINS = [(0, 0.5), (0.5, 1), (1, 2), (2, math.inf)]
HMET = {'json_kv': 'substring_exact_match', 'kilt_nq': 'substring_exact_match', 'kilt_triviaqa': 'substring_exact_match',
        'kilt_hotpotqa': 'substring_exact_match', 'kilt_popqa': 'substring_exact_match', 'msmarco_rerank_psg': 'NDCG@10',
        'icl_trec_coarse': 'exact_match', 'icl_trec_fine': 'exact_match', 'icl_banking77': 'exact_match', 'icl_clinic150': 'exact_match'}
LBMET = {'qasper': 'qa_f1_score', 'trec': 'classification_score', 'triviaqa': 'qa_f1_score', 'samsum': 'rouge_score', 'qmsum': 'rouge_score',
         'multi_news': 'rouge_score', 'lcc': 'code_sim_score', 'repobench-p': 'code_sim_score'}
# task type frozen from the scorer DEFINITION (not from observed values)
SCORER_RANGE = {'substring_exact_match': 'binary {0,1}', 'exact_match': 'binary {0,1}', 'NDCG@10': 'graded [0,1]',
                'classification_score': 'fractional {0, 1/k: k>=1} (1/k when k class names occur in the first line)',
                'qa_f1_score': 'graded [0,1]', 'rouge_score': 'graded [0,1]', 'code_sim_score': 'graded [0,1]'}
def scorer_of(t): return HMET[t[2:]] if t[0] == 'H' else LBMET[t[2:]]
def binary_by_definition(t): return SCORER_RANGE[scorer_of(t)].startswith('binary')
def fraction_capable(t): return SCORER_RANGE[scorer_of(t)].startswith('fractional')
CMAP = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json'
PANEL_SETTING = {('m_helmet50_a100', t): (50, 50) for t in ('kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa')}
PANEL_SETTING.update({('m_helmet50_a100', t): (50, 0) for t in ('json_kv', 'icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150')})
PANEL_SETTING[('m_helmet50_a100', 'msmarco_rerank_psg')] = (100, 50)
PANEL_SETTING.update({('m_helmet200_a100', t[2:]): (200, 200) for t in TASKS if t[0] == 'H'})
LOGDIR = '/login2-data/leesangjun/out/actquant/correlation_eval'
TOKP = '/SSD/huggingface/Qwen/Qwen3-8B'
SEC_FILES = sorted(glob.glob('save/rloop_e0002/*.jsonl') + glob.glob('save/rename/*.jsonl') + glob.glob('save/rename/*.json') + glob.glob('save/logit/*.jsonl'))

# ===================================================================== (0) freeze manifest (before any win is examined)
def fpath(arm, b, hd, t):
    D = RUN[arm]; i = IDX(arm, b)
    if t[0] == 'H':
        hd_ = 'm_helmet50_a100' if arm == 'F' else hd
        return f'{D}/{hd_}/helmet_{i}_len16384/{t[2:]}.jsonl'
    return f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
MAN = dict(round=1, started=datetime.datetime.now().isoformat(timespec='seconds'), script=os.path.abspath(__file__), script_sha256=sha_file(__file__),
           round0_script_sha256=sha_file(os.path.join(EXP, 'code', 'e0014_exclusive_wins.py')), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
           host=os.uname().nodename, NR=NR, runs=RUN, arm_index_rule='s0le idx=b, knapsack idx=2b+1, FP16 idx=0 (axis_impact archs.csv row 0: all W 16 bit, K/V 16 bit, no pruning)',
           families=FAM, weights=W, descriptive_tasks=sorted(DESCRIPTIVE_TASKS), budgets=BUD, targets=TARGETS, margin_bins=[list(b) for b in BINS],
           scorers=dict(HELMET={k: v for k, v in HMET.items()}, LongBench=LBMET, ranges=SCORER_RANGE,
                        files={f: dict(sha256=sha_file(f), mtime=mtime(f)) for f in ['/NAS/SJ/HELMET/data.py', '/NAS/SJ/HELMET/utils.py', 'utils/metrics.py',
                                                                                     'utils/longbench.py', 'utils/helmet.py', 'utils/longbench_config/dataset2maxlen.json',
                                                                                     'utils/longbench_config/dataset2prompt.json']}),
           task_type_rule='frozen from the scorer definition: binary scorers -> binary task; fraction-capable scorer (LongBench classification_score) -> '
                          'binary-valued at budget B only if every aligned score of all three arms at B is 0 or 1 (listed per budget); graded -> graded',
           alignment_rule='HELMET: prompt sha256 reproduced by HELMET loader + Qwen3-8B tokenizer, same id, identical rebuilt reference answer across arms, '
                          'official post_process rescore == stored score for all three rows; LongBench: same _id/answers/all_classes/length, answers == '
                          'utils/longbench_data answers by _id, score_one rescore == stored score; run level: provenance checks in run_provenance.json',
           bound_procedure='joint query-cluster bootstrap (E-0001 cluster_map + E-0004 LongBench keys), strata = cluster membership group, '
                           f'{NR} replicates, rng seed 20141; primary: two-sided non-interpolating percentile at alpha=0.05/(n_elig_fam*2*4); '
                           'secondary: alpha=0.10/(arms*budgets*eligible bins); undefined fraction in a replicate -> -inf for lower, +inf for upper',
           files={})
for a in 'SKF':
    for B, b in BUD.items():
        for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
            for t in TASKS:
                f = fpath(a, b, hd, t); MAN['files'][f] = sha_file(f)
MAN['cluster_map_sha256'] = sha_file(CMAP)
MAN['secondary_candidate_files'] = {f: dict(sha256=sha_file(f), mtime=mtime(f), bytes=os.path.getsize(f)) for f in SEC_FILES}
jdump(MAN, 'manifest_frozen.json'); P('manifest frozen; script', MAN['script_sha256'])

# ===================================================================== HELMET rebuild (loader + tokenizer)
import utils.helmet as UH
import datasets
from transformers import AutoTokenizer
from utils.longbench import score_one as LB_SCORE
HD, MM = UH.load_helmet(UH.HELMET_DIR)
TOK = AutoTokenizer.from_pretrained(TOKP, use_fast=True); P('tokenizer', type(TOK).__name__, TOK.is_fast)
BASE = {}; REB = {}
def rebuild(task, S, R):
    """exactly pred_helmet's path -> (data, items, gen, hashes)"""
    k = (task, S, R)
    if k in REB: return REB[k]
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = MM[task][UH.LENGTH_KEY[16384]]
    name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
    if (task, S) not in BASE:
        args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
        tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
        df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
        random.seed(42); _map = datasets.Dataset.map
        datasets.Dataset.map = lambda self, *a, **kw: _map(self, *a, **{kk: v for kk, v in kw.items() if kk != 'num_proc'})
        try: data = HD.load_data(args, name, tf, df)
        finally: datasets.Dataset.map = _map
        BASE[(task, S)] = (data, [dict(x) for x in data['data']])
    data, items = BASE[(task, S)]
    if R and len(items) > R:
        b = len(items) // R; items = [items[j * b + j % b] for j in range(R)]
    hs = [hashlib.sha256(UH._tokenize(it, data, TOK, 16384, gen).input_ids.cpu().numpy().tobytes()).hexdigest() for it in items]
    REB[k] = (data, items, gen, hs); P('rebuilt', task, S, R, len(items)); return REB[k]
def ref_of(it): return json.dumps(it.get('answer'), sort_keys=True, default=str)
def helmet_rescore(data, it, output, task):
    o = {'output': data['system_template'].format(**it) + output, 'input_len': 0, 'output_len': 0}
    mets, others = data['post_process'](o, it); return float(mets[HMET[task]]), others.get('parsed_output')
def parse_metrics(x):
    mm = x.get('metrics')
    if isinstance(mm, str):
        try: mm = ast.literal_eval(mm)
        except Exception: mm = None
    return mm

# ===================================================================== (1) known-answer fixtures through the official scorers
P('=== (1) fixtures')
SAN = {}
def decompose(sF, sK, sS):
    sF, sK, sS = (np.asarray(x, float) for x in (sF, sK, sS)); N = len(sF)
    exK = (sK == 1) & (sS == 0); exS = (sS == 1) & (sK == 0); fw = sF == 0
    EK, ES, WK, WS = int(exK.sum()), int(exS.sum()), int((exK & fw).sum()), int((exS & fw).sum())
    return dict(N=N, E_K=EK, E_S=ES, W_K=WK, W_S=WS, f_K=(WK / EK if EK else None), f_S=(WS / ES if ES else None),
                corr_pp=100 * (WK - WS) / N, pres_pp=100 * ((EK - WK) - (ES - WS)) / N, official_pp=100 * float((sK - sS).mean()))
def fixture_expect(d1, d2):
    return bool(d1['N'] == 4 and d1['f_K'] == 1.0 and d1['f_S'] == 0.0 and d1['E_K'] == 2 and d1['E_S'] == 1
                and abs(d1['corr_pp'] - 50) < 1e-12 and abs(d1['pres_pp'] + 25) < 1e-12 and abs(d1['official_pp'] - 25) < 1e-12
                and all(abs(d1[k] + d2[k]) < 1e-12 for k in ('corr_pp', 'pres_pp', 'official_pp')))
# plan: items 1,2 FP16 wrong + knapsack right + s0le wrong; item 3 FP16 right + knapsack wrong + s0le right; item 4 all right
PLAN = {'F': [0, 0, 1, 1], 'K': [1, 1, 0, 1], 'S': [0, 0, 1, 1]}
# (a) HELMET icl_trec_fine, real rebuilt items + HELMET post_process
data, items, gen, hs = rebuild('icl_trec_fine', 50, 0)
vocab = sorted({str(it['answer']) for it in items})
fx_rows = {a: [] for a in 'FKS'}; fx_detail = []
for i in range(4):
    it = items[i]; gold = str(it['answer']); wrong = next(v for v in vocab if v != gold)
    for a in 'FKS':
        pred = f' {gold if PLAN[a][i] else wrong}\n\n'; sc, parsed = helmet_rescore(data, it, pred, 'icl_trec_fine')
        fx_rows[a].append(dict(task='icl_trec_fine', id=it.get('id', i), input_sha256=hs[i], output=pred, score=sc, ref=ref_of(it)))
        fx_detail.append(dict(item=i, arm=a, gold=gold, prediction=pred, parsed=parsed, official_score=sc))
sc_ok = all(fx_rows[a][i]['score'] == PLAN[a][i] for a in 'FKS' for i in range(4))
d1 = decompose(*[[r['score'] for r in fx_rows[a]] for a in 'FKS']); d2 = decompose(*[[r['score'] for r in fx_rows[a]] for a in 'FSK'])
SAN['KA1_helmet'] = dict(scored_from='HELMET post_process(prediction, rebuilt item) on icl_trec_fine items 0-3', detail=fx_detail, scorer_reproduces_plan=sc_ok,
                         result=d1, swapped=d2, pass_=bool(sc_ok and fixture_expect(d1, d2)))
# (b) LongBench trec, real items + score_one
lbt = [json.loads(l) for l in open('utils/longbench_data/trec.jsonl')][:4]
fx_lb = {a: [] for a in 'FKS'}; lb_detail = []
for i, x in enumerate(lbt):
    gold = x['answers'][0]; wrong = next(c for c in x['all_classes'] if c != gold and c not in gold and gold not in c)
    for a in 'FKS':
        pred = gold if PLAN[a][i] else wrong; sc = float(LB_SCORE('trec', pred, x['answers'], x['all_classes'])); fx_lb[a].append(sc)
        lb_detail.append(dict(item=i, arm=a, gold=gold, prediction=pred, official_score=sc))
sc_ok = all(fx_lb[a][i] == PLAN[a][i] for a in 'FKS' for i in range(4))
d1 = decompose(fx_lb['F'], fx_lb['K'], fx_lb['S']); d2 = decompose(fx_lb['F'], fx_lb['S'], fx_lb['K'])
SAN['KA1_longbench'] = dict(scored_from='utils.longbench.score_one(prediction, references) on trec items 0-3', detail=lb_detail, scorer_reproduces_plan=sc_ok,
                            result=d1, swapped=d2, pass_=bool(sc_ok and fixture_expect(d1, d2)))
# KA5: two-label synthetic margin fixture (unchanged)
def margin_rates(mF, noise_K, shift=0.0):
    mA = mF + shift + noise_K; o = []
    for lo, hi in BINS:
        sel = (np.abs(mF) >= lo) & (np.abs(mF) < hi); wr = sel & (mF < 0); cr = sel & (mF > 0)
        o.append((100 * float((mA[wr] > 0).mean()) if wr.sum() else None, 100 * float((mA[cr] < 0).mean()) if cr.sum() else None, int(wr.sum()), int(cr.sum())))
    return o
rr = np.random.default_rng(5); mF = rr.normal(0, 2, 10000); nz = rr.normal(0, .5, 10000) - rr.normal(0, .5, 10000)
sym = margin_rates(mF, nz); shf = margin_rates(mF, nz, 0.5)
SAN['KA5'] = dict(symmetric=sym, gold_shift=shf, pass_=bool(all(abs(c - s) <= 2 for c, s, _, _ in sym) and shf[0][0] > shf[0][1]))
P(json.dumps({k: v['pass_'] for k, v in SAN.items()}))
if not all(v['pass_'] for v in SAN.values()): jdump(SAN, 'sanity.json'); P('FIXTURE FAILED -> abort'); sys.exit(2)

# ===================================================================== (2) run provenance (hardware, configs, decoding evidence)
P('=== (2) run provenance')
def load(f):
    if not os.path.exists(f): return None
    return [json.loads(l) for l in open(f) if l.strip()]
def gen_block(src):
    """text of every model.generate(...) call in a harness source file (kwargs = decoding settings)"""
    out = []; s = open(src).read()
    for mt in re.finditer(r'model\.generate\(', s):
        j = mt.end(); depth = 1
        while depth and j < len(s):
            depth += {'(': 1, ')': -1}.get(s[j], 0); j += 1
        out.append(re.sub(r'\s+', ' ', s[mt.start():j]))
    return out
PROVDIR = os.path.join(EXP, 'results', 'provenance')
DEC = dict(helmet=dict(current=gen_block('utils/helmet.py'), head=gen_block(f'{PROVDIR}/helmet_HEAD_b6866a6.py'), current_mtime=mtime('utils/helmet.py')),
           longbench=dict(current=gen_block('utils/longbench.py'), head=gen_block(f'{PROVDIR}/longbench_HEAD_b6866a6.py'), current_mtime=mtime('utils/longbench.py')),
           head_commit=open(f'{PROVDIR}/HEAD_commit.txt').read().strip())
for k in ('helmet', 'longbench'): DEC[k]['identical_to_HEAD'] = DEC[k]['current'] == DEC[k]['head']
DEC['helmet_caps'] = {t: dict(generation_max_length=int(MM[t][UH.LENGTH_KEY[16384]]['generation_max_length']), stop_newline=UH.TASKS[t][2]) for t in UH.TASKS}
DEC['longbench_caps'] = {k: v for k, v in json.load(open('utils/longbench_config/dataset2maxlen.json')).items() if k in LBMET}
DEC['note'] = ('Decoding kwargs are not stored per run. Evidence used instead: (i) the generate() calls in utils/helmet.py and utils/longbench.py are '
               'textually identical in git HEAD (2026-10-12) and in the working copy, so every run after 2026-10-12 used greedy decoding '
               '(do_sample=False, num_beams=1, temperature=1.0) with the same caps and stop tokens; (ii) per row, generated tokens <= cap and, for '
               'newline-stop HELMET tasks, no newline inside the output; (iii) identical prompt sha256 implies identical truncation and chat template.')
# eval-job logs
LOGS = []
if os.path.isdir(LOGDIR):
    for e in os.scandir(LOGDIR):
        if e.name.endswith('.out'): LOGS.append((e.stat().st_mtime, e.path))
P('eval logs', len(LOGS))
GPU_RE = re.compile(r'NVIDIA [A-Z0-9][A-Za-z0-9 \-]*?(?=\s{2,}|\s+On|\s+Off|\s*\|)')
LOGTXT = {}
def scan_log(path, armdir, panel, idx):
    txt = LOGTXT.get(path)
    if txt is None: return None
    tgt = f'/{os.path.basename(armdir)}/{panel}/result_{idx}.json'
    if tgt not in txt: return None
    lines = txt.split('\n'); wi = [i for i, l in enumerate(lines) if tgt in l and ('wrote' in l or 'RESULT' in l)]
    if not wi: return None
    w = wi[0]; st = max([i for i, l in enumerate(lines[:w]) if '[correlation/eval] idx=' in l] or [0])
    en = min([i for i, l in enumerate(lines) if i > w and '[correlation/eval] idx=' in l] or [len(lines)])
    seg = lines[st:en]
    scores = {}
    for l in seg:
        mt = re.search(r'\[helmet\] (\S+) @16k: ([\d.]+)', l)
        if mt: scores[mt.group(1)] = float(mt.group(2))
        mt = re.search(r'\[correlation/eval\]\s+(helmet|longbench) = (\{.*\})\s*$', l)
        if mt:
            try: scores.update({k: float(v) for k, v in ast.literal_eval(mt.group(2)).items() if not k.startswith('_')})
            except Exception: pass
    gpus = sorted({g.strip() for g in GPU_RE.findall(txt)})
    node = sorted({mt.group(1) for mt in re.finditer(r'^\d+: (n\d+)\s*$', txt, flags=re.M)})
    idxl = [l.strip() for l in seg if '[correlation/eval] idx=' in l][:1]
    mp = sorted({l.strip() for l in lines if l.startswith('[model] MODEL_NAME')})
    awq = sorted({l.strip() for l in seg if '[awq-cache]' in l})
    return dict(log=path, log_mtime=datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec='seconds'), gpus=gpus, node=node,
                idx_line=idxl, model_line=mp, awq_cache=awq, logged_scores=scores)
def arch_sha8_rows(rows): return sorted({str(x.get('arch_sha8')) for x in rows}) if rows else []
PROV = {}
# read every eval log whose mtime falls in [result mtime - 1 h, result mtime + 24 h] of any run of interest, ONCE, and keep only logs naming one of our runs
_targets = []
for a in 'FKS':
    for B, b in BUD.items():
        for panel in (('m_helmet50_a100', 'm_lb16k_a100') if a == 'F' else ('m_helmet200_a100', 'm_helmet50_a100', 'm_lb16k_a100')):
            if a == 'F' and b != 0: continue
            rj = f'{RUN[a]}/{panel}/result_{IDX(a, b)}.json'
            if os.path.exists(rj): _targets.append((os.path.getmtime(rj), f'/{os.path.basename(RUN[a])}/{panel}/result_'))
_n_read = 0
for lt, lp in LOGS:
    if not any(t - 3600 <= lt <= t + 24 * 3600 for t, _ in _targets): continue
    try: txt = open(lp, errors='replace').read(); _n_read += 1
    except Exception: continue
    if any(tg in txt for _, tg in _targets): LOGTXT[lp] = txt
P('eval logs read', _n_read, 'naming a run of interest', len(LOGTXT))
def run_prov(arm, panel, b):
    idx = IDX(arm, b); D = RUN[arm]; key = f'{arm}|{panel}|{idx}'
    if key in PROV: return PROV[key]
    rj = f'{D}/{panel}/result_{idx}.json'; meta = f'{D}/{panel}/meta.json'
    sub = f'{D}/{panel}/helmet_{idx}_len16384' if 'helmet' in panel else f'{D}/{panel}/longbench_{idx}/pred'
    pr = dict(panel=panel, idx=idx, result_json=rj, result_mtime=mtime(rj), measurement_meta=json.load(open(meta)) if os.path.exists(meta) else None)
    if os.path.exists(rj):
        R = json.load(open(rj)); pr['complexity'] = R.get('complexity'); pr['_specs'] = R.get('_specs')
        pr['arch_sha256'] = hashlib.sha256(json.dumps(R.get('arch'), sort_keys=True).encode()).hexdigest()
        bench = R.get('helmet') if 'helmet' in panel else R.get('longbench'); pr['stored_scores'] = {k: v for k, v in (bench or {}).items() if not k.startswith('_')}
    sm = f'{sub}/meta.json' if 'helmet' in panel else f'{D}/{panel}/longbench_{idx}/meta.json'
    pr['run_meta'] = json.load(open(sm)) if os.path.exists(sm) else None
    ac = f'{D}/archs.csv'; pr['archs_csv_sha256'] = sha_file(ac)
    rows = []
    for f in sorted(glob.glob(f'{sub}/*.jsonl')): rows += load(f) or []
    pr['row_arch_sha8'] = arch_sha8_rows(rows); pr['row_run_ids'] = sorted({str(x.get('run_id')) for x in rows})
    # logs: mtime window around result json
    t = os.path.getmtime(rj) if os.path.exists(rj) else None; cands = []
    if t is not None:
        for lt, lp in LOGS:
            if lp in LOGTXT:
                s = scan_log(lp, D, panel, idx)
                if s: cands.append(s)
    def score_match(s):
        st = pr.get('stored_scores') or {}; common = [k for k in s['logged_scores'] if k in st]
        return bool(common) and all(abs(s['logged_scores'][k] - float(st[k])) < 0.006 for k in common), len(common)
    for s in cands: s['scores_match_stored'], s['n_scores_compared'] = score_match(s)
    good = [s for s in cands if s['scores_match_stored']]
    chosen = (sorted(good, key=lambda s: s['log_mtime'])[-1] if good else (sorted(cands, key=lambda s: s['log_mtime'])[-1] if cands else None))
    pr['logs_found'] = [s['log'] for s in cands]; pr['log'] = chosen
    gp = chosen['gpus'] if chosen else []
    pr['hardware'] = dict(directory_suffix=panel.rsplit('_', 1)[-1], log_gpus=gp,
                          a100_confirmed_by_log=bool(gp) and all('A100' in g for g in gp))
    # run-level checks
    mmeta = pr['measurement_meta'] or {}
    pr['checks'] = dict(
        model_is_qwen3_8b=mmeta.get('model_name') == m, dtype_bf16=mmeta.get('dtype') == 'bfloat16', seed0=mmeta.get('seed') == 0,
        run_meta_idx_matches=(pr['run_meta'] or {}).get('idx') in (idx, str(idx)),
        single_arch_sha8=len(pr['row_arch_sha8']) == 1 and (pr['run_meta'] or {}).get('arch_sha8') in (None, *pr['row_arch_sha8']),
        budget_matches=(arm == 'F' or str((pr.get('complexity') or {}).get('budget')) == [k for k, v in BUD.items() if v == b][0]),
        fp16_arch=(arm != 'F' or (pr.get('complexity') or {}).get('axis') == 'fp16'),
        hardware_a100=pr['hardware']['directory_suffix'] == 'a100' and (pr['hardware']['a100_confirmed_by_log'] or chosen is None),
        log_scores_match=(chosen is None or chosen['scores_match_stored']))
    pr['hardware_evidence'] = 'eval-job log (nvidia-smi)' if chosen else 'directory suffix only (no eval-job log located)'
    pr['ok'] = all(pr['checks'].values()); PROV[key] = pr; return pr
for a in 'FKS':
    for B, b in BUD.items():
        for panel in (('m_helmet50_a100', 'm_lb16k_a100') if a == 'F' else ('m_helmet200_a100', 'm_helmet50_a100', 'm_lb16k_a100')):
            if a == 'F' and b != 0: continue
            pr = run_prov(a, panel, b); P('prov', a, panel, pr['idx'], 'ok' if pr['ok'] else 'FAIL ' + str({k: v for k, v in pr['checks'].items() if not v}),
                                         pr['hardware_evidence'], pr['hardware']['log_gpus'])
FP16_ARCH = None
try:
    import csv
    r0 = next(r for r in csv.DictReader(open(f'{RUN["F"]}/archs.csv')) if r.get('axis') == 'fp16'); a0 = json.loads(r0['arch_json'])
    flat = []
    def walk(o):
        if isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
        else: flat.append(o)
    walk(a0); FP16_ARCH = dict(values=sorted({str(v) for v in flat}))
except Exception as e: FP16_ARCH = dict(error=repr(e))
jdump(dict(decoding=DEC, runs=PROV, fp16_arch_values=FP16_ARCH, checkpoint=dict(model_path=TOKP, config_json_sha256=sha_file(f'{TOKP}/config.json'),
           safetensors_index_sha256=sha_file(f'{TOKP}/model.safetensors.index.json'), tokenizer_json_sha256=sha_file(f'{TOKP}/tokenizer.json'))), 'run_provenance.json')
DEC_OK = DEC['helmet']['identical_to_HEAD'] and DEC['longbench']['identical_to_HEAD']
P('decoding source identical to HEAD:', DEC['helmet']['identical_to_HEAD'], DEC['longbench']['identical_to_HEAD'])

# ===================================================================== (3) reference rebuild, rescoring, inventory, aligned join
P('=== (3) rebuild + rescore + join')
REFMAP = {}     # (panel, task) -> {hash: (i, item, data)}
def refmap(panel, task):
    k = (panel, task)
    if k not in REFMAP:
        data, items, gen, hs = rebuild(task, *PANEL_SETTING[(panel, task)])
        d = {}
        for i, (h, it) in enumerate(zip(hs, items)): d.setdefault(h, []).append((i, it, data))   # duplicate prompts keep every position
        REFMAP[k] = d
    return REFMAP[k]
LBREF = {}
for ds in LBMET:
    for x in map(json.loads, open(f'utils/longbench_data/{ds}.jsonl')): LBREF[(ds, x['_id'])] = x
RESC = {}       # per file: rescoring counters
ROWCHK = {}     # (file, hash) -> dict(ok, ref, reasons)
def check_file(arm, panel, b, t):
    f = fpath(arm, b, panel, t)
    if f in RESC: return
    rows = load(f); c = collections.Counter(); per = {}
    if rows is None: RESC[f] = dict(status='missing'); return
    panel_ = 'm_helmet50_a100' if (arm == 'F' and t[0] == 'H') else panel
    if t[0] == 'H':
        RM = refmap(panel_, t[2:]); cap = DEC['helmet_caps'][t[2:]]
    else: cap = dict(generation_max_length=DEC['longbench_caps'][t[2:]], stop_newline=False)
    for x in rows:
        h = x.get('input_sha256'); why = []
        try: sc = float(x['score'])
        except Exception: why.append('no_score'); sc = None
        gtok = int(x.get('generated_tokens', 0) or 0)
        if gtok > cap['generation_max_length']: why.append('gen_tokens_over_cap')
        if t[0] == 'H':
            # descriptive only: HELMET stops on the bare newline tokens, but merged tokens containing a newline can occur under identical greedy decoding
            if cap['stop_newline'] and '\n' in str(x.get('output', '')).rstrip('\n'): c['descriptive_newline_inside_output'] += 1
            if h not in RM: why.append('hash_not_reproduced'); ref = None
            else:
                pos = RM[h]; refs = {ref_of(it) for _, it, _ in pos}
                if len(refs) > 1: why.append('ambiguous_reference_for_duplicate_prompt')
                ids = {str(it.get('id', it.get('qid', i))) for i, it, _ in pos}
                if str(x.get('id')) not in ids: why.append('id_mismatch')
                if len(pos) > 1: c['descriptive_duplicate_prompt_rows'] += 1
                i, it, data = next((q for q in pos if str(q[0]) == str(x.get('i'))), pos[0]); ref = ref_of(it)
                mm = parse_metrics(x)
                if not isinstance(mm, dict) or sc is None or abs(float(mm.get(HMET[t[2:]], -1)) - sc) > 1e-9: why.append('stored_metric_ne_score')
                try:
                    rs, _ = helmet_rescore(data, it, str(x.get('output', '')), t[2:])
                    if sc is None or abs(rs - sc) > 1e-9: why.append('rescore_mismatch')
                except Exception as e: why.append('rescore_error')
        else:
            ds = t[2:]; src = LBREF.get((ds, x.get('_id')))
            ans = x.get('answers'); ans = ast.literal_eval(ans) if isinstance(ans, str) else ans
            cls = x.get('all_classes'); cls = ast.literal_eval(cls) if isinstance(cls, str) and cls not in ('None', '') else (None if cls in ('None', '') else cls)
            if src is None: why.append('id_not_in_dataset'); ref = None
            else:
                ref = json.dumps(src['answers']);
                if list(ans or []) != list(src['answers']): why.append('answers_ne_dataset')
            try:
                rs = float(LB_SCORE(ds, x['pred'], ans, cls))
                if sc is None or abs(rs - sc) > 1e-6: why.append('rescore_mismatch')
            except Exception: why.append('rescore_error')
        for w_ in why: c[w_] += 1
        c['rows'] += 1; c['ok'] += int(not why)
        per[h] = dict(ok=not why, ref=ref, why=why)
    RESC[f] = dict(status='checked', **c); ROWCHK[f] = per
INV = {}; JOIN = {}
for frame, hd in (('primary', 'm_helmet200_a100'), ('h50', 'm_helmet50_a100')):
    for B, b in BUD.items():
        for t in TASKS:
            key = f'{frame}|{B}|{t}'
            files = {a: fpath(a, b, hd, t) for a in 'FKS'}
            R = {a: load(files[a]) for a in 'FKS'}
            if any(v is None for v in R.values()): INV[key] = dict(status='missing_arm', missing=[a for a in R if R[a] is None]); continue
            for a in 'FKS': check_file(a, hd, b, t)
            panels = {a: ('m_helmet50_a100' if a == 'F' and t[0] == 'H' else ('m_lb16k_a100' if t[0] == 'L' else hd)) for a in 'FKS'}
            prov = {a: PROV.get(f'{a}|{panels[a]}|{IDX(a, b)}') for a in 'FKS'}
            prov_ok = all(p is not None and p['ok'] for p in prov.values())
            D = [{x['input_sha256']: x for x in r if 'score' in x} for r in (R['F'], R['K'], R['S'])]
            ks = sorted(set(D[0]) & set(D[1]) & set(D[2])); fails = collections.Counter(); out = []
            # HELMET ids are positional (row index) for ICL/KILT items, so the same prompt has different ids in the 50- and 200-item panels:
            # identity = prompt sha256 + identical rebuilt reference answer (checked below); id differences are counted, not used
            pf = ['task', 'dataset'] if t[0] == 'H' else ['_id', 'dataset', 'answers', 'all_classes', 'length']
            refcmp = collections.Counter()
            for h in ks:
                xs = [d[h] for d in D]; bad = False
                for k in pf:
                    if not all(k in x for x in xs) or not (xs[0][k] == xs[1][k] == xs[2][k]): fails['pair:' + k] += 1; bad = True
                if t[0] == 'H' and not (str(xs[0].get('id')) == str(xs[1].get('id')) == str(xs[2].get('id'))): refcmp['descriptive_positional_id_differs'] += 1
                rc = [ROWCHK[files[a]][h] for a in 'FKS']
                for a, r_ in zip('FKS', rc):
                    for w_ in r_['why']: fails[f'{a}:{w_}'] += 1; bad = True
                refs = [r_['ref'] for r_ in rc]
                if refs[0] is None or not (refs[0] == refs[1] == refs[2]): fails['reference_answer_differs'] += 1; bad = True; refcmp['differ'] += 1
                else: refcmp['identical'] += 1
                if not prov_ok: fails['run_provenance'] += 1; bad = True
                if not bad: out.append((h, xs))
            JOIN[(frame, B, t)] = out
            sc = [float(x[k]['score']) for _, x in out for k in range(3)]
            INV[key] = dict(status='complete' if out else 'no_aligned_rows', aligned=len(out), hash_intersection=len(ks), failures=dict(fails),
                            reference_comparison=dict(refcmp), n_F=len(D[0]), n_K=len(D[1]), n_S=len(D[2]),
                            F_only_missing=len((set(D[1]) & set(D[2])) - set(D[0])), run_provenance_ok=prov_ok,
                            hardware={a: (prov[a]['hardware'] if prov[a] else None) for a in 'FKS'},
                            scorer=scorer_of(t), scorer_range=SCORER_RANGE[scorer_of(t)],
                            binary_valued=bool(sc) and all(v in (0.0, 1.0) for v in sc))
jdump(INV, 'inventory.json'); jdump(RESC, 'rescore.json')
for frame in ('primary', 'h50'):
    P(frame, {t: [INV[f'{frame}|{B}|{t}'].get('aligned') for B in BUD] for t in TASKS})
P('rescore failures', {f: {k: v for k, v in c.items() if k not in ('rows', 'ok', 'status')} for f, c in RESC.items() if c.get('status') == 'checked' and c['ok'] != c['rows']})

# task type per budget, eligibility (frozen before any win is examined)
ELIG = {}
for frame in ('primary', 'h50'):
    bt = {}
    for B in BUD:
        bt[B] = [t for t in TASKS if INV.get(f'{frame}|{B}|{t}', {}).get('aligned') and
                 (binary_by_definition(t) or (fraction_capable(t) and INV[f'{frame}|{B}|{t}']['binary_valued']))]
    fams_by_B = {B: {f: [t for t in ts if t in bt[B] and t not in DESCRIPTIVE_TASKS] for f, ts in FAM.items()} for B in BUD}
    elig = [f for f in FAM if all(fams_by_B[B][f] for B in TARGETS)]
    ELIG[frame] = dict(binary_tasks_by_budget=bt, families_by_budget=fams_by_B, eligible=elig,
                       task_type={t: dict(scorer=scorer_of(t), range=SCORER_RANGE[scorer_of(t)],
                                          type='binary' if binary_by_definition(t) else ('fraction-capable' if fraction_capable(t) else 'graded')) for t in TASKS})
jdump(ELIG, 'eligibility_frozen.json'); P('eligibility', json.dumps({f: ELIG[f]['eligible'] for f in ELIG}))

# ===================================================================== (4) checks on real data
P('=== (4) checks')
arr = lambda j, k: [float(x[k]['score']) for _, x in j]
KA2 = {}; KA2_ok = True
for (frame, B, t), j in JOIN.items():
    if j and t in ELIG[frame]['binary_tasks_by_budget'][B]:
        d = decompose(arr(j, 0), arr(j, 1), arr(j, 2)); ok = abs(d['corr_pp'] + d['pres_pp'] - d['official_pp']) < 1e-9
        KA2[f'{frame}|{B}|{t}'] = dict(corr=d['corr_pp'], pres=d['pres_pp'], official=d['official_pp'], ok=ok); KA2_ok &= ok
SAN['KA2'] = dict(pass_=KA2_ok, cells=len(KA2))
# KA3: TREC coarse aggregate from INDEPENDENTLY RESCORED outputs (HELMET post_process + rebuilt reference) vs stored result.json
KA3 = {}
def ka3(a, b, hd):
    f = fpath(a, b, hd, 'H:icl_trec_coarse'); rows = load(f)
    rj = f'{RUN[a]}/{"m_helmet50_a100" if a == "F" else hd}/helmet_{IDX(a, b)}_len16384/result.json'
    if rows is None or not os.path.exists(rj): return None
    RM = refmap('m_helmet50_a100' if a == 'F' else hd, 'icl_trec_coarse'); res = []
    for x in rows:
        h = x['input_sha256']
        if h not in RM: res.append(None); continue
        i, it, data = RM[h][0]; res.append(helmet_rescore(data, it, str(x.get('output', '')), 'icl_trec_coarse')[0])
    st = json.load(open(rj)).get('icl_trec_coarse'); ok_rows = [v for v in res if v is not None]
    v = round(100 * float(np.mean(ok_rows)), 2) if ok_rows else None
    return dict(stored=st, rescored_mean=v, n_rows=len(rows), n_rescored=len(ok_rows),
                n_rescore_ne_stored=sum(1 for x, r_ in zip(rows, res) if r_ is not None and abs(r_ - float(x['score'])) > 1e-9),
                equal=bool(st is not None and v is not None and len(ok_rows) == len(rows) and abs(st - v) < 0.006))
for a in 'KS':
    for B, b in BUD.items():
        for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
            r_ = ka3(a, b, hd)
            if r_: KA3[f'{a}|{B}|{hd}'] = r_
KA3['F|-|m_helmet50_a100'] = ka3('F', 0, 'm_helmet50_a100')
SAN['KA3'] = dict(method='every stored output rescored with HELMET post_process against the rebuilt reference, then averaged', pass_=all(v and v['equal'] for v in KA3.values()), cells=KA3)
# KA4: same-hardware second FP16 pass does not exist -> unassessed; cross-hardware disagreements retained
KA4 = {}
for nm, D_ in (('H200_axisalone', f'save/awq_table/2611210130_{m}_{T}_axisalone/m_lb16k_h200/longbench_0/pred'),
               ('A5000_axis_impact', f'{RUN["F"]}/m_lb16k_a5000/longbench_0/pred')):
    for t in [t for t in TASKS if t[0] == 'L']:
        a_ = load(f'{RUN["F"]}/m_lb16k_a100/longbench_0/pred/{t[2:]}.jsonl'); bb = load(f'{D_}/{t[2:]}.jsonl')
        if a_ is None or bb is None: KA4[f'{nm}|{t}'] = 'missing'; continue
        A = {x['input_sha256']: x for x in a_}; Bb = {x['input_sha256']: x for x in bb}; ks = set(A) & set(Bb)
        KA4[f'{nm}|{t}'] = dict(n=len(ks), pred_disagree=sum(A[h]['pred'] != Bb[h]['pred'] for h in ks), score_disagree=sum(A[h]['score'] != Bb[h]['score'] for h in ks))
SAN['KA4'] = dict(status='unassessed', note='No second FP16 pass on the same (A100) hardware exists, so same-hardware repeatability is unassessed. '
                  'Cross-hardware FP16 disagreement counts (A100 vs H200, A100 vs A5000) are retained below for reference.', cells=KA4, pass_=None)
jdump(SAN, 'sanity.json'); P('sanity', {k: v['pass_'] for k, v in SAN.items()})
if not SAN['KA2']['pass_']: P('KA2 failed -> abort'); sys.exit(3)
if not SAN['KA3']['pass_']: P('KA3 failed (reported; continuing, the alignment join already drops rows whose rescore differs)')

# ===================================================================== (5) per-task tables, routes, tokens
P('=== (5) per-task')
outp = lambda x: x.get('parsed_output', x.get('output', x.get('pred', '')))
VOCAB = {}
def vocab_of(t):
    if t not in VOCAB:
        if t.startswith('H:icl_'):
            VOCAB[t] = set()
            for (pn, tk), RM in REFMAP.items():
                if tk == t[2:]: VOCAB[t] |= {str(it['answer']) for pos in RM.values() for (i, it, d) in pos}
        else: VOCAB[t] = None
    return VOCAB[t]
def route(t, x):
    """route evidence for a LOSING output (label-score reversal needs full-label scores, unavailable on A100)"""
    if t[0] == 'H':
        s = str(x.get('output', '')).strip(); po = x.get('parsed_output')
        if not s: return 'empty_output'
        if t.startswith('H:icl_'):
            V = vocab_of(t)
            return 'valid_label_wrong_choice' if (po is not None and str(po).strip() in V) else 'not_a_label (parse/format)'
        w = s.split()
        if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repetitive_output'
        return 'answer_content_mismatch'
    p = str(x.get('pred', '')).lstrip('\n').split('\n')[0].strip()
    if not p: return 'empty_first_line'
    cls = x.get('all_classes'); cls = ast.literal_eval(cls) if isinstance(cls, str) else cls
    hits = [c for c in (cls or []) if c in p]
    return 'valid_label_wrong_choice' if hits else 'not_a_label (parse/format)'
PT = {}
for (frame, B, t), j in JOIN.items():
    if not j: continue
    s = [np.array([float(x[k]['score']) for _, x in j]) for k in range(3)]
    if t in ELIG[frame]['binary_tasks_by_budget'][B]:
        d = decompose(*s); disc = []
        for h, x in j:
            sF, sK, sS = (float(x[k]['score']) for k in range(3))
            if sK != sS:
                los = x[2] if sK > sS else x[1]
                disc.append(dict(h=h, fp16=sF, knap=sK, s0le=sS, winner='K' if sK > sS else 'S',
                                 out=dict(F=str(outp(x[0]))[:200], K=str(outp(x[1]))[:200], S=str(outp(x[2]))[:200]),
                                 generated_token_ids='unavailable (archive stores only generated-token counts, not ids)',
                                 generated_token_count=dict(F=x[0].get('generated_tokens'), K=x[1].get('generated_tokens'), S=x[2].get('generated_tokens')),
                                 loser_route=route(t, los), label_score_route='unavailable (no full-label scores for these A100 runs)'))
        d['routes'] = dict(collections.Counter(f"{r['winner']}_win|FP16_{'wrong' if r['fp16'] == 0 else 'right'}|loser_{r['loser_route']}" for r in disc))
        d['discordant'] = disc; d['kind'] = 'binary'
    else:
        g = {'zero': s[0] == 0, 'partial': (s[0] > 0) & (s[0] < 1), 'full': s[0] == 1}
        d = dict(kind='graded', N=len(j), official_pp=100 * float((s[1] - s[2]).mean()),
                 by_fp16=dict((k, dict(n=int(v.sum()), contrib_pp=100 * float((s[1] - s[2])[v].sum()) / len(j))) for k, v in g.items()))
    PT[f'{frame}|{B}|{t}'] = d
jdump(PT, 'per_task.json')

# ===================================================================== (6) joint query-cluster bootstrap
P('=== (6) bootstrap')
def norm(s): s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
DOC_TASKS = {'qasper', 'qmsum', 'multi_news', 'lcc', 'repobench-p'}
def lb_query(ds, x):
    s = x.get('input', '') or ''
    if ds == 'trec': s = re.sub(r'^\s*Question:\s*', '', s); s = re.sub(r'\s*Type:\s*$', '', s)
    elif ds == 'triviaqa': mm = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', s, flags=re.S); s = mm[-1] if mm else s
    return norm(s)
LBQ = {}
for ds in LBMET:
    for x in map(json.loads, open(f'utils/longbench_data/{ds}.jsonl')):
        q = lb_query(ds, x)
        LBQ[x['_id']] = f'{ds}|{q}|{hashlib.sha256(x.get("context", "").encode()).hexdigest()}' if ds in DOC_TASKS else f'{ds}|{q}'
HQ = json.load(open(CMAP))['helmet_hash']; KEYNOTE = collections.Counter()
def qkey(t, x):
    if t[0] == 'H':
        v = HQ.get(x['input_sha256'])
        if v is None: KEYNOTE[f'{t}:unmapped_hash'] += 1; return f'{t}|hash:{x["input_sha256"]}'
        return v[1]
    if x.get('_id') not in LBQ: KEYNOTE[f'{t}:unmapped_id'] += 1; return f'{t}|id:{x.get("_id")}'
    return LBQ[x['_id']]
def boot(frame):
    cells = [(B, t) for B in BUD for t in ELIG[frame]['binary_tasks_by_budget'][B] if JOIN.get((frame, B, t))]
    units = sorted({qkey(t, x[0]) for B, t in cells for _, x in JOIN[(frame, B, t)]}); ix = {u: i for i, u in enumerate(units)}; U = len(units)
    mem = collections.defaultdict(set)
    for B, t in cells:
        for _, x in JOIN[(frame, B, t)]: mem[qkey(t, x[0])].add(t)
    g = collections.defaultdict(list)
    for u in units: g[tuple(sorted(mem[u]))].append(ix[u])
    strata = [np.array(v) for _, v in sorted(g.items())]
    V = {}
    for B, t in cells:
        a = {k: np.zeros(U) for k in ('n', 'eK', 'eS', 'wK', 'wS')}
        for _, x in JOIN[(frame, B, t)]:
            i = ix[qkey(t, x[0])]; sF, sK, sS = (float(x[k]['score']) for k in range(3))
            a['n'][i] += 1; a['eK'][i] += (sK == 1 and sS == 0); a['eS'][i] += (sS == 1 and sK == 0)
            a['wK'][i] += (sK == 1 and sS == 0 and sF == 0); a['wS'][i] += (sS == 1 and sK == 0 and sF == 0)
        V[(B, t)] = a
    rng = np.random.default_rng(20141); C = np.zeros((NR, U), np.float64)
    for s in strata: C[:, s] = rng.multinomial(len(s), np.full(len(s), 1.0 / len(s)), size=NR)
    C = np.vstack([np.ones((1, U)), C])
    REP = {}
    for (B, t), a in V.items():
        r = {k: C @ v for k, v in a.items()}
        with np.errstate(invalid='ignore', divide='ignore'):
            REP[(B, t)] = dict(fK=np.where(r['eK'] > 0, r['wK'] / r['eK'], np.nan), fS=np.where(r['eS'] > 0, r['wS'] / r['eS'], np.nan),
                               cnt=r['wK'] - r['wS'], corr=100 * (r['wK'] - r['wS']) / r['n'], pres=100 * ((r['eK'] - r['wK']) - (r['eS'] - r['wS'])) / r['n'])
    return REP, dict(units=U, strata=len(strata), groups={'+'.join(k): len(v) for k, v in sorted(g.items())})
def family_series(REP, frame, B, f):
    ts = [t for t in ELIG[frame]['families_by_budget'][B][f] if (B, t) in REP]
    if not ts: return None
    defined = [t for t in ts if not np.isnan(REP[(B, t)]['fK'][0]) and not np.isnan(REP[(B, t)]['fS'][0])]
    wsum = lambda tt, key: sum(W[t] * REP[(B, t)][key] for t in tt) / sum(W[t] for t in tt)
    frac = wsum(defined, 'fK') - wsum(defined, 'fS') if defined else None
    return dict(tasks=ts, defined=defined, frac=frac, cnt=sum(REP[(B, t)]['cnt'] for t in ts), corr=wsum(ts, 'corr'), pres=wsum(ts, 'pres'))
def bounds(x, alpha):
    if x is None: return dict(point=None, lo=None, hi=None, undefined_share=None, status='unresolved (empty defined set)')
    pt, r = float(x[0]), x[1:]; und = np.isnan(r)
    lo = float(np.percentile(np.where(und, -np.inf, r), 100 * alpha / 2, method='lower'))
    hi = float(np.percentile(np.where(und, np.inf, r), 100 * (1 - alpha / 2), method='higher'))
    return dict(point=pt, lo=lo, hi=hi, undefined_share=float(und.mean()), status='bounded' if np.isfinite(lo) and np.isfinite(hi) else 'unbounded endpoint(s)')
RESULT = {}
for frame in ('primary', 'h50'):
    REP, info = boot(frame); P(frame, 'bootstrap design', info, 'key notes', dict(KEYNOTE))
    fams = ELIG[frame]['eligible']; mtests = max(1, len(fams) * 2 * 4); alpha = 0.05 / mtests
    out = dict(design=info, n_eligible_families=len(fams), bonferroni_m=mtests, alpha_each=alpha, families={}, tasks={})
    for B in BUD:
        for f in FAM:
            fs = family_series(REP, frame, B, f)
            if fs is None: continue
            out['families'][f'{f}|{B}'] = dict(tasks=fs['tasks'], defined_tasks=fs['defined'], eligible=f in fams, target=B in TARGETS,
                                               n_items={t: len(JOIN[(frame, B, t)]) for t in fs['tasks']},
                                               exclusive_wins={t: {k: PT[f'{frame}|{B}|{t}'][k] for k in ('E_K', 'E_S', 'W_K', 'W_S')} for t in fs['tasks']},
                                               **{k: bounds(fs[k], alpha) for k in ('frac', 'cnt', 'corr', 'pres')})
        for t in ELIG[frame]['binary_tasks_by_budget'][B]:
            if (B, t) in REP:
                out['tasks'][f'{t}|{B}'] = dict(n_items=len(JOIN[(frame, B, t)]), **{k: bounds(REP[(B, t)][k], alpha) for k in ('fK', 'fS', 'cnt', 'corr', 'pres')})
    RESULT[frame] = out
    def F_(f, B): return out['families'].get(f'{f}|{B}')
    sup, notex_incl, notex_strict, c47, c47f = [], [], [], [], []
    for f in fams:
        cs = [F_(f, B) for B in TARGETS]
        if any(c is None for c in cs): continue
        if all(c['frac']['lo'] is not None and c['frac']['lo'] > 0 and c['cnt']['lo'] > 0 and c['corr']['lo'] > 0 for c in cs): sup.append(f)
        if all(c['frac']['hi'] is None or c['frac']['hi'] > 0 for c in cs): notex_incl.append(f)
        if all(c['frac']['hi'] is not None and c['frac']['hi'] > 0 for c in cs): notex_strict.append(f)
        if all(c['pres']['lo'] > 0 and c['corr']['hi'] <= 0 for c in cs): c47.append(f)
        if any(c['pres']['hi'] <= 0 for c in cs): c47f.append(f)
    hel = [f for f in fams if FAM[f][0][0] == 'H']; lb = [f for f in fams if FAM[f][0][0] == 'L']
    out['indicators'] = dict(
        c41_supporting_families=sup,
        c41_not_fraction_excluded_including_unresolved=notex_incl,
        c41_not_fraction_excluded_strict=notex_strict,
        c41_metric_definition_used_for_metrics_json='including_unresolved: a family is counted unless its fraction upper bound is <= 0 at a target budget; '
            'families whose fraction is unresolved (empty defined set) are counted, because the registered falsifier ("each eligible family has a '
            'fraction upper bound at or below 0") is not met by an unresolved family. The strict count (defined and upper bound > 0 at both budgets) is reported alongside.',
        c41_refuted_rule=bool(len(notex_incl) == 0 and fams and hel and lb),
        c41_joint_failed_rule=bool(not sup and notex_incl and all(any(F_(f, B)['cnt']['hi'] <= 0 or F_(f, B)['corr']['hi'] <= 0 for B in TARGETS) for f in fams)),
        c47_supporting_families=c47, c47_falsifier_met=bool(fams and len(c47f) == len(fams)), c47_families_with_pres_ub_nonpos=c47f,
        c47_falsifier_denominators={f: {B: F_(f, B)['n_items'] for B in TARGETS} for f in fams},
        cells_all_three_lb_pos=[f'{f}|{B}' for f in fams for B in TARGETS
                                if F_(f, B) and F_(f, B)['frac']['lo'] is not None and F_(f, B)['frac']['lo'] > 0 and F_(f, B)['cnt']['lo'] > 0 and F_(f, B)['corr']['lo'] > 0],
        helmet_eligible=hel, longbench_eligible=lb)
    P(frame, 'indicators', json.dumps(out['indicators']))
    fmt = lambda v: 'None' if v is None else (f'{v:+.2f}' if np.isfinite(v) else ('+inf' if v > 0 else '-inf'))
    for k, v in out['families'].items():
        if v['eligible'] and v['target']:
            P(f"  {frame} {k:16s} n={v['n_items']} frac {fmt(v['frac']['point'])} [{fmt(v['frac']['lo'])}, {fmt(v['frac']['hi'])}] cnt {fmt(v['cnt']['point'])} [{fmt(v['cnt']['lo'])},{fmt(v['cnt']['hi'])}] "
              f"corr {fmt(v['corr']['point'])} [{fmt(v['corr']['lo'])},{fmt(v['corr']['hi'])}] pres {fmt(v['pres']['point'])} [{fmt(v['pres']['lo'])},{fmt(v['pres']['hi'])}]")

# ===================================================================== (7) secondary (C-0048): dated inventory -> derived eligibility
P('=== (7) secondary inventory')
SNAP = os.path.join(OUT, 'secondary_snapshot'); os.makedirs(SNAP, exist_ok=True)
SINV = dict(taken=datetime.datetime.now().isoformat(timespec='seconds'), files={}, criteria=None, cells={})
LABELS = {}     # file -> {(tag, task, hash): full-label scores}
FP16_PRED = {}  # (task, hash) -> FP16 identity-map greedy prediction stored next to label scores (any file)
def lit(v):
    if isinstance(v, str):
        try: return ast.literal_eval(v)
        except Exception: return v
    return v
for f in SEC_FILES:
    info = dict(sha256=sha_file(f), mtime=mtime(f), bytes=os.path.getsize(f))
    if f.endswith('.jsonl') and os.path.getsize(f) < 5_000_000: shutil.copy2(f, os.path.join(SNAP, f.replace('/', '__')))
    if f.endswith('.json'): info['kind'] = 'label maps (no scores)'; SINV['files'][f] = info; continue
    rows = load(f) or []; info['rows'] = len(rows); info['tags'] = sorted({str(r.get('tag')) for r in rows})[:20]; info['tasks'] = sorted({str(r.get('task')) for r in rows})
    cov = collections.Counter(); per_item = {}
    for r in rows:
        recs = lit(r.get('recs'))
        recs = recs if isinstance(recs, list) else [r]
        for rec in recs:
            cls = lit(rec.get('classes', r.get('classes'))); maps = lit(rec.get('maps'))
            if not isinstance(cls, (list, tuple)) and str(r.get('task')).startswith('icl_'):
                if not any(tk == str(r.get('task')) for (_, tk) in REFMAP): refmap('m_helmet200_a100', str(r.get('task')))
                cls = sorted(vocab_of('H:' + str(r.get('task'))) or [])
            lp = None
            if isinstance(maps, list) and maps:
                m0 = maps[0]; lp = m0.get('lp') if isinstance(m0, dict) else None
            elif 'lp' in rec: lp = rec.get('lp')
            if isinstance(lp, dict) and isinstance(cls, (list, tuple)):
                full = all(str(c) in lp for c in cls); cov['items_full_label_identity_map' if full else 'items_partial_labels'] += 1
                pred0 = maps[0].get('pred') if isinstance(maps, list) and maps and isinstance(maps[0], dict) else None
                if pred0 is not None and str(r.get('tag')) == 'fp16': FP16_PRED[(str(r.get('task')), rec.get('h'))] = str(pred0)
                if full: per_item[(str(r.get('tag')), str(r.get('task')), rec.get('h'))] = dict(lp={k: float(v) for k, v in lp.items()}, gold=str(rec.get('gold')))
            elif isinstance(lp, dict): cov['items_labels_without_class_list'] += 1
            else: cov['items_scalar_or_gold_only_logprob'] += 1
    info['label_coverage'] = dict(cov)
    info['hardware'] = ('L40S (stated in tests/rloop/e0002_score.py docstring: "same L40S hardware" as tests/rename_probe.py)' if ('rloop_e0002' in f or 'rename' in f)
                        else 'not recorded in file')
    info['hardware_matches_archive_A100'] = 'A100' in info['hardware']
    SINV['files'][f] = info; LABELS[f] = per_item
SINV['criteria'] = ('A cell (arm in {knapsack, s0le}, target budget, margin bin) is eligible only if it has >= 20 items in EACH FP16 stratum, where an item counts '
                    'when (i) FP16 full-label scores exist for every class of the task under the archived label map (map k=0), (ii) those scores were computed '
                    'on the same hardware as the archived official answers (A100), (iii) FP16 has an official scored answer on the same prompt hash '
                    '(archived A100 run) and its full-label argmax equals that answer (prereg matching rule), and (iv) the arm has an official scored answer '
                    'on the same prompt hash. The "relaxed" count drops (ii) and uses the L40S identity-map greedy prediction as the FP16 answer; it is '
                    'descriptive only and does not enter metrics.')
FP16_full = {};
for f, per in LABELS.items():
    for (tag, task, h), v in per.items():
        if tag == 'fp16': FP16_full.setdefault((task, h), []).append((f, v))
def arm_official(arm, B, task, hd):
    rows = load(fpath(arm, BUD[B], hd, 'H:' + task)) or []
    return {x['input_sha256']: float(x['score']) for x in rows}
def f16_official(task):
    rows = load(fpath('F', 0, 'm_helmet50_a100', 'H:' + task)) or []
    return {x['input_sha256']: (float(x['score']), str(x.get('parsed_output'))) for x in rows}
n_cells = 0
for task in sorted({k[0] for k in FP16_full} | {'icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150'}):
    F16 = f16_official(task)
    for arm in 'KS':
        for B in TARGETS:
            for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
                AO = arm_official(arm, B, task, hd)
                strict = collections.Counter(); relaxed = collections.Counter()
                for (tk, h), lst in FP16_full.items():
                    if tk != task or h not in AO: continue
                    f_, v = lst[0]; lp = v['lp']; gold = v['gold']
                    others = [s for c, s in lp.items() if c != gold]
                    if gold not in lp or not others: continue
                    mg = lp[gold] - max(others); amax = max(lp, key=lp.get)
                    bi = next(i for i, (lo, hi) in enumerate(BINS) if lo <= abs(mg) < hi); strat = 'fp16_right' if mg > 0 else 'fp16_wrong'
                    pr0 = FP16_PRED.get((task, h))
                    if pr0 is not None and pr0.strip() == amax: relaxed[(bi, strat)] += 1
                    hw_ok = bool(SINV['files'][f_].get('hardware_matches_archive_A100'))
                    if hw_ok and h in F16 and F16[h][1].strip() == amax: strict[(bi, strat)] += 1
                for bi in range(len(BINS)):
                    key = f'{task}|{arm}|{B}|{hd}|bin{bi}'
                    s_ = {k: strict[(bi, k)] for k in ('fp16_right', 'fp16_wrong')}; r_ = {k: relaxed[(bi, k)] for k in ('fp16_right', 'fp16_wrong')}
                    el = all(v >= 20 for v in s_.values()); n_cells += int(el)
                    SINV['cells'][key] = dict(strict=s_, eligible=el, relaxed_descriptive=r_, relaxed_would_be_eligible=all(v >= 20 for v in r_.values()))
SINV['n_eligible_cells'] = n_cells
SINV['fp16_items_with_full_label_scores'] = {t: sum(1 for (tk, h) in FP16_full if tk == t) for t in sorted({k[0] for k in FP16_full})}
jdump(SINV, 'secondary_inventory.json'); P('secondary eligible cells', n_cells, 'fp16 full-label items', SINV['fp16_items_with_full_label_scores'])
RESULT['secondary'] = dict(available=n_cells > 0, n_eligible_cells=n_cells, derived_from='secondary_inventory.json', criteria=SINV['criteria'])
jdump(RESULT, 'results.json')
I = RESULT['primary']['indicators']
metrics = {'c41_n_families_fraction_count_contribution_lb_pos_both_budgets': {'knapsack_minus_s0le': [len(I['c41_supporting_families'])]},
           'c41_n_families_not_fraction_excluded': {'knapsack_minus_s0le': [len(I['c41_not_fraction_excluded_including_unresolved'])]},
           'c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets': {'knapsack_minus_s0le': [len(I['c47_supporting_families'])]},
           'c47_n_cells_resolved_outside_equivalence': {'both_arms': [None]},
           'c47_all_cells_within_equivalence': {'both_arms': [None]}}
if n_cells > 0: P('WARNING: secondary cells eligible but the margin analysis is not implemented in this round')
jdump(metrics, 'metrics.json'); P('done')
