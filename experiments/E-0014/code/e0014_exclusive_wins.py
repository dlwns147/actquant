"""E-0014 (rloop iter 29, thread queue, S7): exclusive-win decomposition of knapsack vs s0le by FP16 correctness.
Prereg: rloop/experiments/E-0014/prereg.md (hash-locked).  CPU only; reads stored artifacts only.
    python3 -u tests/rloop/e0014_exclusive_wins.py <out_dir> [NR]
Order: (0) freeze manifest (runs, scorers, families, weights, bins, bound procedure, script hash) BEFORE any win is examined;
(1) known-answer fixtures KA1 (4-item, real join + scorer, arm swap) and KA5 (synthetic two-label margin);
(2) inventory task x budget x arm alignment (written first); (3) join + KA2 (contributions add up) + KA3 (TREC coarse aggregate)
+ KA4 (second FP16 pass); (4) per-task counts, routes, tokens; (5) joint query-cluster bootstrap, Bonferroni bounds; (6) indicators.
Frames: 'primary' = HELMET-200 arm rows that have a hash-identical FP16 row (FP16 exists only as a HELMET-50 A100 run) + LongBench-16K;
        'h50' (sensitivity, deviation) = HELMET-50 A100 runs of all three arms (complete triples) + LongBench-16K."""
import os, sys, re, json, math, hashlib, collections
import numpy as np
sys.path.insert(0, os.getcwd())
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NR = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
LOG = open(f'{OUT}/log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def jdump(o, f): json.dump(o, open(f'{OUT}/{f}', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))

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
CMAP = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json'

# ===================================================================== (0) freeze manifest
def fpath(arm, b, hd, t):
    D = RUN[arm]; i = IDX(arm, b)
    if t[0] == 'H':
        hd_ = 'm_helmet50_a100' if arm == 'F' else hd
        return f'{D}/{hd_}/helmet_{i}_len16384/{t[2:]}.jsonl'
    return f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
def sha_file(f): return hashlib.sha256(open(f, 'rb').read()).hexdigest() if os.path.exists(f) else None
MAN = dict(script=os.path.abspath(__file__), script_sha256=sha_file(__file__), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
           host=os.uname().nodename, NR=NR, runs=RUN, arm_index_rule='s0le idx=b, knapsack idx=2b+1, FP16 idx=0 (axis_impact archs.csv row 0: all W 16 bit, K/V 16 bit, no pruning)',
           families=FAM, weights=W, descriptive_tasks=sorted(DESCRIPTIVE_TASKS), budgets=BUD, targets=TARGETS, margin_bins=[list(b) for b in BINS],
           scorers={'HELMET': 'stored score == metrics[registered metric] ' + json.dumps(HMET), 'LongBench': 'utils.longbench.score_one rescore'},
           bound_procedure='joint query-cluster bootstrap (E-0001 cluster_map + E-0004 LongBench keys), strata = cluster membership group, '
                           f'{NR} replicates, rng seed 20141; primary: two-sided percentile at alpha=0.05/(n_elig_fam*2*4); '
                           'secondary: alpha=0.10/(arms*budgets*eligible bins); undefined fraction in a replicate -> -inf for lower, +inf for upper',
           files={})
for a in 'SKF':
    for B, b in BUD.items():
        for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
            for t in TASKS:
                f = fpath(a, b, hd, t); MAN['files'][f] = sha_file(f)
MAN['cluster_map_sha256'] = sha_file(CMAP)
jdump(MAN, 'manifest_frozen.json'); P('manifest frozen; script', MAN['script_sha256'])

# ===================================================================== core decomposition (used by fixtures and real data)
def decompose(sF, sK, sS):
    """binary 0/1 arrays over N items -> dict with E/W counts and contributions (pp)"""
    sF, sK, sS = (np.asarray(x, float) for x in (sF, sK, sS)); N = len(sF)
    exK = (sK == 1) & (sS == 0); exS = (sS == 1) & (sK == 0); fw = sF == 0
    EK, ES, WK, WS = int(exK.sum()), int(exS.sum()), int((exK & fw).sum()), int((exS & fw).sum())
    return dict(N=N, E_K=EK, E_S=ES, W_K=WK, W_S=WS, f_K=(WK / EK if EK else None), f_S=(WS / ES if ES else None),
                corr_pp=100 * (WK - WS) / N, pres_pp=100 * ((EK - WK) - (ES - WS)) / N, official_pp=100 * float((sK - sS).mean()))

def join_rows(rowsF, rowsK, rowsS, t):
    """archive semantics (dict by input_sha256, last row wins) -> aligned triples + failure counters"""
    D = [{x['input_sha256']: x for x in r if 'score' in x} for r in (rowsF, rowsK, rowsS)]
    ks = sorted(set(D[0]) & set(D[1]) & set(D[2])); fails = collections.Counter(); out = []
    pf = ['task', 'dataset', 'id'] if t[0] == 'H' else ['_id', 'dataset', 'answers', 'all_classes', 'length']
    for h in ks:
        xs = [d[h] for d in D]; bad = False
        for k in pf:
            if not all(k in x for x in xs) or not (xs[0][k] == xs[1][k] == xs[2][k]): fails['pair:' + k] += 1; bad = True
        for x in xs:
            if t[0] == 'H':
                mm = x.get('metrics')
                if not isinstance(mm, dict) or HMET[t[2:]] not in mm or abs(float(mm[HMET[t[2:]]]) - float(x['score'])) > 1e-9:
                    fails['scorer'] += 1; bad = True
            elif LB_SCORE is not None:
                try:
                    if abs(float(LB_SCORE(t[2:], x['pred'], x['answers'], x.get('all_classes'))) - float(x['score'])) > 1e-6: fails['rescore_mismatch'] += 1; bad = True
                except Exception: fails['rescore_error'] += 1; bad = True
        if not bad: out.append((h, xs))
    return out, fails, {'F_only_missing': len((set(D[1]) & set(D[2])) - set(D[0])), 'n_F': len(D[0]), 'n_K': len(D[1]), 'n_S': len(D[2])}
try:
    from utils.longbench import score_one as LB_SCORE
except Exception as e:
    LB_SCORE = None; P('LongBench scorer import failed', repr(e))

# ===================================================================== (1) known-answer fixtures
P('=== (1) fixtures')
SAN = {}
def mk(h, sc, t='H:icl_trec_fine'):
    return {'task': t[2:], 'dataset': t[2:], 'id': h, 'input_sha256': h, 'score': sc, 'metrics': {HMET[t[2:]]: sc}, 'output': str(sc)}
# items: 1,2 knapsack-only wins on FP16 errors; 3 s0le-only win on an FP16-correct item; 4 all correct
F_ = [mk('a', 0), mk('b', 0), mk('c', 1), mk('d', 1)]; K_ = [mk('a', 1), mk('b', 1), mk('c', 0), mk('d', 1)]; S_ = [mk('a', 0), mk('b', 0), mk('c', 1), mk('d', 1)]
j, fl, _ = join_rows(F_, K_, S_, 'H:icl_trec_fine'); arr = lambda j, k: [x[k]['score'] for _, x in j]
d1 = decompose(arr(j, 0), arr(j, 1), arr(j, 2)); d2 = decompose(arr(j, 0), arr(j, 2), arr(j, 1))
SAN['KA1'] = dict(result=d1, swapped=d2, pass_=bool(len(j) == 4 and not fl and d1['f_K'] == 1.0 and d1['f_S'] == 0.0 and d1['E_K'] == 2 and d1['E_S'] == 1
                  and abs(d1['corr_pp'] - 50) < 1e-12 and abs(d1['pres_pp'] + 25) < 1e-12 and abs(d1['official_pp'] - 25) < 1e-12
                  and all(abs(d1[k] + d2[k]) < 1e-12 for k in ('corr_pp', 'pres_pp', 'official_pp'))))
# KA5: two-label synthetic margin fixture
def margin_rates(mF, noise_K, shift=0.0):
    """mF: FP16 margin gold - other; arm margin = mF + shift + (eps_g - eps_o).  -> per bin correction, spoil rates"""
    mA = mF + shift + noise_K
    o = []
    for lo, hi in BINS:
        sel = (np.abs(mF) >= lo) & (np.abs(mF) < hi); wr = sel & (mF < 0); cr = sel & (mF > 0)
        o.append((100 * float((mA[wr] > 0).mean()) if wr.sum() else None, 100 * float((mA[cr] < 0).mean()) if cr.sum() else None, int(wr.sum()), int(cr.sum())))
    return o
rr = np.random.default_rng(5); mF = rr.normal(0, 2, 10000); nz = rr.normal(0, .5, 10000) - rr.normal(0, .5, 10000)
sym = margin_rates(mF, nz); shf = margin_rates(mF, nz, 0.5)
SAN['KA5'] = dict(symmetric=sym, gold_shift=shf, pass_=bool(all(abs(c - s) <= 2 for c, s, _, _ in sym) and shf[0][0] > shf[0][1]))
P(json.dumps({k: v['pass_'] for k, v in SAN.items()}))
if not all(v['pass_'] for v in SAN.values()): jdump(SAN, 'sanity.json'); P('FIXTURE FAILED -> abort'); sys.exit(2)

# ===================================================================== (2) inventory
P('=== (2) inventory')
def load(f):
    if not os.path.exists(f): return None
    return [json.loads(l) for l in open(f) if l.strip()]
INV = {}; JOIN = {}      # (frame, B, t) -> list of (h, [F,K,S] rows)
for frame, hd in (('primary', 'm_helmet200_a100'), ('h50', 'm_helmet50_a100')):
    for B, b in BUD.items():
        for t in TASKS:
            R = {a: load(fpath(a, b, hd, t)) for a in 'FKS'}
            key = f'{frame}|{B}|{t}'
            if any(v is None for v in R.values()): INV[key] = dict(status='missing_arm', missing=[a for a in R if R[a] is None]); continue
            j, fl, cov = join_rows(R['F'], R['K'], R['S'], t)
            JOIN[(frame, B, t)] = j
            sc = [float(x[k]['score']) for _, x in j for k in range(3)]
            INV[key] = dict(status='complete' if j else 'no_aligned_rows', aligned=len(j), failures=dict(fl), **cov,
                            binary=bool(sc) and all(v in (0.0, 1.0) for v in sc), hardware='A100 (directory suffix _a100)')
jdump(INV, 'inventory.json')
for frame in ('primary', 'h50'):
    P(frame, {t: [INV[f'{frame}|{B}|{t}'].get('aligned') for B in BUD] for t in TASKS})

# binary task set and eligibility (frozen per frame before any win is examined)
ELIG = {}
for frame in ('primary', 'h50'):
    btask = {t: all(INV.get(f'{frame}|{B}|{t}', {}).get('binary') for B in TARGETS) for t in TASKS}
    ELIG[frame] = dict(binary_tasks=[t for t in TASKS if btask[t]],
                       families={f: [t for t in ts if btask[t] and t not in DESCRIPTIVE_TASKS] for f, ts in FAM.items()})
    ELIG[frame]['eligible'] = [f for f, ts in ELIG[frame]['families'].items() if ts]
jdump(ELIG, 'eligibility_frozen.json'); P('eligibility', json.dumps(ELIG))

# ===================================================================== (3) checks on real data
P('=== (3) checks')
KA2 = {}; KA2_ok = True
for (frame, B, t), j in JOIN.items():
    if not j: continue
    if t in ELIG[frame]['binary_tasks'] or INV[f'{frame}|{B}|{t}']['binary']:
        d = decompose(arr(j, 0), arr(j, 1), arr(j, 2)); ok = abs(d['corr_pp'] + d['pres_pp'] - d['official_pp']) < 1e-9
        KA2[f'{frame}|{B}|{t}'] = dict(corr=d['corr_pp'], pres=d['pres_pp'], official=d['official_pp'], ok=ok); KA2_ok &= ok
SAN['KA2'] = dict(pass_=KA2_ok, cells=len(KA2))
# KA3: TREC coarse aggregate recomputed from stored outputs == stored result.json (all rows of the arm's own run)
KA3 = {}
for a in 'KS':
    for B, b in BUD.items():
        for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
            rows = load(fpath(a, b, hd, 'H:icl_trec_coarse'));
            rj = f'{RUN[a]}/{hd}/helmet_{IDX(a, b)}_len16384/result.json'
            if rows is None or not os.path.exists(rj): continue
            dd = {x['input_sha256']: float(x['score']) for x in rows if 'score' in x}
            v_all = round(100 * np.mean([float(x['score']) for x in rows if 'score' in x]), 2); v_dedup = round(100 * np.mean(list(dd.values())), 2)
            st = json.load(open(rj)).get('icl_trec_coarse')
            KA3[f'{a}|{B}|{hd}'] = dict(stored=st, recomputed_all_rows=v_all, recomputed_dedup=v_dedup, equal=bool(st is not None and (abs(st - v_all) < 0.006)))
rows = load(fpath('F', 0, None, 'H:icl_trec_coarse')); rj = f'{RUN["F"]}/m_helmet50_a100/helmet_0_len16384/result.json'
st = json.load(open(rj)).get('icl_trec_coarse'); v_all = round(100 * np.mean([float(x['score']) for x in rows]), 2)
KA3['F|-|m_helmet50_a100'] = dict(stored=st, recomputed_all_rows=v_all, equal=bool(abs(st - v_all) < 0.006))
SAN['KA3'] = dict(pass_=all(v['equal'] for v in KA3.values()), cells=KA3)
# KA4: a second FP16 pass (LongBench-16K, different hardware: H200 axisalone idx0, A5000 axis_impact idx0)
KA4 = {}
for nm, D in (('H200_axisalone', f'save/awq_table/2611210130_{m}_{T}_axisalone/m_lb16k_h200/longbench_0/pred'),
              ('A5000_axis_impact', f'{RUN["F"]}/m_lb16k_a5000/longbench_0/pred')):
    for t in [t for t in TASKS if t[0] == 'L']:
        a = load(f'{RUN["F"]}/m_lb16k_a100/longbench_0/pred/{t[2:]}.jsonl'); bb = load(f'{D}/{t[2:]}.jsonl')
        if a is None or bb is None: KA4[f'{nm}|{t}'] = 'missing'; continue
        A = {x['input_sha256']: x for x in a}; Bb = {x['input_sha256']: x for x in bb}; ks = set(A) & set(Bb)
        KA4[f'{nm}|{t}'] = dict(n=len(ks), pred_disagree=sum(A[h]['pred'] != Bb[h]['pred'] for h in ks),
                                score_disagree=sum(A[h]['score'] != Bb[h]['score'] for h in ks))
SAN['KA4'] = dict(note='No second FP16 pass on the same hardware exists; the comparison is across hardware and is reported, not gated.',
                  cells=KA4, pass_=True)
jdump(SAN, 'sanity.json'); P('sanity', {k: v['pass_'] for k, v in SAN.items()})
if not (SAN['KA2']['pass_']): P('KA2 failed -> abort'); sys.exit(3)

# ===================================================================== (4) per-task tables, routes, tokens
P('=== (4) per-task')
def otype(s):
    s = str(s).strip()
    if not s: return 'empty'
    w = s.split()
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    return 'other'
outp = lambda x: x.get('parsed_output', x.get('output', x.get('pred', '')))
PT = {}; ITEMS = []
for (frame, B, t), j in JOIN.items():
    if not j: continue
    s = [np.array([float(x[k]['score']) for _, x in j]) for k in range(3)]
    if INV[f'{frame}|{B}|{t}']['binary']:
        d = decompose(*s)
        disc = []
        for h, x in j:
            sF, sK, sS = (float(x[k]['score']) for k in range(3))
            if sK != sS:
                disc.append(dict(h=h, fp16=sF, knap=sK, s0le=sS, winner='K' if sK > sS else 'S',
                                 out=dict(F=str(outp(x[0]))[:200], K=str(outp(x[1]))[:200], S=str(outp(x[2]))[:200]),
                                 gen_tokens=dict(F=x[0].get('generated_tokens'), K=x[1].get('generated_tokens'), S=x[2].get('generated_tokens')),
                                 loser_out_type=otype(outp(x[2] if sK > sS else x[1]))))
        d['routes'] = dict(collections.Counter(f"{r['winner']}_win|FP16_{'wrong' if r['fp16'] == 0 else 'right'}|loser_{r['loser_out_type']}" for r in disc))
        d['discordant'] = disc; d['kind'] = 'binary'
    else:  # graded: by FP16 zero / partial / full credit
        g = {'zero': s[0] == 0, 'partial': (s[0] > 0) & (s[0] < 1), 'full': s[0] == 1}
        d = dict(kind='graded', N=len(j), official_pp=100 * float((s[1] - s[2]).mean()),
                 by_fp16=dict((k, dict(n=int(v.sum()), contrib_pp=100 * float((s[1] - s[2])[v].sum()) / len(j))) for k, v in g.items()))
    PT[f'{frame}|{B}|{t}'] = d
jdump(PT, 'per_task.json')

# ===================================================================== (5) joint query-cluster bootstrap
P('=== (5) bootstrap')
def norm(s): s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
DOC_TASKS = {'qasper', 'qmsum', 'multi_news', 'lcc', 'repobench-p'}
def lb_query(ds, x):
    s = x.get('input', '') or ''
    if ds == 'trec': s = re.sub(r'^\s*Question:\s*', '', s); s = re.sub(r'\s*Type:\s*$', '', s)
    elif ds == 'triviaqa': mm = re.findall(r'Question:(.*?)(?:\nAnswer:|$)', s, flags=re.S); s = mm[-1] if mm else s
    return norm(s)
LBQ = {}
for ds in [t[2:] for t in TASKS if t[0] == 'L']:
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
    cells = [(B, t) for B in BUD for t in ELIG[frame]['binary_tasks'] if JOIN.get((frame, B, t))]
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
    C = np.vstack([np.ones((1, U)), C])            # row 0 = point estimate
    REP = {}
    for (B, t), a in V.items():
        r = {k: C @ v for k, v in a.items()}
        with np.errstate(invalid='ignore', divide='ignore'):
            REP[(B, t)] = dict(fK=np.where(r['eK'] > 0, r['wK'] / r['eK'], np.nan), fS=np.where(r['eS'] > 0, r['wS'] / r['eS'], np.nan),
                               cnt=r['wK'] - r['wS'], corr=100 * (r['wK'] - r['wS']) / r['n'], pres=100 * ((r['eK'] - r['wK']) - (r['eS'] - r['wS'])) / r['n'])
    return REP, dict(units=U, strata=len(strata), groups={'+'.join(k): len(v) for k, v in sorted(g.items())})
def family_series(REP, frame, B, f):
    ts = [t for t in ELIG[frame]['families'][f] if (B, t) in REP]
    if not ts: return None
    defined = [t for t in ts if not np.isnan(REP[(B, t)]['fK'][0]) and not np.isnan(REP[(B, t)]['fS'][0])]
    wsum = lambda tt, key: sum(W[t] * REP[(B, t)][key] for t in tt) / sum(W[t] for t in tt)
    frac = wsum(defined, 'fK') - wsum(defined, 'fS') if defined else None   # nan in a replicate -> unbounded
    return dict(tasks=ts, defined=defined, frac=frac, cnt=sum(REP[(B, t)]['cnt'] for t in ts), corr=wsum(ts, 'corr'), pres=wsum(ts, 'pres'))
def bounds(x, alpha):
    if x is None: return dict(point=None, lo=None, hi=None, undefined_share=None)
    pt, r = float(x[0]), x[1:]; und = np.isnan(r)
    # non-interpolating order statistics (interpolating next to +-inf gives nan); lower uses the floor rank, upper the ceiling rank
    lo = float(np.percentile(np.where(und, -np.inf, r), 100 * alpha / 2, method='lower'))
    hi = float(np.percentile(np.where(und, np.inf, r), 100 * (1 - alpha / 2), method='higher'))
    return dict(point=pt, lo=lo, hi=hi, undefined_share=float(und.mean()))
RESULT = {}
for frame in ('primary', 'h50'):
    REP, info = boot(frame); P(frame, 'bootstrap design', info, 'key notes', dict(KEYNOTE))
    fams = ELIG[frame]['eligible']; mtests = max(1, len(fams) * 2 * 4); alpha = 0.05 / mtests
    out = dict(design=info, n_eligible_families=len(fams), bonferroni_m=mtests, alpha_each=alpha, families={}, tasks={}, descriptive={})
    for B in BUD:
        for f in FAM:
            fs = family_series(REP, frame, B, f)
            if fs is None: continue
            out['families'][f'{f}|{B}'] = dict(tasks=fs['tasks'], defined_tasks=fs['defined'], eligible=f in fams, target=B in TARGETS,
                                               **{k: bounds(fs[k], alpha) for k in ('frac', 'cnt', 'corr', 'pres')})
        for t in ELIG[frame]['binary_tasks']:
            if (B, t) in REP:
                out['tasks'][f'{t}|{B}'] = {k: bounds(REP[(B, t)][k], alpha) for k in ('fK', 'fS', 'cnt', 'corr', 'pres')}
    # TREC coarse descriptive (own single-task bootstrap rows if present)
    RESULT[frame] = out
    def F_(f, B): return out['families'].get(f'{f}|{B}')
    sup, notex, c47, c47f = [], [], [], []
    for f in fams:
        cs = [F_(f, B) for B in TARGETS]
        if any(c is None for c in cs): continue
        if all(c['frac']['lo'] is not None and c['frac']['lo'] > 0 and c['cnt']['lo'] > 0 and c['corr']['lo'] > 0 for c in cs): sup.append(f)
        if all(c['frac']['hi'] is None or c['frac']['hi'] > 0 for c in cs): notex.append(f)
        if all(c['pres']['lo'] > 0 and c['corr']['hi'] <= 0 for c in cs): c47.append(f)
        if any(c['pres']['hi'] <= 0 for c in cs): c47f.append(f)
    hel = [f for f in fams if FAM[f][0][0] == 'H']; lb = [f for f in fams if FAM[f][0][0] == 'L']
    fully_excl = len(notex) == 0 and len(fams) > 0
    out['indicators'] = dict(
        c41_supporting_families=sup, c41_not_fraction_excluded=notex,
        c41_refuted_rule=bool(fully_excl and hel and lb),
        c41_joint_failed_rule=bool(not sup and notex and all(any(F_(f, B)['cnt']['hi'] <= 0 or F_(f, B)['corr']['hi'] <= 0 for B in TARGETS) for f in fams)),
        c47_supporting_families=c47, c47_falsifier_met=bool(fams and len(c47f) == len(fams)), c47_families_with_pres_ub_nonpos=c47f,
        cells_all_three_lb_pos={f'{f}|{B}': True for f in fams for B in TARGETS
                                if F_(f, B) and F_(f, B)['frac']['lo'] is not None and F_(f, B)['frac']['lo'] > 0 and F_(f, B)['cnt']['lo'] > 0 and F_(f, B)['corr']['lo'] > 0},
        helmet_eligible=hel, longbench_eligible=lb)
    P(frame, 'indicators', json.dumps(out['indicators']))
    for k, v in out['families'].items():
        if v['eligible'] and v['target']:
            P(f"  {frame} {k:16s} frac {v['frac']['point']} [{v['frac']['lo']}, {v['frac']['hi']}] cnt {v['cnt']['point']:+.0f} [{v['cnt']['lo']:+.0f},{v['cnt']['hi']:+.0f}] "
              f"corr {v['corr']['point']:+.2f} [{v['corr']['lo']:+.2f},{v['corr']['hi']:+.2f}] pres {v['pres']['point']:+.2f} [{v['pres']['lo']:+.2f},{v['pres']['hi']:+.2f}]")
# secondary (C-0048) availability: full-label FP16 scores
SEC = dict(available=False, reason='No stored FP16 full-label scores over every label: save/rloop_e0002/fp16.jsonl is empty (E-0002 still running); '
           'save/rename/*.jsonl store log-probs only for a subset of labels per map; save/logit/* store gold log-probs and first-token margins only. '
           'Per prereg ("Missing comparable logits disable only the secondary analysis"), the C-0048 analysis is disabled for every cell.',
           n_eligible_cells=0)
RESULT['secondary'] = SEC
jdump(RESULT, 'results.json')
# metrics.json (primary frame)
I = RESULT['primary']['indicators']
metrics = {'c41_n_families_fraction_count_contribution_lb_pos_both_budgets': {'knapsack_minus_s0le': [len(I['c41_supporting_families'])]},
           'c41_n_families_not_fraction_excluded': {'knapsack_minus_s0le': [len(I['c41_not_fraction_excluded'])]},
           'c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets': {'knapsack_minus_s0le': [len(I['c47_supporting_families'])]},
           'c47_n_cells_resolved_outside_equivalence': {'both_arms': [None]},
           'c47_all_cells_within_equivalence': {'both_arms': [None]}}
jdump(metrics, 'metrics.json'); P('done')
