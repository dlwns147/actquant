# 11-28 READ OF THE MAD TESTBED (registered 11-28 20:19, PROJECT.md). Per J-tied pair (design.json): 8-family calibration macro
# (RULER niah / vt / aggregation / qa at 16K seed 0, m_ruler16k_a100 (A100, moved 20:4x: RTXPro6000 full); LBE hotpotqa / 2wikimqa / passage_count / passage_retrieval_en, m_lbenv_pro,
# length-bucket means as lbe_read.py), hi-minus-low with a paired item bootstrap (same items: same seed and task list); token clues (RULER
# items flipped right<->wrong per family, generated tokens; LBE answer tokens vs the FP16 A100 reference); stored challenger readings of the
# same configs (job 1620003 rows, src_idx) scored by sign agreement with the significant pairs. Reads whatever pairs are complete.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
m = os.environ.get('M', 'Qwen3-8B'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; D = f'save/awq_table/2611282040_{m}_{T}_mad'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en'); FN = ['R_niah', 'R_vt', 'R_aggr', 'R_qa'] + ['L_' + t[:9] for t in LT]
FP = f'save/awq_table/2611262340_{m}_{T}_fp16ref/m_lbenv_a100/longbench_e_0/pred_e'
def items(i):
    f = f'{D}/m_ruler16k_a100/ruler_{i}_len16384_s50/per_example_s0.jsonl'
    if not os.path.exists(f): return None
    R = {}
    for y in map(json.loads, open(f)): R.setdefault(y['task'], {})[y['input_sha256']] = (float(y['score']), y['generated_tokens'], np.mean([t['margin'] for t in y['topk']]) if y.get('topk') else np.nan)
    if not all(t in R for ts in FAM for t in ts): return None
    L = {}
    for t in LT:
        g = f'{D}/m_lbenv_a100/longbench_e_{i}/pred_e/{t}.jsonl'
        if not os.path.exists(g): return None
        L[t] = {x['input_sha256']: (100 * float(x['score']), x['generated_tokens'], 0 if x['length'] < 4000 else 1 if x['length'] < 8000 else 2) for x in map(json.loads, open(g)) if 'score' in x}
        if not L[t]: return None
    return R, L
FPL = {t: {x['input_sha256']: x['generated_tokens'] for x in map(json.loads, open(f'{FP}/{t}.jsonl')) if 'score' in x} for t in LT} if os.path.exists(FP) else {}
def fams(R, L, rs=None):
    o = []
    for ts in FAM:
        v = []
        for t in ts:
            ks = sorted(R[t]); ks = ks if rs is None else [ks[j] for j in rs[t]]; v.append(np.mean([R[t][k][0] for k in ks]))
        o.append(100 * np.mean(v))
    for t in LT:
        ks = sorted(L[t]); ks = ks if rs is None else [ks[j] for j in rs[t]]; b = {}
        for k in ks: b.setdefault(L[t][k][2], []).append(L[t][k][0])
        o.append(np.mean([np.mean(x) for x in b.values()]))
    return np.array(o)
X = {}
for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl')):
    g = x['src']['chat:gov_report']; X[str(x['idx'])] = dict(J=np.mean(g['jsd']), revKL=np.mean(g['kl_qp']), dH=np.mean(g['dH']), S=np.mean(np.array(g['kl_qp']) + np.array(g['dH'])),
                                                              root=np.mean(g['root']), cos=np.mean(g['cos']), top10=np.mean(g['top10']))
A = {r['idx']: r for r in csv.DictReader(open(D + '/archs.csv'))}; DS = json.load(open(D + '/design.json')); rng = np.random.default_rng(0); I = {}
res, agree = [], {k: [] for k in ('J', 'revKL', 'dH', 'S', 'root', 'cos', 'top10')}
for e in DS:
    for i in (e['hi'], e['lo']):
        if i not in I: I[i] = items(i)
    if I[e['hi']] is None or I[e['lo']] is None: continue
    (Rh, Lh), (Rl, Ll) = I[e['hi']], I[e['lo']]
    com = lambda a_, b_: {t: set(a_[t]) & set(b_[t]) for t in a_}
    cR, cL = com(Rh, Rl), com(Lh, Ll); Rh, Rl = ({t: {k: v[t][k] for k in cR[t]} for t in v} for v in (Rh, Rl)); Lh, Ll = ({t: {k: v[t][k] for k in cL[t]} for t in v} for v in (Lh, Ll))
    d = fams(Rh, Lh) - fams(Rl, Ll); mac = d.mean(); B = []
    for _ in range(1000):
        rs = {t: rng.integers(0, len(Rh[t]), len(Rh[t])) for t in Rh}; rs.update({t: rng.integers(0, len(Lh[t]), len(Lh[t])) for t in Lh})
        B.append((fams(Rh, Lh, rs) - fams(Rl, Ll, rs)).mean())
    lo_, hi_ = np.percentile(B, [2.5, 97.5]); sig = lo_ > 0 or hi_ < 0
    flips = {FN[j]: (sum(Rh[t][k][0] > Rl[t][k][0] for t in ts for k in Rh[t]), sum(Rh[t][k][0] < Rl[t][k][0] for t in ts for k in Rh[t])) for j, ts in enumerate(FAM)}
    ln = lambda Lx: np.mean([np.log((Lx[t][k][1] + 1) / (FPL[t][k] + 1)) for t in LT for k in Lx[t] if k in FPL.get(t, {})]) if FPL else np.mean([np.log(Lx[t][k][1] + 1) for t in LT for k in Lx[t]])   # no FP16 reference (Llama): mean ln(answer tokens + 1), compare hi vs lo
    sh, sl = A[str(e['hi'])]['src_idx'], A[str(e['lo'])]['src_idx']
    res.append((e['direction'], mac, sig))
    print(f"{e['direction']:5s} b {e['budget']:.3f} hi {e['hi']} lo {e['lo']}: macro hi-lo {mac:+.2f} [{lo_:+.2f}, {hi_:+.2f}]{' *' if sig else ''} | " + ' '.join(f'{FN[j]} {d[j]:+.1f}' for j in range(8))
          + f" | RULER items hi-better/lo-better " + ' '.join(f'{k} {v[0]}/{v[1]}' for k, v in flips.items()) + f" | LBE ln(answer tokens / FP16) hi {ln(Lh):+.2f} lo {ln(Ll):+.2f}"
          + f" | RULER answer margin hi {np.nanmean([v[2] for t in Rh for v in Rh[t].values()]):.2f} lo {np.nanmean([v[2] for t in Rl for v in Rl[t].values()]):.2f}" + f" | J {X[sh]['J']:.4f}/{X[sl]['J']:.4f} dH {X[sh]['dH']:.3f}/{X[sl]['dH']:.3f}")
    if sig:
        for k in agree: agree[k].append((X[sh][k] < X[sl][k]) == (mac > 0))
n = len(res); ns = sum(s for _, _, s in res); print(f'== {n} / {len(DS)} pairs complete; significant {ns} (rule (a) needs >= {len(DS) / 2:.0f} of {len(DS)})')
for dr in ('attW', 'Kb', 'Vb', 'dH'):
    v = [x for d_, x, _ in res if d_ == dr]
    if v: print(f'  direction {dr}: hi wins {sum(x > 0 for x in v)} / {len(v)}, sign-test p {binomtest(sum(x > 0 for x in v), len(v)).pvalue:.3f}, mean {np.mean(v):+.2f}')
for k, v in agree.items():
    if v: print(f'  challenger {k} (lower = better) agrees with {sum(v)} / {len(v)} significant pairs, binomial p {binomtest(sum(v), len(v)).pvalue:.3f}')
