"""HELD-OUT TEST OF P + G ON THE TOP-5 POOLS (registered in PROJECT.md 11-13 06:2x before any P / G value of these configs or any
benchmark row of the new pool configs was read). Candidate FIXED now from combo3b: C = 0.1 z(P_snr) + 0.9 z(G) (z constants of the
82-config panel, frozen). Data: Llama top-5 pool (ours / knapsack / prev / joint NSGA x 5 configs x 10 budgets, A100 HELMET 50 +
LongBench 16K) with P and G measured on A5000 (tests/far_read.py route-logit / gold, plans twin/{logitP,gold}_top5_plan_<m>.json).
Pairs: every within-budget pair of pool configs (memory box of the budget) and every HELMET / LongBench family whose item-paired 95 %
CI of the score difference excludes 0. Agreement = share of pairs where the lower reading has the higher score, at equal memory by
each reading's local slope. PASS iff C's share - J's share has a bootstrap CI lower > 0 (pairs resampled within budget clusters) and
no family with J >= 75 % falls by > 0.10. PASS -> C becomes the stage-2 search metric (Llama re-run first; Qwen3 after its P / G
measurement) despite the registered T-K miss (recorded as the known gap: K bits at Llama 4.347 for RULER copying); FAIL -> J stays.
    python3 top5_metric_read.py   -> twin/top5_metric_read.json
[11-13 09:1x, Qwen3 held-out test registered before any Qwen3 reading existed: `python3 top5_metric_read.py Qwen3-8B` -> same rule on the
Qwen3 top-5 pool; z constants over the pool's own readings (Qwen3 has no measured panel), local slope over the pool's rank-1 ours
configs (pool memory). Adoption needs PASS on both models.]
[11-13 12:0x, registered before any value: candidate E128 = 0.5 z(P_snr) + 0.5 z(O_128), O_128 = the same first-answer-token NLL on 128
pystdlib items (32 documents x 4 new cut points, code_seed 1; plans code128_plan_<m>.json). Why: on the interim pool O_code's 32-item
within-budget split-half rank reliability is 0.59 (J / P / D >= 0.96), so E's ordering carries item noise. Same rule; if several pass,
the highest share wins.]   -> twin/top5_metric_read_Qwen3-8B.json"""
import json, glob, csv, numpy as np, sys
sys.path.insert(0, '/home1/leesangjun/SJ/actquant/twin'); from _metric_common import *
Q3 = len(sys.argv) > 1
if Q3: m = sys.argv[1]; K2I = {}
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'], 'Single-doc QA': ['L:qasper'],
       'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summarization': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
def load(D, idx):
    out = {}
    for ts in FAM.values():
        for t in ts:
            f = f'{D}/m_helmet50_a100/helmet_{idx}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{idx}/pred/{t[2:]}.jsonl'
            if not os.path.exists(f): continue
            R = [json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R):
                out[t] = {x['input_sha256']: 100 * float(x['score']) / (100 if t == 'H:msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R}
    return out
def rd(pat):
    o = {}
    for f in glob.glob(pat):
        for x in map(json.loads, open(f)): o[x['id']] = x
    return o
LP = rd(f'save/awq_table/2611130200_logitP/{m}/shard*.jsonl'); LG = rd(f'save/awq_table/2611130300_goldG/{m}/shard*.jsonl'); LD = rd(f'save/awq_table/2611130700_priorD/{m}/shard*.jsonl'); LQ = rd(f'save/awq_table/2611131200_code128/{m}/shard*.jsonl')
LP |= rd(f'save/awq_table/2611131500_axisP/{m}/shard*.jsonl'); LD |= rd(f'save/awq_table/2611131500_axisD/{m}/shard*.jsonl')   # 11-13 15:2x single-axis readings (Qwen3; Llama's sit in the panel files)
def psnr(x): return float(np.mean([np.mean([np.log(max(np.array(s)[0].sum(), 1e-12) / max(np.array(s)[1].sum(), 1e-12)) for s in d if s is not None]) for d in x['LG']]))
T6 = sorted({r['task'] for r in next(iter(LG.values()))['rows']})
def gval(rows): return float(np.mean([np.mean([r['nll'] / r['n'] for r in rows if r['task'] == t]) for t in T6]))
# readings per id (panel ids and top5 ids), per-config scalars
RD = {'J': {i: float(np.mean(np.log(np.clip(x['J'], 1e-6, None)))) for i, x in LP.items()}, 'P': {i: psnr(x) for i, x in LP.items()}, 'G': {i: gval(x['rows']) for i, x in LG.items()},
      'O': {i: float(np.mean([r['first'] for r in x['rows'] if r['task'] == 'pystdlib'])) for i, x in LG.items()},
      'D': {i: float(np.mean(np.array(x['D'])[:, 0] / np.array(x['D'])[:, 1])) for i, x in LD.items()},
      'Q': {i: float(np.mean([r['first'] for r in x['rows'] if r['task'] == 'pystdlib'])) for i, x in LQ.items()}}   # 11-13 12:0x E128   # 11-13 08:3x candidate E' (e_combo.py D)   # 11-13 07:0x candidate E (e_combo.py)
pan = [i for i in RD['P'] if i in RD['G'] and (i.startswith('top5:') if Q3 else not i.startswith('top5:'))]   # z constants frozen on the 82-config panel (as combo3b)
Z = {k: (np.mean([RD[k][i] for i in pan if i in RD[k]]), np.std([RD[k][i] for i in pan if i in RD[k]])) for k in 'PGODQ'}
RD['C'] = {i: .1 * (RD['P'][i] - Z['P'][0]) / Z['P'][1] + .9 * (RD['G'][i] - Z['G'][0]) / Z['G'][1] for i in RD['P'] if i in RD['G']}
RD['F'] = {i: .5 * (RD['P'][i] - Z['P'][0]) / Z['P'][1] + .5 * (RD['D'][i] - Z['D'][0]) / Z['D'][1] for i in RD['P'] if i in RD['D']}   # E'
RD['H'] = {i: .5 * (RD['P'][i] - Z['P'][0]) / Z['P'][1] + .5 * (RD['Q'][i] - Z['Q'][0]) / Z['Q'][1] for i in RD['P'] if i in RD['Q']}   # E128
RD['E'] = {i: .5 * (RD['P'][i] - Z['P'][0]) / Z['P'][1] + .5 * (RD['O'][i] - Z['O'][0]) / Z['O'][1] for i in RD['P'] if i in RD['O']}
import _metric_common as _mc; _mc.m = m; AXS = _mc._axis_scores()   # 11-13 15:2x PRICED VECTOR: this model's single-axis family scores
from scipy.optimize import nnls
PV = {'U': 'JP', 'W': 'JPD'}; PR = {}   # U = PV2 (ln J, P), W = PV3 (ln J, P, D_rel); prices per family from the single-axis configs only
for a_, ks in PV.items():
    for f in FAM:
        ids = [i for i in AXS if f in AXS[i] and all(i in RD[k] for k in ks)]
        if len(ids) < len(ks) + 2: continue
        X = np.array([[RD[k][i] for k in ks] for i in ids]); y = np.array([AXS[i][f] for i in ids]); Xc = X - X.mean(0); yc = y.mean() - y
        b = nnls(Xc, yc)[0]; PR[a_, f] = b; r2 = 1 - ((yc - Xc @ b) ** 2).sum() / (yc ** 2).sum()
        print(f'price {a_} {f:14s} n {len(ids):2d} ' + ' '.join(f'{k} {v:.3g}' for k, v in zip(ks, b)) + f'  R2 {r2:.2f}' + ('  FLAG < 0.3' if r2 < .3 else ''))
FB = sorted({i.split(':')[1] for i in ALIAS if i.startswith('fin:')}, key=float)
def slope(V, b):
    if Q3:   # Qwen3: pool rank-1 ours configs, pool memory
        o = sorted((float(r['memory_gib']), V[r['rid']]) for r in POOLA if r['who'].endswith(':ours:1') and r['rid'] in V)   # 11-13 13:4x: all pool rank-1 ours (readings only; no benchmark rows needed)
        xs = [t[0] for t in o]; bm = np.mean([float(r['memory_gib']) for r in POOLA if r['budget'] == b]); j = int(np.argmin([abs(x - bm) for x in xs])); lo, hi = max(j - 1, 0), min(j + 1, len(o) - 1)
        return (o[hi][1] - o[lo][1]) / (o[hi][0] - o[lo][0])   # each reading's local slope over the finals' ours (panel ids, panel memory), as _metric_common.reader
    o = sorted((MEM[ALIAS[f'fin:{x}:ours']], V[ALIAS[f'fin:{x}:ours']]) for x in FB if ALIAS[f'fin:{x}:ours'] in V)
    xs = [t[0] for t in o]; j = int(np.argmin([abs(x - float(b)) for x in xs])); lo, hi = max(j - 1, 0), min(j + 1, len(o) - 1)
    return (o[hi][1] - o[lo][1]) / (o[hi][0] - o[lo][0])
S = f'save/awq_table/2611130100_{m}_{TAG}_top5'; POOL = list(csv.DictReader(open(f'{S}/archs.csv')))
POOLA = POOL
for r in POOL: r['rid'] = K2I.get(key(json.loads(r['arch_json'])), 'top5:' + r['who']); r['X'] = load(S, r['idx'])
_MS = json.load(open(glob.glob(f'save/search/mckp/261116*_{m}_wbits-eff_kvbits_*_jsd_gov_report_128sample*/iter_mckp.stats')[0]))
def _price(a):   # interaction-free price: sum of single-module marginals (FP16 reference, same J protocol)
    tot = 0.
    for ax in _MS['marginals']:
        for mo in ax['modules']:
            if mo['kind'] == 'w':
                n_, l_ = mo['loc']; o = a['q']['w'][n_][l_]; tot += mo['d_ref'] + (0 if o == mo['ref'] else mo['d'][mo['options'].index(o)])
            else:
                t_ = 'k' if mo['kind'] == 'ke' else 'v'; l_ = mo['loc']; o = [list(a['q'][t_][l_]), a['p'][t_][l_]]; rf = [list(mo['ref'][0]), mo['ref'][1]]
                op = [[list(x[0]), x[1]] for x in mo['options']]; tot += mo['d_ref'] + (0 if o == rf else (mo['d'][op.index(o)] if o in op else 0))
    return tot
RD['Z'] = {r['rid']: _price(json.loads(r['arch_json'])) for r in POOLA}

_E, _C = {}, {}
for _f in glob.glob(f'save/awq_table/2611151400_margT5e/{m}/shard*.jsonl'):
    for _x in map(json.loads, open(_f)):
        _M = np.array(_x['M']).sum(0); _E[_x['id']] = float(_M[:, 4].sum() / _M[:, 0].sum()); _C[_x['id']] = -float(_M[[3, 4], 2].sum() / _M[[3, 4], 0].sum())
RD['E2'] = {r['rid']: _E['top5:' + r['who']] for r in POOLA}; RD['C2'] = {r['rid']: _C['top5:' + r['who']] for r in POOLA}
# H17 (registered 11-17 15:3x before computing): H4b-J nested per-model reading choice with the propagated readings added
_LC = {}
for _f in glob.glob(f'save/awq_table/2611170800_propT5/{m}/shard*.jsonl'):
    for _x in map(json.loads, open(_f)): _LC[_x['id']] = _x
_g = lambda r: _LC.get('top5:' + r['who'])
RD['PA'] = {r['rid']: float(np.log(np.mean(_g(r)['La']))) for r in POOLA if _g(r)}
RD['PDd'] = {r['rid']: float(np.log(np.percentile(_g(r)['Ld'], 90) / np.median(_g(r)['Ld']))) for r in POOLA if _g(r)}
RD['PAd'] = {r['rid']: float(np.log(np.percentile(_g(r)['La'], 90) / np.median(_g(r)['La']))) for r in POOLA if _g(r)}
POOL = [r for r in POOL if r['X'] and all(r['rid'] in RD[k] for k in 'JPGCEFH') and all(r['rid'] in RD[k] for k in ['PA','PDd','PAd'])]
print(len(POOL), 'pool configs with benchmark rows and all readings')
CL = []   # clear pair-families: (budget, family, score diff i - j, {reading: adjusted reading diff i - j})
for b in sorted({r['budget'] for r in POOL}, key=float):
    R = [r for r in POOL if r['budget'] == b]; sl = {k: slope(RD[k], b) for k in ['J','Z','E2','C2','PA','PDd','PAd']}
    for x in range(len(R)):
        for y in range(x + 1, len(R)):
            a, c = R[x], R[y]
            for f, ts in FAM.items():
                if not all(t in a['X'] and t in c['X'] for t in ts): continue
                Pd = []
                for t in ts:
                    ix = sorted(set(a['X'][t]) & set(c['X'][t])); Pd.append(np.array([a['X'][t][i] - c['X'][t][i] for i in ix]))
                e = np.mean([p.mean() for p in Pd]); bs = [np.mean([p[rg.integers(len(p), size=len(p))].mean() for p in Pd]) for _ in range(1000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                if lo > 0 or hi < 0:
                    dm = float(a['memory_gib']) - float(c['memory_gib'])
                    CL.append(dict(b=b, f=f, d=float(e), r={k: RD[k][a['rid']] - RD[k][c['rid']] - sl[k] * dm for k in ['J','Z','E2','C2','PA','PDd','PAd']}))
print(len(CL), 'clear pair-families')
ok = lambda k: np.array([.5 if c['r'][k] == 0 else float((c['r'][k] < 0) == (c['d'] > 0)) for c in CL])
A = {k: ok(k) for k in ['J','Z','E2','C2','PA','PDd','PAd']}; Bc = np.array([c['b'] for c in CL])
# H4 nested leave-one-budget-out: choose the reading with the best pair share on the OTHER budgets, score it on the held-out budget
sel = np.zeros(len(CL)); chosen = {}
for b in np.unique(Bc):
    tr = Bc != b; Fc = np.array([c['f'] for c in CL])
    def ok_(k):   # harm rule on the TRAINING budgets: no family where J >= 0.75 drops by > 0.10
        for f in set(Fc[tr]):
            msk = tr & (Fc == f); j = A['J'][msk].mean()
            if j >= .75 and A[k][msk].mean() < j - .10: return False
        return True
    best = max([k for k in A if k == 'J' or ok_(k)], key=lambda k: A[k][tr].mean()); chosen[b] = best; sel[Bc == b] = A[best][Bc == b]
def boot(fn, n=4000):
    out = []
    for _ in range(n):
        ix = np.concatenate([rg.choice(np.where(Bc == b)[0], size=(Bc == b).sum()) for b in np.unique(Bc)]); out.append(fn(ix))
    return np.percentile(out, [2.5, 97.5])
ci = boot(lambda ix: sel[ix].mean() - A['J'][ix].mean())
Fh = np.array([c["f"] for c in CL]); harm = [f for f in set(Fh) if A["J"][Fh == f].mean() >= .75 and sel[Fh == f].mean() < A["J"][Fh == f].mean() - .10]
print(f"H4b-J harmed {harm} | per-model reading selection (LOBO): J {A['J'].mean():.3f} chosen {sel.mean():.3f} diff [{ci[0]:+.3f}, {ci[1]:+.3f}] shares " + ' '.join(f'{k} {v.mean():.3f}' for k, v in A.items()) + f" chosen per budget {chosen}")
