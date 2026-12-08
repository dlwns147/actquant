# 11-22 (PROJECT.md 'NON-VERDICT CALIBRATION MAP', user: 'don't use verdict results'): exchange rates r_g for the calibrated-price
# search value J_r from tasks DISJOINT from the 8-family verdict. Same estimator as jr_g1p.py: per family the cell's benchmark damage
# (FP16 minus cell, paired items) per unit of the cell's ADDITIVE J (per-module JSD table on the search protocol), normalised by that
# family's aggregate rate, averaged over families with equal weight (the stated task profile), SE-shrunk to 1 (method of moments);
# cells whose additive J is unresolved (<= 2 x the table's largest negative marginal) keep r = 1.
# Families (non-verdict): RULER retrieval (niah_* x 8), RULER tracing (vt), RULER aggregation (cwe, fwe), RULER QA (qa_squad, qa_hotpot),
# LongBench single-doc QA (narrativeqa, multifieldqa_en), LongBench summarization (gov_report), LongBench-E multi-doc QA (hotpotqa,
# 2wikimqa), LongBench-E synthetic (passage_count, passage_retrieval_en). ICL / re-rank / code: no non-verdict data -> not represented.
# Writes tests/analysis/jr_rates_nv_<m>.json (utils/price_adj.py format). Usage: M=<model> python3 tests/analysis/jr_rates_nv.py
import os, sys, json, csv, glob, numpy as np
sys.path.insert(0, '.')
from utils.price_adj import PriceAdj, GRP
m = os.environ.get('M', 'Qwen3-8B'); tag = 'h200' if m.startswith('Qwen') else 'pro'
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'
AA = list(csv.DictReader(open(AD + '/archs.csv'))); cells = [r['who'] for r in AA[1:]]
FAM = {'RULER retrieval': ('ruler', [f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')]),
       'RULER tracing': ('ruler', ['ruler_vt']), 'RULER aggregation': ('ruler', ['ruler_cwe', 'ruler_fwe']),
       'RULER QA': ('ruler', ['ruler_qa_squad', 'ruler_qa_hotpot']),
       'LB single-doc QA': ('lb', ['narrativeqa', 'multifieldqa_en']), 'LB summarization': ('lb', ['gov_report']),
       'LBE multi-doc QA': ('lbe', ['hotpotqa', '2wikimqa']), 'LBE synthetic': ('lbe', ['passage_count', 'passage_retrieval_en'])}
SUB = {'ruler': f'm_ruler16k_{tag}', 'lb': 'm_lbnv2_h200' if tag == 'h200' else 'm_lbnv_pro', 'lbe': f'm_lbenv_{tag}'}
def items(kind, idx):
    o = {}
    if kind == 'ruler':
        f = f'{AD}/{SUB[kind]}/ruler_{idx}_len16384_s50/per_example_s0.jsonl'
        if not os.path.exists(f): return None
        for x in map(json.loads, open(f)): o.setdefault(x['task'], {})[x['input_sha256']] = 100 * float(x['score'])
    else:
        d = f'{AD}/{SUB[kind]}/longbench_{idx}/pred' if kind == 'lb' else f'{AD}/{SUB[kind]}/longbench_e_{idx}/pred_e'
        for f in glob.glob(d + '/*.jsonl'):
            R = [json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[os.path.basename(f)[:-6]] = {x['input_sha256']: 100 * float(x['score']) for x in R}
        if not o: return None
    return o
P = PriceAdj(f'tests/analysis/jr_rates_{m}.json')        # only for the marginal table and its helpers (rates are recomputed here)
W3 = lambda L: {'E': range(0, L // 3), 'M': range(L // 3, 2 * L // 3), 'L': range(2 * L // 3, L)}
Jg = {}
for t, ls in W3(P.L).items():
    for g in ('qk2', 'vo2', 'mlp2'): Jg[f'{g}_{t}'] = sum(P.dw(mod, l, 2) for mod, gg in GRP.items() if gg == g for l in ls)
    Jg[f'kc2_{t}'] = sum(P.dkv('ke', l, [2, 128], 0) for l in ls); Jg[f'vc2_{t}'] = sum(P.dkv('ve', l, [2, 128], 0) for l in ls)
    Jg[f'kp64_{t}'] = sum(P.dkv('ke', l, [4, 128], 64) for l in ls); Jg[f'vp64_{t}'] = sum(P.dkv('ve', l, [4, 128], 64) for l in ls)
floor = max([-v for x in P.W.values() for v in x['d'] if v < 0] + [-v for x in P.K.values() for v in x['d'] if v < 0] + [0.0])
ok = [c for c in cells if Jg[c] > 2 * floor]
rg = np.random.default_rng(0); B, SE, have = {}, {}, {}
for fam, (kind, ts) in FAM.items():
    F = items(kind, 0)
    if F is None or not all(t in F for t in ts): print(f'  {fam}: FP16 row missing'); continue
    B[fam], SE[fam] = {}, {}
    for r in AA[1:]:
        X = items(kind, int(r['idx']))
        if X is None or not all(t in X for t in ts): continue
        D_ = [np.array([F[t][k] - X[t][k] for k in sorted(set(F[t]) & set(X[t]))]) for t in ts]
        B[fam][r['who']] = np.mean([d.mean() for d in D_])
        SE[fam][r['who']] = np.std([np.mean([d[rg.integers(len(d), size=len(d))].mean() for d in D_]) for _ in range(300)])
    have[fam] = len(B[fam])
print(f'== {m}: cells measured per family ' + ', '.join(f'{f} {n}/21' for f, n in have.items()))
fams = [f for f in B if have[f] == 21]
if len(fams) < len(FAM) and '--partial' not in sys.argv:
    print('  map incomplete - rates not written (pass --partial to preview)'); sys.exit(0)
agg = {f: sum(B[f][c] for c in ok) / sum(Jg[c] for c in ok) for f in fams}
# 11-23 (before the final rates; preview showed RULER QA's 2 x 50 items swinging +-20 in rate units): families are combined by
# PRECISION (inverse bootstrap variance of each family's rate for that cell), not equal weight - the equal-weight version
# (tests/analysis/jr_rates_nv_equalw.py) let the noisiest family dominate. Same shrinkage afterwards.
# A family with ZERO bootstrap SE for a cell (no item changed: at ceiling) says nothing about that cell's rate -> left out for it.
rf = {(f, c): (B[f][c] / Jg[c]) / agg[f] for f in fams for c in ok}; vf = {(f, c): (SE[f][c] / Jg[c] / agg[f]) ** 2 for f in fams for c in ok}
inf = {c: [f for f in fams if vf[f, c] > 0] for c in ok}
ok = [c for c in ok if inf[c]]
r0 = {c: sum(rf[f, c] / vf[f, c] for f in inf[c]) / sum(1 / vf[f, c] for f in inf[c]) for c in ok}
se = {c: (1 / sum(1 / vf[f, c] for f in inf[c])) ** 0.5 for c in ok}
tau2 = max(np.var([r0[c] for c in ok]) - np.mean([se[c] ** 2 for c in ok]), 0.0)
r = {c: (1 + (r0[c] - 1) * tau2 / (tau2 + se[c] ** 2)) if c in ok else 1.0 for c in cells}
print(f'  families used {fams}; tau^2 {tau2:.2f}; unresolved {[c for c in cells if c not in ok]}')
print('  rates: ' + ' '.join(f'{c} {r[c]:.2f}' for c in cells))
if len(fams) == len(FAM) or os.environ.get('WRITE_PARTIAL'):   # 11-23: WRITE_PARTIAL=<tag> writes the rates of the families complete so far (stated deviation)
    json.dump(dict(model=m, rates=r, table=json.load(open(f'tests/analysis/jr_rates_{m}.json'))['table'], tau2=tau2, families=fams,
                   source='non-verdict map (RULER, LongBench narrativeqa / multifieldqa_en / gov_report, LongBench-E hotpotqa / 2wikimqa / passage_*)'),
              open(f"tests/analysis/jr_rates_nv{os.environ.get('WRITE_PARTIAL', '')}_{m}.json", 'w'), indent=1)
    print(f"  -> tests/analysis/jr_rates_nv{os.environ.get('WRITE_PARTIAL', '')}_{m}.json")
