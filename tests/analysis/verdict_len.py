# 11-29 DIAGNOSIS ONLY (verdict data -> upper bound; chooses nothing in the method): does the calibration-family mechanism (21:0x / 22:1x:
# at equal J more attention-W bits -> sharper, SHORTER answers, higher scores) appear on the 8 verdict families? Per budget, every benchmarked
# arm whose config differs from s0le (plain-J picks) vs s0le on the same items: family score difference, mean ln((answer tokens + 1) /
# (s0le's + 1)) on shared items, attention-W / MLP-W bit difference. Pooled over (arm, budget) pairs: correlations; knapsack table per budget.
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'], 'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TAG = T; Q = m.startswith('Qwen')
A = {'knapsack': (f'save/awq_table/2611101700_{m}_{TAG}_finals', lambda i: 2 * i + 1) if Q else (f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep', lambda i: i)}
for k, s in (('grid', '2611230600_{m}_{T}_grid'), ('knapJ', '2611230400_{m}_{T}_knapJ'), ('rashR1', '2611230600_{m}_{T}_rashR1'), ('jrsel', '2611231945_{m}_{T}_jrsel'), ('nv8sel', '2611241010_{m}_{T}_nv8250sel'),
             ('jctlsel', '2611241010_{m}_{T}_jctl250sel'), ('selm_prbf', '2611250200_{m}_{T}_selm_prbf'), ('rjsd', '2611261930_{m}_{T}_rjsdpick'), ('sgap', '2611270330_{m}_{T}_sgappick'), ('genome', '2611271930_{m}_{T}_genomepick')):
    A[k] = ('save/awq_table/' + s.format(m=m, T=TAG), lambda i: i)
S0 = (f'save/awq_table/2611231600_{m}_{TAG}_s0le', lambda i: i)
def items(D, i):
    o = {}
    for t in [t for ts in FAM.values() for t in ts]:
        f = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
        if not os.path.exists(f): return None
        o[t] = {x['input_sha256']: (100 * float(x['score']), x['generated_tokens']) for x in map(json.loads, open(f)) if 'score' in x}
        if not o[t]: return None
    return o
def arch(D, i):
    r = [x for x in csv.DictReader(open(D + '/archs.csv')) if int(x['idx']) == i]; return (json.loads(r[0]['arch_json']), r[0]) if r else (None, None)
P = []
for b in range(10):
    a0, _ = arch(S0[0], b); I0 = items(S0[0], b)
    if I0 is None: continue
    for nm, (D, f) in A.items():
        if not os.path.exists(D + '/archs.csv'): continue
        a, r = arch(D, f(b))
        if a is None or key(a) == key(a0) or (r.get('same_as_s0le') == 'True'): continue
        I = items(D, f(b))
        if I is None: continue
        dS, dL = {}, {}
        for fm, ts in FAM.items():
            dS[fm] = np.mean([np.mean([I[t][k][0] for k in set(I[t]) & set(I0[t])]) - np.mean([I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts])
            dL[fm] = np.mean([np.log((I[t][k][1] + 1) / (I0[t][k][1] + 1)) for t in ts for k in set(I[t]) & set(I0[t])])
        p, p0 = parts(a), parts(a0); P.append(dict(arm=nm, b=b, dS=dS, dL=dL, mac=np.mean(list(dS.values())), lnL=np.mean(list(dL.values())), dA=p[0] - p0[0], dM=p[1] - p0[1], dK=p[2] - p0[2], dV=p[3] - p0[3]))
        if nm == 'knapsack': print(f"  b{b} knapsack - s0le: macro {P[-1]['mac']:+.2f} | ln len {P[-1]['lnL']:+.3f} | attW {P[-1]['dA']:+.2f} mlpW {P[-1]['dM']:+.2f} K {P[-1]['dK']:+.2f} V {P[-1]['dV']:+.2f} | "
                                  + ' '.join(f"{fm} {dS[fm]:+.1f}/{dL[fm]:+.2f}" for fm in FAM))
n = len(P); print(f'== {m}: {n} (arm, budget) configs differing from s0le with all 8 families')
rng = np.random.default_rng(0)
def cor(x, y):
    x, y = np.array(x), np.array(y); r = np.corrcoef(x, y)[0, 1]; bs = []
    for _ in range(2000):
        j = rng.integers(0, len(x), len(x)); bs.append(np.corrcoef(x[j], y[j])[0, 1])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return f'{r:+.2f} [{lo:+.2f}, {hi:+.2f}]'
print('  corr(d macro, d ln answer length)', cor([p['mac'] for p in P], [p['lnL'] for p in P]))
print('  corr(d ln answer length, d attention W)', cor([p['lnL'] for p in P], [p['dA'] for p in P]), '| (d macro, d attention W)', cor([p['mac'] for p in P], [p['dA'] for p in P]))
for fm in FAM: print(f'  {fm:8s} corr(d score, d ln len) {cor([p["dS"][fm] for p in P], [p["dL"][fm] for p in P])} | corr(d ln len, d attW) {cor([p["dL"][fm] for p in P], [p["dA"] for p in P])} | mean d ln len {np.mean([p["dL"][fm] for p in P]):+.3f}')
