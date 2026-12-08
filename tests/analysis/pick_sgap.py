# 11-27 REGISTERED SURPRISAL-GAP RE-RANKING picks: per verdict budget the candidate with the lowest S = mean(KL(q||p) + H(q) - H(p))
# (gov 4K, 16 documents) with memory <= b; knapsack rows are diagnosis only. Writes save/awq_table/2611270330_<m>_<T>_sgappick/archs.csv
# (idx 0-9, same_as_s0le) and prints S / J / parts of pick, s0le and knapsack per budget.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
C = f'save/awq_table/2611270330_{m}_{T}_sgapcand'; R = {r['idx']: r for r in csv.DictReader(open(C + '/archs.csv'))}
S = {}
for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl')):
    g = x['src']['chat:gov_report']; S[str(x['idx'])] = (float(np.mean(np.array(g['kl_qp']) + np.array(g['dH']))), float(np.mean(g['jsd'])))
S0 = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); out = []
print(f'== {m}: {len(S)} of {len(R)} candidates measured')
for i, r0 in enumerate(S0):
    b = float(r0['budget']); cs = [(S[k][0], k) for k, r in R.items() if r['who'] == f'cand_b{i}' and k in S and mem(json.loads(r['arch_json'])) <= b]
    kn = [k for k, r in R.items() if r['who'] == f'knap_b{i}' and k in S]; s0k = key(json.loads(r0['arch_json']))
    s0 = [k for k, r in R.items() if r['who'] == f'cand_b{i}' and r['arch_json'] == s0k and k in S]
    if not cs: print(f'  {b}: no measured candidate'); continue
    sv, k = min(cs); a = json.loads(R[k]['arch_json']); same = key(a) == s0k
    f = lambda kk: f"S {S[kk][0]:.4f} J {S[kk][1]:.4f} parts {' '.join(f'{v:.2f}' for v in parts(json.loads(R[kk]['arch_json'])))}"
    print(f'  {b}: pick {f(k)}{" = s0le" if same else ""} | s0le {f(s0[0]) if s0 else "not among candidates"} | knapsack {f(kn[0]) if kn else "n/a"} | {len(cs)} candidates')
    out.append(dict(idx=i, arch_json=key(a), budget=r0['budget'], S=sv, memory_gib=round(mem(a), 4), same_as_s0le=same))
O = f'save/awq_table/2611270330_{m}_{T}_sgappick'; os.makedirs(O, exist_ok=True)
with open(O + '/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(f'-> {O}; rows that differ from s0le (to benchmark): {",".join(str(x["idx"]) for x in out if not x["same_as_s0le"]) or "none"}')
