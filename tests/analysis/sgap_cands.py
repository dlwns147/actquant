# 11-27 candidates for the surprisal-gap re-ranking test: per verdict budget, every plain-J archive config with memory within 1 % below b
# and J within 10 % of the best there (where attention-heavy near-ties exist, attn_avail.py), plus the knapsack-FP16 pick (diagnosis only,
# never pickable) -> save/awq_table/2611270330_<m>_<T>_sgapcand/archs.csv (idx, arch_json, budget, who, j)
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('U = {}')])
U = {}
for e in A: U.setdefault(key(e[0]), e)
A = list(U.values()); J = np.array([float(e[1]) for e in A]); Mm = np.array([mem(e[0]) for e in A])
Q_ = m.startswith('Qwen'); KF = f'save/awq_table/2611101700_{m}_{T}_finals' if Q_ else f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep'   # 11-29: Llama knapsack-FP16 finals (identity index)
KN = {int(r['idx']): r['arch_json'] for r in csv.DictReader(open(KF + '/archs.csv'))}
O = f'save/awq_table/2611270330_{m}_{T}_sgapcand'; os.makedirs(O, exist_ok=True); rows = []
for i, b in enumerate(B):
    ok = np.flatnonzero((Mm <= b) & (Mm > 0.99 * b)); jb = J[ok].min(); near = ok[J[ok] <= 1.10 * jb]
    for j in near: rows.append(dict(arch_json=key(A[j][0]), budget=b, who=f'cand_b{i}', j=J[j]))
    rows.append(dict(arch_json=json.dumps(json.loads(KN[2 * i + 1 if Q_ else i]), sort_keys=True), budget=b, who=f'knap_b{i}', j=''))
with open(O + '/archs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['idx', 'arch_json', 'budget', 'who', 'j']); w.writeheader()
    for k, r in enumerate(rows): w.writerow(dict(idx=k, **r))
print(O, len(rows))
