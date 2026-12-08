# 11-23 ADDITIVITY REGIME AT LENGTH step 1 readout: per length and budget, paired ln(J_knapJ / J_searchJ) over the 16 documents (mean,
# 95 % t-interval); 16K searchJ = S0 (its J from 2611220900_jr4k). Prints which 64K budgets go to step 2 (CI excludes 0).
import os, json, glob, numpy as np
from scipy.stats import t as tt
m = os.environ.get('M', 'Qwen3-8B'); J = {}
for f in glob.glob(f'save/awq_table/2611231400_longJ/{m}/shard*.jsonl') + glob.glob(f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): J[x['id']] = np.array(x['J'])
for L in ('16384', '65536', '131072'):
    ks = sorted({k.split(':')[2] for k in J if k.startswith(f'knapJ:{L}:')}, key=float); sel = []
    print(f'== {m} L {L}')
    for b in ks:
        a = J.get(f'S0:{b}') if L == '16384' else J.get(f'searchJ:{L}:{b}'); k = J[f'knapJ:{L}:{b}']
        if a is None: print(f'  {b}: searchJ unmeasured'); continue
        d = np.log(k) - np.log(a); h = tt.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        flag = d.mean() - h > 0 or d.mean() + h < 0; sel += [b] if flag else []
        print(f'  {b}: J searchJ {a.mean():.4f} knapJ {k.mean():.4f}  ln(knapJ/searchJ) {d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]{" *" if flag else ""}')
    print(f'  step-2 budgets (CI excludes 0): {sel}')
