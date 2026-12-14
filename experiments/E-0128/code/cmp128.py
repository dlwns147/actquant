"""E-0128 p1: known-answer comparison of ka/cells/*.npz (eval128) with the E-0124 cells (cwd /SSD/actquant_rloop/E-0128)."""
import numpy as np, json, os
R = '/SSD/actquant_rloop/E-0124/cells'
for name, ref in (('ka_a0', None), ('ka_pk_fp32_m128', 'PK-fp32_m128'), ('ka_k3_fp32_m128', 'K3-fp32_m128'), ('ka_pk_s20_m128', 'PK-S20_m128')):
    f = f'ka/cells/{name}.npz'
    if not os.path.exists(f): print(name, 'MISSING'); continue
    a = np.load(f)['jsd'].astype(np.float64); c = json.load(open(f'ka/cells/{name}.json'))
    if ref is None: print(name, 'max|JSD|', float(np.abs(a).max()), 'mean', float(a.mean()), 'top1', c['top1_mean'], 'bad', c['count_not_one'], c['token_mismatch'], c['preempted'], '->', 'OK (0)' if a.max() == 0 else 'NOT ZERO'); continue
    b = np.load(f'{R}/{ref}.npz')['jsd'].astype(np.float64); dd = np.abs(a - b)
    print(name, 'vs', ref, 'N', len(a), 'max|dJSD|', float(dd.max()), 'n>1e-6', int((dd > 1e-6).sum()), 'mean new/old', float(a.mean()), float(b.mean()), 'bit-equal' if (a == b).all() else 'NOT bit-equal',
          'sec', round(c['sec']), 'bad', c['count_not_one'], c['token_mismatch'], c['preempted'], c['over_rows'])
