"""E-0157 step 6: required design from the variance components of results/data/resolution.json. SE^2 = vb/n + vw/(n s). Resolved = the 95 % interval (z 1.96) excludes 0 when the true effect = E (needs E/SE >= 1.96) ; 80 % power needs E/SE >= 2.80."""
import json, numpy as np
Rz = json.load(open('results/data/resolution.json'))
sets = {'close pair HX1017 vs HG7': 'HX1017 vs HG7 (4)', 'DB7 vs HG7': 'DB7 vs HG7 (12 seeds)', 'P138A vs P138B': 'P138A vs P138B (4)', 'noise-only HG7 6-9 vs 10-13': 'noise only: HG7 6-9 vs 10-13', 'largest gap HX1017 vs HX0': 'HX1017 vs HX0 (4)'}
SEC_PER_UNIT = 2306 / 480; GPUH = SEC_PER_UNIT / 3600
print('GPU-h per plan-unit (item x seed) from the P52DB7 accuracy run: %.5f  (480 units = %.2f GPU-h); 64 GPU-h = %d plan-units' % (GPUH, 480 * GPUH, 64 / GPUH))
for nm, key in sets.items():
    c = Rz[key]; vb, vw = c['var_between'], c['var_within']; print(f'\n{nm}: vb {vb:.4f} vw {vw:.4f}')
    for E in (4, 3):
        for z, lab in ((1.96, 'CI excludes 0'), (2.80, '80% power')):
            se = E / 100 / z; row = []
            for n in (120, 240):
                rem = se ** 2 - vb / n
                row.append(f'n={n}: ' + (f'{int(np.ceil(vw / rem / n))} seeds' if rem > 0 else 'impossible (between-item floor SE %.2f pts)' % (100 * np.sqrt(vb / n))))
            print(f'  +{E} pts, {lab}: ' + '; '.join(row))
# budget: plans in the accuracy contest
for npl in (6, 9):
    for n in (120, 240):
        s = int(64 / GPUH / npl / n); print(f'{npl} plans, {n} items: {s} seeds fit in 64 GPU-h ({s*n*npl*GPUH:.1f} GPU-h)')
