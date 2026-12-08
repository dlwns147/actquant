"""Power curve figure from results/sim/*.json (raw simulation outputs)."""
import json, glob, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a, b in zip(ax, ['5.155', '5.762']):
    S = sorted([json.load(open(f)) for f in glob.glob(f'{R}/sim/sim_{b}_*.json') if '_knee_' in f or '_null_' in f], key=lambda d: d['delta_pp'])
    x = [d['delta_pp'] for d in S]
    for k, lab in (('power_both', 'both bounds > 0 (decision)'), ('win_mean', 'gain over mean > 0'), ('win_raw', 'gain over raw widths > 0'), ('recovered', 'planted module selected')):
        a.plot(x, [d[k] for d in S], marker='o', label=lab)
    a.axhline(0.8, ls='--', c='gray', lw=0.8); a.set_title(f'{b} GiB (base wrong rate {S[0]["p0"]:.3f})'); a.set_xlabel('planted knee: extra wrong answers (pp)')
ax[0].set_ylabel('fraction of 24 simulated runs'); ax[1].legend(fontsize=7, loc='upper left'); fig.tight_layout()
fig.savefig(f'{R}/figures/power.png', dpi=110)
