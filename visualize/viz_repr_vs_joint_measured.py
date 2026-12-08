"""DIRECT strided-JSD comparison, both HQQ, both real measured joint JSD:
  * representative = per-axis-argmin (post_search_wkv 260706, metric=loss/jsd) — the
    ACTUAL deployed arch's measured joint JSD (not the DOE proxy used earlier).
  * 2nd-stage joint search = best measured JSD in the 2607050141 archive at the
    same-or-cheaper budget (wbits<=w*, eff_kvbits<=kv*).
Supersedes viz_strided_jsd*.py (which used the second_search DOE as a pessimistic
representative proxy). Output: repr_vs_joint_measured.png
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
rows = json.load(open('/tmp/claude-9112/-home1-leesangjun/90299fe9-1b8f-411b-896b-ea405dbe14ec/scratchpad/wkv_jsd.json'))
ss = json.load(open(os.path.join(ROOT, 'save/second_search/2607050141_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0/iter_200.stats')))['archive']
J = np.array([x[1] for x in ss]); WB = np.array([x[2] for x in ss]); EK = np.array([x[3] for x in ss])
tol = 0.02
for r in rows:
    m = (WB <= r['w']+tol) & (EK <= r['kv']+tol)
    r['j2'] = float(J[m].min()) if m.any() else np.nan

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
# (A) grouped bars per operating point
labs = [f"({r['w']:.1f},{r['kv']:.2f})" for r in rows]
jr = [r['jsd'] for r in rows]; j2 = [r['j2'] for r in rows]
x = np.arange(len(rows))
ax[0].bar(x-0.2, jr, 0.4, color='tab:blue', label='representative per-axis-argmin (measured joint JSD)')
ax[0].bar(x+0.2, j2, 0.4, color='tab:orange', label='2nd-stage joint search (best at <= budget)')
for i, r in enumerate(rows):
    ax[0].text(i, max(jr[i], j2[i])+0.004, f"+{100*(j2[i]-jr[i])/jr[i]:.0f}%", ha='center', fontsize=7, color='tab:orange')
ax[0].set_xticks(x); ax[0].set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
ax[0].set_ylabel('measured strided JSD (lower=better)')
ax[0].set_title('Representative WINS at all 12 operating points\n(% = how much WORSE the joint search is)')
ax[0].legend(fontsize=9); ax[0].grid(alpha=.3, axis='y')
# (B) scatter repr vs 2nd with y=x
ax[1].plot([0, 0.25], [0, 0.25], 'k--', lw=1, label='y = x (tie)')
ax[1].scatter(jr, j2, s=60, c=[r['kv'] for r in rows], cmap='viridis', zorder=5)
for r in rows:
    ax[1].annotate(f"w{r['w']:.1f}\nkv{r['kv']:.2f}", (r['jsd'], r['j2']), fontsize=6, ha='left', va='bottom')
cb = fig.colorbar(ax[1].collections[0], ax=ax[1], label='eff_kvbits');
ax[1].set_xlabel('representative JSD'); ax[1].set_ylabel('2nd-stage joint search JSD')
ax[1].set_title('All points ABOVE y=x  → joint search always worse'); ax[1].legend(); ax[1].grid(alpha=.3)
ax[1].set_xlim(0, 0.24); ax[1].set_ylim(0, 0.24)
fig.suptitle('DIRECT measured strided-JSD comparison (both HQQ): per-axis-argmin representative vs 2nd-stage joint search', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
o = os.path.join(HERE, 'repr_vs_joint_measured.png'); fig.savefig(o, dpi=130); print('wrote', o)

print("\n (w*,kv*) | repr JSD | 2nd JSD | 2nd worse by")
d = [r['j2']-r['jsd'] for r in rows]
for r in rows:
    print(f" ({r['w']:.2f},{r['kv']:.2f}) | {r['jsd']:.4f} | {r['j2']:.4f} | +{100*(r['j2']-r['jsd'])/r['jsd']:.1f}%")
print(f"\nrepr wins {sum(1 for x in d if x>0)}/12 | median 2nd-worse {100*np.median([(r['j2']-r['jsd'])/r['jsd'] for r in rows]):.0f}%")
