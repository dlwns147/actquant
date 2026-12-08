"""WHY post_search selected the collapsing MCKP arch at the 131072 high-memory budgets.

Selection rule (post_search select_joint): among archs whose memory is within ±0.5% of
the deployment budget, pick the one with the lowest STORED loss (= MCKP additive
prediction), n=1. So the pick is only as good as what sits inside that narrow memory band.

Root cause (quantified): at 128K, MCKP's balanced high-weight-bit archs (the low-loss ones)
stop at ~9.2 GB memory — from 9.2→10.4 GB its archive has a COVERAGE GAP containing only
KV-saturated / weight-starved archs. The budgets 9.37 & 9.66 GB fall in that gap, so the
selection is FORCED onto a weight-starved arch (3-bit weights dominate JSD → collapse).
The two-stage archive covers every memory bin with balanced archs, so it never collapses.

Panels (fig/07_mckp_why_selected.png):
  A  MCKP archive in (memory@128K, loss), colored by weight-bits — the budget band lands
     where only low-wbits (dark) archs exist; the picked arch is circled
  B  balanced-arch (wbits≥3.9) count per memory bin — MCKP hits 0 above 9.2 GB, second doesn't
"""
import os, json, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
MCKP   = os.path.join(ROOT, 'save/search/mckp/2607111547_Llama-3.1-8B-Instruct_wbits-eff_kvbits_loss_w_hqq_kv_kivi-think_w234kv234bits_128res_sk8_obj_2-1_5-5_jsd_wikitext2_128sample_2048seq_128stride_pp512/iter_mckp.stats')
MCKP_CSV = '/home1/leesangjun/out/actquant/post_search/260712/hqq_loss/results.csv'
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
W_GS = 128; HEAD = int(CFG['head_dim']); T = 131072; TH = 0.005
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUD = _lin(6378496000, 9664471040)
V_OK, V_BAD = BUD[9], BUD[10]                       # 9.07 GB (fine) vs 9.37 GB (collapse)

def _wmem(a):
    wm = 0
    for lin in CFG['linear']:
        o, i = map(int, CFG['linear_shape'][lin])
        for b in a['q']['w'][lin]:
            wm += o*i*b//8
            if b < 16: wm += (i//W_GS)*o*4
    return wm + int(CFG['vocab_size'])*int(CFG['hidden_size'])*4 + int(CFG['n_norm'])*int(CFG['hidden_size'])*2 + int(CFG['max_position_embeddings'])*HEAD*2
def _fs(a):
    F = Sl = 0.0; p = a.get('p', {})
    for t in ['k', 'v']:
        nh = int(CFG['linear_shape'][CFG[f'{t}_linear']][0])//HEAD
        for (b, gs), pr in zip(a['q'][t], p.get(t, [0]*len(a['q'][t]))):
            full = nh*HEAD; pru = nh*(HEAD-pr)
            qm = lambda d: d*b/8 + ((d/gs)*4 if b < 16 else 0)
            if pr > 0: F += 40*full*2 + 96*pru*2; Sl += qm(pru)
            else:      F += 136*full*2;           Sl += qm(full)
    return F, Sl
def load(p):
    arc = json.load(open(p))['archive']; A = [x[0] for x in arc]; fs = np.array([_fs(a) for a in A])
    W = np.array([_wmem(a) for a in A])
    return dict(J=np.array([x[1] for x in arc], float), WB=np.array([x[2] for x in arc], float),
                EK=np.array([x[3] for x in arc], float), M=W + fs[:, 0] + fs[:, 1]*(T-136))
S = load(SECOND); M = load(MCKP)
mck_meas = []
for row in csv.reader(open(MCKP_CSV)):
    if not row or row[0] == 'filename' or len(row) < 15: continue
    try:
        if int(row[12]) == T: mck_meas.append((float(row[11]), float(row[14])))
    except ValueError: pass
mck_meas = np.array(sorted(mck_meas))

fig, (axA, axB) = plt.subplots(1, 2, figsize=(17, 7.2), gridspec_kw={'width_ratios': [1.25, 1]})

# ---- A: selection on the memory axis, colored by weight-bits ----
sc = axA.scatter(M['M']/1e9, M['J'], c=M['WB'], s=7, cmap='viridis', alpha=.55, vmin=2.3, vmax=4.25)
cb = fig.colorbar(sc, ax=axA, label='weight-bits (wbits)  —  dark = starved, bright = healthy')
axA.set_yscale('log')
for V, col, lab in [(V_OK, '#2ca02c', f'budget {V_OK/1e9:.2f} GB (fine)'),
                    (V_BAD, '#d62728', f'budget {V_BAD/1e9:.2f} GB (COLLAPSE)')]:
    axA.axvspan(V*(1-TH)/1e9, V*(1+TH)/1e9, color=col, alpha=.22)
    idx = np.where((M['M'] >= V*(1-TH)) & (M['M'] <= V*(1+TH)))[0]
    b = idx[np.argmin(M['J'][idx])]                 # what post_search picks (min stored/pred loss)
    axA.scatter(M['M'][b]/1e9, M['J'][b], s=200, facecolors='none', edgecolors=col, lw=2.4, zorder=6)
axA.annotate('band at 9.37 GB contains ONLY dark (weight-starved) archs\n'
             '→ post_search is forced to pick one → JSD collapses',
             xy=(V_BAD/1e9, 0.09), xytext=(7.4, 0.16), fontsize=9, color='#d62728',
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.3))
axA.annotate('bright (healthy) archs\nexist only BELOW ~9.2 GB', xy=(8.9, 0.02), xytext=(6.7, 0.028),
             fontsize=9, color='#2ca02c', arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.2))
axA.set_xlabel('total memory @128K (GB)', fontsize=11)
axA.set_ylabel('MCKP stored (predicted) loss — what selection ranks on', fontsize=11)
axA.set_title('(A) The selection: post_search picks argmin-loss WITHIN the ±0.5% memory band\n'
              'At 9.37 GB the band only holds weight-starved archs (dark) → the pick is doomed',
              fontsize=11.5, weight='semibold')
axA.set_xlim(6.3, 10.6); axA.grid(alpha=.25, which='both')

# ---- B: root cause — balanced-arch coverage per memory bin ----
bins = np.arange(8.6, 10.05, 0.1)
cM = [((M['WB'] >= 3.9) & (M['M'] >= lo*1e9) & (M['M'] < (lo+0.1)*1e9)).sum() for lo in bins[:-1]]
cS = [((S['WB'] >= 3.9) & (S['M'] >= lo*1e9) & (S['M'] < (lo+0.1)*1e9)).sum() for lo in bins[:-1]]
x = bins[:-1] + 0.05
axB.bar(x-0.02, cM, 0.04, color='#2ca02c', label='MCKP')
axB.bar(x+0.02, cS, 0.04, color='#1f77b4', label='Two-stage (ours)')
axB.axvspan(V_BAD*(1-TH)/1e9, V_BAD*(1+TH)/1e9, color='#d62728', alpha=.20)
axB.axvline(9.2, color='#2ca02c', ls='--', lw=1.3)
axB.annotate('MCKP balanced archs\n= 0 above 9.2 GB\n(coverage GAP)', xy=(9.5, 5), xytext=(9.25, 200),
             fontsize=9, color='#2ca02c', arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.2))
axB.annotate('9.37 GB budget\nlands in the gap', xy=(V_BAD/1e9, 0), xytext=(9.0, 90),
             fontsize=9, color='#d62728', arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))
axB.set_yscale('symlog'); axB.set_xlabel('total memory @128K (GB)', fontsize=11)
axB.set_ylabel('# balanced archs (wbits ≥ 3.9) in bin', fontsize=11)
axB.set_title('(B) Root cause: MCKP\'s balanced (low-loss) archs stop at ~9.2 GB;\n'
              'ours covers every memory bin → never forced into a bad pick', fontsize=11.5, weight='semibold')
axB.legend(fontsize=10); axB.grid(alpha=.25, axis='y')

fig.suptitle('WHY post_search selected the collapsing MCKP arch @128K — a memory-coverage gap in MCKP\'s DP front, '
             'not a ranking mistake  (Llama-3.1-8B-Instruct)', fontsize=12.5, weight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
o = os.path.join(FIG, '07_mckp_why_selected.png'); fig.savefig(o, dpi=140); print('wrote', o)
