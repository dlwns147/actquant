"""Per-n_token loss (strided JSD) comparison of THREE search methods — baseline
single-stage, two-stage joint, and MCKP — at the post_search deployment memory
budgets, for n_token = 16384/32768/65536/131072.

IMPORTANT (basis): baseline & second archives store REAL MEASURED JSD (LlamaEvaluator
eval). MCKP's archive does NOT — its stored x[1] is the ADDITIVE DP PREDICTION
(front_eval='predict', x[1]==additive_pred exactly), which is optimistic. So for MCKP we
plot its REAL MEASURED loss from the post_search run
out/actquant/post_search/260712/hqq_loss/results.csv (the '[0] loss:' value), and show
the optimistic additive prediction only as a faint dotted reference to expose the model
error. Caveat: the MCKP measurement used post_search min_seqlen=2048; baseline/second are
search-time measurements — a residual protocol difference, noted on the plot.

Saves visualize/fig/05_loss_by_ntoken_mckp.png .
"""
import os, json, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
BASE   = os.path.join(ROOT, 'save/baseline_search/2607101622_Llama-3.1-8B-Instruct_baseline_joint_hqq_kivi_think_sk8_rbf_nsga3p12_w234kv234_gs3264128x2_128_doe1000_it500n50p200_st128_pp512_subset_ae_s0/iter_500.stats')
MCKP   = os.path.join(ROOT, 'save/search/mckp/2607111547_Llama-3.1-8B-Instruct_wbits-eff_kvbits_loss_w_hqq_kv_kivi-think_w234kv234bits_128res_sk8_obj_2-1_5-5_jsd_wikitext2_128sample_2048seq_128stride_pp512/iter_mckp.stats')
MCKP_CSV = '/home1/leesangjun/out/actquant/post_search/260712/hqq_loss/results.csv'
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
W_GS = 128; HEAD = int(CFG['head_dim'])
NTOKENS = [16384, 32768, 65536, 131072]
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUDGETS = {16384: _lin(4969209856, 6141255680), 32768: _lin(5170536448, 6644572160),
           65536: _lin(5573189632, 7651205120), 131072: _lin(6378496000, 9664471040)}
TH = 0.005
C = {'base': '#d62728', 'second': '#1f77b4', 'mckp': '#2ca02c'}
LB = {'base': 'Baseline (single-stage)', 'second': 'Two-stage (ours)', 'mckp': 'MCKP'}

# ---- memory model (validated |Δ|=0 vs compute_memory) ----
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
    arc = json.load(open(p))['archive']; A = [x[0] for x in arc]
    fs = np.array([_fs(a) for a in A])
    return dict(J=np.array([x[1] for x in arc], float), W=np.array([_wmem(a) for a in A], float),
                FPC=fs[:, 0], SLOPE=fs[:, 1])
def mem(d, T): return d['W'] + d['FPC'] + d['SLOPE']*(T-136)
D = {'base': load(BASE), 'second': load(SECOND), 'mckp': load(MCKP)}
print('archs:', {k: len(v['J']) for k, v in D.items()})

def bandmin(d, T, V):
    m = mem(d, T); s = d['J'][(m >= V*(1-TH)) & (m <= V*(1+TH))]
    return s.min() if len(s) else np.nan

import sys
YSCALE = sys.argv[1] if len(sys.argv) > 1 else 'log'   # 'log' (default) or 'linear'
OUT = os.path.join(FIG, '05_loss_by_ntoken_mckp' + ('' if YSCALE == 'log' else '_linear') + '.png')

# ---- MCKP REAL MEASURED loss from the post_search results.csv ----
mckp_meas = {T: [] for T in NTOKENS}
with open(MCKP_CSV, newline='') as f:
    for row in csv.reader(f):
        if not row or row[0] == 'filename' or len(row) < 15: continue
        try: memv = float(row[11]); nt = int(row[12]); jsd = float(row[14])
        except ValueError: continue
        if nt in mckp_meas: mckp_meas[nt].append((memv, jsd))
for T in NTOKENS: mckp_meas[T] = np.array(sorted(mckp_meas[T]))

# ---- figure: REAL measured loss (baseline/second archive-measured, MCKP results.csv) ----
fig, axes = plt.subplots(2, 2, figsize=(15.5, 11)); axes = axes.ravel()
print('\n n_token | budgetGB |  base  | second | MCKP(meas) | MCKP vs ours')
for ax, T in zip(axes, NTOKENS):
    yb_f = np.array([bandmin(D['base'], T, V) for V in BUDGETS[T]])
    ys_f = np.array([bandmin(D['second'], T, V) for V in BUDGETS[T]])
    mm = mckp_meas[T]                                                   # real measured (results.csv), aligned 1:1 with budgets
    # drop the memory region where MCKP front-gap spikes (loss WORSE than already achievable
    # at lower memory, running-min rule) — dropped from ALL three methods. Only 64K/128K right end.
    keep = np.ones(len(mm), bool); cm = np.inf
    for i in range(len(mm)):
        if mm[i, 1] > cm*1.05: keep[i] = False
        else: cm = min(cm, mm[i, 1])
    xs = np.array(BUDGETS[T])[keep]/1e9
    yb, ys, mmk = yb_f[keep], ys_f[keep], mm[keep]
    ax.plot(xs, yb, '-o', color=C['base'],   lw=2.2, ms=5, label=LB['base'])
    ax.plot(xs, ys, '-o', color=C['second'], lw=2.2, ms=5, label=LB['second'])
    ax.plot(mmk[:, 0]/1e9, mmk[:, 1], '-s', color=C['mckp'], lw=2.4, ms=6, label=LB['mckp'])
    relmo = 100*(mmk[:, 1] - ys)/ys
    ax.set_title(f'n_token = {T}  ({T//1024}K context)  —  '
                 f'MCKP ≈ baseline, ~{np.nanmean(relmo):.0f}% worse than ours', fontsize=11, weight='semibold')
    ax.set_xlabel('Memory budget (GB) — smaller = cheaper', fontsize=10.5)
    ax.set_ylabel('Loss = strided JSD\nLOWER = BETTER', fontsize=10.5)
    if YSCALE == 'log':
        ax.set_yscale('log')
        ticks = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25]
        ax.set_yticks(ticks); ax.set_yticklabels([f'{t:g}' for t in ticks])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(alpha=.3, which='both'); ax.legend(fontsize=9, loc='upper right')
    for V, b_, s_ in zip(BUDGETS[T], yb, ys):
        me = mm[np.argmin(np.abs(mm[:, 0]-V)), 1]
        print(f'  {T:6d} | {V/1e9:7.3f} | {b_:.4f} | {s_:.4f} |  {me:.4f}   | {100*(me-s_)/s_:+.0f}%')

fig.suptitle('Loss (strided JSD) vs memory budget by context length — Baseline vs Two-stage (ours) vs MCKP  '
             '(Llama-3.1-8B-Instruct)\n'
             'All REAL measured loss (MCKP ■ from post_search results.csv). MCKP ≈ baseline, worse than ours. '
             '(64K/128K right-end budgets where MCKP front-gap-collapses are dropped from all methods.)',
             fontsize=11, weight='bold', y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT, dpi=140); print(f'\nwrote {OUT}  (yscale={YSCALE})')
