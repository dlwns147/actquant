"""Per-n_token loss (measured strided JSD) comparison: baseline single-stage vs 2-stage
joint search, evaluated at the EXACT post_search.sh deployment memory budgets
(linspace(MIN,MAX,12) per n_token, ±0.5% band → min-JSD pick, as select_joint does).

One panel per context length (16384/32768/65536/131072). Each panel: the best achievable
loss at each of the 12 deployed memory budgets, baseline vs ours, with the % loss
reduction annotated. Saves visualize/fig/03_loss_by_ntoken.png .
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
BASE   = os.path.join(ROOT, 'save/baseline_search/2607101622_Llama-3.1-8B-Instruct_baseline_joint_hqq_kivi_think_sk8_rbf_nsga3p12_w234kv234_gs3264128x2_128_doe1000_it500n50p200_st128_pp512_subset_ae_s0/iter_500.stats')
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
W_GS = 128; HEAD = int(CFG['head_dim'])
NTOKENS = [16384, 32768, 65536, 131072]
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUDGETS = {16384: _lin(4969209856, 6141255680), 32768: _lin(5170536448, 6644572160),
           65536: _lin(5573189632, 7651205120), 131072: _lin(6378496000, 9664471040)}
TH = 0.005
C_SEC, C_BASE = '#1f77b4', '#d62728'
L_SEC, L_BASE = 'Two-stage search (ours)', 'Baseline (single-stage)'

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
S = load(SECOND); B = load(BASE)
def mem(d, T): return d['W'] + d['FPC'] + d['SLOPE']*(T-136)

fig, axes = plt.subplots(2, 2, figsize=(15, 11)); axes = axes.ravel()
print(' n_token | budget GB | ours JSD | base JSD | reduction')
for ax, T in zip(axes, NTOKENS):
    mS = mem(S, T); mB = mem(B, T)
    xs, sj, bj = [], [], []
    for V in BUDGETS[T]:
        s = S['J'][(mS >= V*(1-TH)) & (mS <= V*(1+TH))]
        b = B['J'][(mB >= V*(1-TH)) & (mB <= V*(1+TH))]
        if len(s) and len(b):
            xs.append(V/1e9); sj.append(s.min()); bj.append(b.min())
    xs, sj, bj = np.array(xs), np.array(sj), np.array(bj)
    ax.fill_between(xs, sj, bj, color='#ffd7a8', alpha=.7, zorder=1)
    ax.plot(xs, bj, '-o', color=C_BASE, lw=2.4, ms=6, label=L_BASE, zorder=3)
    ax.plot(xs, sj, '-o', color=C_SEC,  lw=2.4, ms=6, label=L_SEC, zorder=3)
    # annotate % reduction at a few budgets (every 3rd to avoid clutter)
    for i in range(0, len(xs), 3):
        ax.annotate(f'-{100*(bj[i]-sj[i])/bj[i]:.0f}%', (xs[i], sj[i]), textcoords='offset points',
                    xytext=(0, -15), ha='center', fontsize=9, color=C_SEC, weight='bold')
    rel = 100*(bj-sj)/bj
    ax.set_title(f'n_token = {T}  ({T//1024}K context)\n'
                 f'ours loses {rel.mean():.0f}% less quality on average (range {rel.min():.0f}–{rel.max():.0f}%)',
                 fontsize=12, weight='semibold')
    ax.set_xlabel('Memory budget (GB) — the value passed to post_search.sh', fontsize=10.5)
    ax.set_ylabel('Best loss found = strided JSD\nLOWER = BETTER', fontsize=10.5)
    ax.set_yscale('log'); ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=10, loc='upper right')
    for V, s_, b_ in zip(BUDGETS[T], [S['J'][(mS >= V*(1-TH)) & (mS <= V*(1+TH))] for V in BUDGETS[T]],
                         [B['J'][(mB >= V*(1-TH)) & (mB <= V*(1+TH))] for V in BUDGETS[T]]):
        if len(s_) and len(b_):
            print(f'  {T:6d} | {V/1e9:8.3f} | {s_.min():.4f}  | {b_.min():.4f}  | {100*(b_.min()-s_.min())/b_.min():4.0f}%')

fig.suptitle('Loss (strided JSD) at each deployment memory budget: baseline vs two-stage search, by context length\n'
             'Blue below red = ours finds a lower-loss model at the same budget  (Llama-3.1-8B-Instruct)',
             fontsize=13.5, weight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
o = os.path.join(FIG, '03_loss_by_ntoken.png'); fig.savefig(o, dpi=140); print('\nwrote', o)
