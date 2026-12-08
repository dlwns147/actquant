"""macro13 feature visualisation — what the benchmark-target selector sees.

`macro13` is the per-arch feature vector used by the winning benchmark-target
top-1 selector (gov_jsd + macro13 GP).  It is the module-wise MEAN of the arch
dict (arch_json), needing NO extra measurement at post_search time:

    [0:7]  mean weight bits of q,k,v,o_proj + gate,up,down_proj  (7 linears)
    [7:9]  mean K-cache (bits, group_size)
    [9:11] mean V-cache (bits, group_size)
    [11:13] mean K-prune-dim, V-prune-dim (ThinK removed channels)

This is coarser than the 416-d per-layer genome but richer than the
(wbits, eff_kvbits) comp-obj scalars.  The point of these panels: no single
macro13 component predicts the benchmark on its own (weights correlate but
saturate; KV terms are individually weak), yet a GP over all 13 reaches the
measurement-noise floor — i.e. the signal is in the COMBINATION.

Outputs (this dir):
    macro13_corr_bar.png       per-component |rho| with RULER / LB-E
    macro13_scatter.png        4 key components vs RULER, colored by eff_kvbits
    macro13_gp_pred.png        macro13-GP OOF prediction vs actual (both benches)
"""
import os, csv, json, warnings
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SAVE = os.path.join(ROOT, 'save', 'correlation',
    '2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_'
    'g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r')

LINS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
        'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
NAMES = ['q_bit', 'k_bit', 'v_bit', 'o_bit', 'gate_bit', 'up_bit', 'down_bit',
         'K$_{cache}$_bit', 'K_gs', 'V$_{cache}$_bit', 'V_gs', 'K_prune', 'V_prune']
RT10 = ['niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
        'niah_multiquery', 'ruler_vt', 'ruler_cwe', 'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot']
LBT = ['qasper', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'gov_report', 'multi_news',
       'trec', 'triviaqa', 'samsum', 'passage_count', 'passage_retrieval_en', 'lcc', 'repobench-p']

# theme-neutral but print-friendly
C_R, C_L = '#2668b3', '#c1573c'


def fget(r, k):
    v = r.get(k, '')
    try:
        return float(v)
    except ValueError:
        return None


def macro13(a):
    m = [float(np.mean(a['q']['w'][lin])) for lin in LINS]
    for kk in ('k', 'v'):
        m.append(float(np.mean([b for b, _ in a['q'][kk]])))
        m.append(float(np.mean([gs for _, gs in a['q'][kk]])))
    return m + [float(np.mean(a['p']['k'])), float(np.mean(a['p']['v']))]


def spearman(a, b):
    def rk(v):
        o = np.argsort(v, kind='mergesort'); r = np.empty(len(v)); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
                j += 1
            r[o[i:j + 1]] = (i + j) / 2; i = j + 1
        return r
    return float(np.corrcoef(rk(np.asarray(a)), rk(np.asarray(b)))[0, 1])


with open(os.path.join(SAVE, 'archs.csv')) as f:
    arows = {r['idx']: r for r in csv.DictReader(f)}
with open(os.path.join(SAVE, 'correlation.csv')) as f:
    data = list(csv.DictReader(f))

M, YR, YL, KV = [], [], [], []
for r in data:
    rt = [fget(r, f'ruler__{t}') for t in RT10]
    lb = []
    for t in LBT:
        bs = [fget(r, f'longbench_e__{t}__{b}') for b in ('0-4k', '4-8k', '8k+')]
        if any(v is None for v in bs):
            lb = None; break
        lb.append(sum(bs) / 3)
    kv = fget(r, 'eff_kvbits')
    if any(v is None for v in rt) or lb is None or kv is None:
        continue
    M.append(macro13(json.loads(arows[r['idx']]['arch_json'])))
    YR.append(sum(rt) / 10); YL.append(sum(lb) / 13); KV.append(kv)
M = np.array(M); YR = np.array(YR); YL = np.array(YL); KV = np.array(KV)
n = len(M)
print(f"n={n}")

# ── Figure 1 : per-component |rho| bars ─────────────────────────────────────
rR = [spearman(M[:, i], YR) for i in range(13)]
rL = [spearman(M[:, i], YL) for i in range(13)]
fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(13)
ax.bar(x - 0.2, np.abs(rR), 0.4, color=C_R, label='|rho| vs RULER clean10')
ax.bar(x + 0.2, np.abs(rL), 0.4, color=C_L, label='|rho| vs LongBench-E')
for i in range(13):
    ax.text(i - 0.2, abs(rR[i]) + .01, f'{rR[i]:+.2f}', ha='center', va='bottom', fontsize=6.5, color=C_R)
    ax.text(i + 0.2, abs(rL[i]) + .01, f'{rL[i]:+.2f}', ha='center', va='bottom', fontsize=6.5, color=C_L)
ax.axvspan(-0.5, 6.5, color='#000', alpha=.04)
ax.axvspan(6.5, 12.5, color='#f0a000', alpha=.06)
ax.text(3, 1.02, 'weight bits (7)', ha='center', fontsize=9, style='italic')
ax.text(9.5, 1.02, 'KV cache / group-size / prune (6)', ha='center', fontsize=9, style='italic')
ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=45, ha='right', fontsize=8)
ax.set_ylim(0, 1.1); ax.set_ylabel('|Spearman rho| with benchmark')
ax.set_title('macro13: each component alone vs benchmark  (n=%d)\n'
             'weights correlate strongly but saturate; KV terms individually weak '
             '— the GP combines them' % n, fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=.3, axis='y')
fig.tight_layout()
o1 = os.path.join(HERE, 'macro13_corr_bar.png'); fig.savefig(o1, dpi=130); plt.close(fig); print('wrote', o1)

# ── Figure 2 : key single-component scatters vs RULER (color = eff_kvbits) ──
KEYS = [(0, 'q_bit (weight axis)'), (7, 'K$_{cache}$ mean bits (KV axis)'),
        (11, 'K_prune mean (ThinK)'), (9, 'V$_{cache}$ mean bits')]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
sc = None
for k, (ci, lab) in enumerate(KEYS):
    ax = axes[k]
    sc = ax.scatter(M[:, ci], YR, s=22, c=KV, cmap='viridis', alpha=.8, edgecolors='none')
    ax.set_title(f'{lab}\nrho = {spearman(M[:, ci], YR):+.3f}', fontsize=10)
    ax.set_xlabel(NAMES[ci], fontsize=9)
    if k == 0:
        ax.set_ylabel('RULER clean10 (higher=better)', fontsize=9)
    ax.grid(alpha=.3)
cb = fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.01); cb.set_label('eff_kvbits')
fig.suptitle('macro13 components vs RULER — no single one separates the archs '
             '(weight bits saturate, KV terms scatter); color = eff_kvbits', fontsize=12)
o2 = os.path.join(HERE, 'macro13_scatter.png'); fig.savefig(o2, dpi=130); plt.close(fig); print('wrote', o2)

# ── Figure 3 : macro13-GP OOF prediction vs actual (both benchmarks) ────────
def oof_gp(X, Y):
    order = np.argsort([r['mem'] for r in MEM])
    idx = np.argsort([MEMv[i] for i in range(n)])
    bands = [list(range(s, min(s + 10, n))) for s in range(0, n - 9, 5)]
    o = np.full(n, np.nan)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    for b in [idx[a:a + 10] for a in range(0, n - 9, 5)]:
        m = np.ones(n, bool); m[b] = False
        k = ConstantKernel(1, (1e-4, 1e2)) * Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-2, 1e4)) + WhiteKernel(1e-3, (1e-9, 1e-1))
        o[b] = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=1).fit(Xs[m], Y[m]).predict(Xs[b])
    return o


MEMv = [fget(r, 'memory') for r in data if fget(r, 'memory') is not None][:n]
MEM = [{'mem': v} for v in MEMv]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
for ax, Y, lab, col in ((axes[0], YR, 'RULER clean10', C_R), (axes[1], YL, 'LongBench-E avg', C_L)):
    o = oof_gp(M, Y)
    cov = ~np.isnan(o)
    sc = ax.scatter(o[cov], Y[cov], s=26, c=KV[cov], cmap='viridis', alpha=.85, edgecolors='none')
    lo, hi = Y[cov].min(), Y[cov].max()
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1.1, alpha=.7)
    rmse = float(np.sqrt(np.mean((o[cov] - Y[cov]) ** 2)))
    ax.set_title(f'{lab}\nmacro13-GP  rho={spearman(o[cov], Y[cov]):+.3f}  RMSE={rmse:.3f}', fontsize=11)
    ax.set_xlabel('macro13-GP predicted (leave-band-out)', fontsize=9)
    ax.set_ylabel(f'{lab} actual', fontsize=9); ax.grid(alpha=.3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02); cb.set_label('eff_kvbits', fontsize=8)
fig.suptitle('macro13 GP: the 13 weak/saturating components COMBINE into a near-perfect '
             'predictor\n(leave-band-out OOF, n=%d)' % n, fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
o3 = os.path.join(HERE, 'macro13_gp_pred.png'); fig.savefig(o3, dpi=130); plt.close(fig); print('wrote', o3)
