"""Baseline single-stage joint NAS vs 2nd-stage joint search: measured strided-JSD
difference. Both archives carry REAL measured joint JSD (hqq, kivi+think, sink8,
stride128/pp512, wikitext2) with objectives (loss, wbits, eff_kvbits) — an
apples-to-apples front comparison. The stored per-run HV is NOT comparable (each
uses its own DOE-time reference point + a different achievable extent), so this
compares the actual attainment fronts:
  * on the (wbits, eff_kvbits) bit-budget plane, and
  * on the post_search MEMORY-budget axis per n_token (the real deployment cost,
    recomputed per arch with the utils.func.compute_memory formula).

Convention: an arch's best-achievable JSD at a budget = min JSD over all archs
INSIDE that budget (attainment lower-envelope). Δ = baseline_min − second_min > 0
means the 2nd-stage search is better (lower JSD) at that budget.

Outputs (into this dir):
  baseline_vs_second_bits.png          2x2: eff_kvbits/wbits envelopes + diff heatmap + per-budget bars
  baseline_vs_second_memory.png        2x2 (one per n_token): JSD-vs-memory envelopes + deploy budget band
  baseline_vs_second_memory_delta.png  absolute + relative JSD gap over the deploy memory ranges
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
BASE   = os.path.join(ROOT, 'save/baseline_search/2607101622_Llama-3.1-8B-Instruct_baseline_joint_hqq_kivi_think_sk8_rbf_nsga3p12_w234kv234_gs3264128x2_128_doe1000_it500n50p200_st128_pp512_subset_ae_s0/iter_500.stats')
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
THINK_RESIDUAL = 32; W_GS = 128; RES_LEN = 128; SINK = 8; HEAD = int(CFG['head_dim'])
NTOKENS = [16384, 32768, 65536, 131072]
# post_search.sh (iter/) deployment memory budgets per n_token: linspace(MIN,MAX,12), THRESHOLD=0.005
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUDGETS = {16384: _lin(4969209856, 6141255680), 32768: _lin(5170536448, 6644572160),
           65536: _lin(5573189632, 7651205120), 131072: _lin(6378496000, 9664471040)}
TH = 0.005
C_SEC, C_BASE = 'tab:blue', 'tab:red'
L_SEC, L_BASE = '2-stage (second_search)', 'baseline (single-stage joint)'

# ---- memory: fast linear model memory(T)=W+FPC+SLOPE*(T-136), validated |Δ|=0 vs compute_memory ----
def _weight_mem(arch):
    wm = 0
    for lin in CFG['linear']:
        out_dim, in_dim = map(int, CFG['linear_shape'][lin])
        for bits in arch['q']['w'][lin]:
            wm += out_dim*in_dim*bits//8
            if bits < 16: wm += (in_dim//W_GS)*out_dim*4
    wm += int(CFG['vocab_size'])*int(CFG['hidden_size'])*4
    wm += int(CFG['n_norm'])*int(CFG['hidden_size'])*2
    wm += int(CFG['max_position_embeddings'])*HEAD*2
    return wm

def _fpc_slope(arch):
    """cache(T)=FPC+SLOPE*(T-136) for T>=136 (sink8,res128,think32 breakpoints)."""
    FPC = 0.0; SLOPE = 0.0; p = arch.get('p', {})
    for tgt in ['k', 'v']:
        kv_dim = int(CFG['linear_shape'][CFG[f'{tgt}_linear']][0]); nh = kv_dim//HEAD
        pl = p.get(tgt, [0]*len(arch['q'][tgt]))
        for (bits, gs), pr in zip(arch['q'][tgt], pl):
            full = nh*HEAD; pru = nh*(HEAD-pr)
            def qm(dim):
                m = dim*bits/8
                if bits < 16: m += (dim/gs)*4
                return m
            if pr > 0: FPC += 40*full*2 + 96*pru*2; SLOPE += qm(pru)
            else:      FPC += 136*full*2;           SLOPE += qm(full)
    return FPC, SLOPE

def load(path):
    arc = json.load(open(path))['archive']
    archs = [x[0] for x in arc]
    J  = np.array([x[1] for x in arc], float)
    WB = np.array([x[2] for x in arc], float)
    EK = np.array([x[3] for x in arc], float)
    W  = np.array([_weight_mem(a) for a in archs], float)
    FS = np.array([_fpc_slope(a) for a in archs], float)
    return dict(J=J, WB=WB, EK=EK, W=W, FPC=FS[:, 0], SLOPE=FS[:, 1], n=len(arc))

S = load(SECOND); B = load(BASE)
def mem(d, T): return d['W'] + d['FPC'] + d['SLOPE']*(T-136)
print(f"loaded: second={S['n']} archs, baseline={B['n']} archs")

def attain_le(x, y, grid):
    """min y over points with x <= g, for each g in grid (attainment envelope)."""
    order = np.argsort(x); xs = x[order]; ys = np.minimum.accumulate(y[order])
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(xs, g, side='right') - 1
        if k >= 0: out[i] = ys[k]
    return out

def attain2d(d, wg, kg):
    """min JSD over archs with wbits<=W and eff_kvbits<=K on the (wg,kg) grid."""
    out = np.full((len(kg), len(wg)), np.nan)
    for iw, W_ in enumerate(wg):
        wm = d['WB'] <= W_ + 0.02
        for ik, K_ in enumerate(kg):
            m = wm & (d['EK'] <= K_ + 0.02)
            if m.any(): out[ik, iw] = d['J'][m].min()
    return out

# ================= Figure 1: bit-budget plane =================
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# (A) KV-budget attainment envelope at a fixed weight slice (wbits ~ 4)
er = np.linspace(1.2, 3.8, 40)
for d, c, lab in [(S, C_SEC, L_SEC), (B, C_BASE, L_BASE)]:
    sl = d['WB'] >= 3.9
    ax[0, 0].scatter(d['EK'][sl], d['J'][sl], s=8, alpha=.20, color=c)
    ax[0, 0].plot(er, attain_le(d['EK'][sl], d['J'][sl], er), '-', color=c, lw=2.4, label=lab)
ax[0, 0].set_xlabel('eff_kvbits (KV budget)'); ax[0, 0].set_ylabel('measured strided JSD')
ax[0, 0].set_title('(A) wbits >= 3.9 slice: best JSD vs KV budget'); ax[0, 0].set_yscale('log')
ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)

# (B) weight-budget attainment envelope at a fixed KV slice (eff_kvbits ~ 3.5)
wr = np.linspace(2.3, 4.2, 40)
for d, c, lab in [(S, C_SEC, L_SEC), (B, C_BASE, L_BASE)]:
    sl = d['EK'] >= 3.4
    ax[0, 1].scatter(d['WB'][sl], d['J'][sl], s=8, alpha=.20, color=c)
    ax[0, 1].plot(wr, attain_le(d['WB'][sl], d['J'][sl], wr), '-', color=c, lw=2.4, label=lab)
ax[0, 1].set_xlabel('wbits (weight budget)'); ax[0, 1].set_ylabel('measured strided JSD')
ax[0, 1].set_title('(B) eff_kvbits >= 3.4 slice: best JSD vs weight budget'); ax[0, 1].set_yscale('log')
ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

# (C) difference heatmap over the (wbits, eff_kvbits) budget plane
wg = np.linspace(2.5, 4.15, 26); kg = np.linspace(1.2, 3.8, 30)
aS = attain2d(S, wg, kg); aB = attain2d(B, wg, kg)
diff = aB - aS                       # >0 = second better
im = ax[1, 0].pcolormesh(wg, kg, diff, shading='auto', cmap='inferno')
ax[1, 0].set_title('(C) JSD reduction of 2-stage over baseline\nΔ = baseline_min − second_min  (>0 ⇒ second better)')
ax[1, 0].set_xlabel('wbits budget'); ax[1, 0].set_ylabel('eff_kvbits budget')
fig.colorbar(im, ax=ax[1, 0], label='JSD reduction')

# (D) per-(w,kv) budget bars: baseline_min vs second_min
targets = [(w, kv) for w in (2.75, 3.0, 3.5, 4.0) for kv in (1.5, 2.25, 3.0)]
labs, smin, bmin = [], [], []
for w, kv in targets:
    ms = (S['WB'] <= w+0.02) & (S['EK'] <= kv+0.02)
    mb = (B['WB'] <= w+0.02) & (B['EK'] <= kv+0.02)
    if ms.any() and mb.any():
        labs.append(f'({w:.2f},{kv:.2f})'); smin.append(S['J'][ms].min()); bmin.append(B['J'][mb].min())
xp = np.arange(len(labs))
ax[1, 1].bar(xp-0.2, bmin, 0.4, color=C_BASE, label=L_BASE+' min')
ax[1, 1].bar(xp+0.2, smin, 0.4, color=C_SEC,  label=L_SEC+' min')
for i, (b, s) in enumerate(zip(bmin, smin)):
    ax[1, 1].text(i, max(b, s)+0.006, f'{100*(b-s)/b:.0f}%', ha='center', fontsize=8, color='k')
ax[1, 1].set_xticks(xp); ax[1, 1].set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
ax[1, 1].set_ylabel('min measured strided JSD')
ax[1, 1].set_title('(D) per (wbits,eff_kvbits) budget: min JSD (% = second improvement)')
ax[1, 1].legend(); ax[1, 1].grid(alpha=.3, axis='y')

fig.suptitle('Strided JSD: baseline single-stage joint NAS vs 2-stage joint search '
             '(Llama-3.1-8B-Instruct, real measured joint JSD, common protocol)', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.98])
o1 = os.path.join(HERE, 'baseline_vs_second_bits.png'); fig.savefig(o1, dpi=130); print('wrote', o1)

# ================= Figure 2: JSD vs memory per n_token =================
fig2, axes = plt.subplots(2, 2, figsize=(15, 11)); axes = axes.ravel()
for axm, T in zip(axes, NTOKENS):
    mS = mem(S, T); mB = mem(B, T)
    lo, hi = min(BUDGETS[T])/1e9, max(BUDGETS[T])/1e9
    grid = np.linspace(lo*1e9, hi*1e9, 80)
    axm.scatter(mS/1e9, S['J'], s=6, alpha=.12, color=C_SEC)
    axm.scatter(mB/1e9, B['J'], s=6, alpha=.10, color=C_BASE)
    axm.plot(grid/1e9, attain_le(mS, S['J'], grid), '-', color=C_SEC,  lw=2.4, label=L_SEC+' — best JSD')
    axm.plot(grid/1e9, attain_le(mB, B['J'], grid), '-', color=C_BASE, lw=2.4, label=L_BASE+' — best JSD')
    # the actual deployment budget picks (±0.5% band min-JSD), star markers
    for V in BUDGETS[T]:
        band = lambda m, j: (j[(m >= V*(1-TH)) & (m <= V*(1+TH))])
        sj = band(mS, S['J']); bj = band(mB, B['J'])
        if len(sj): axm.scatter(V/1e9, sj.min(), marker='*', s=90, color=C_SEC,  edgecolor='k', lw=.4, zorder=5)
        if len(bj): axm.scatter(V/1e9, bj.min(), marker='*', s=90, color=C_BASE, edgecolor='k', lw=.4, zorder=5)
    axm.axvspan(lo, hi, color='green', alpha=.05)
    axm.set_title(f'n_token = {T}  (deploy memory {lo:.2f}–{hi:.2f} GB)')
    axm.set_xlabel('total memory (GB)'); axm.set_ylabel('measured strided JSD')
    axm.set_yscale('log'); axm.set_xlim(lo-0.15, hi+0.15); axm.set_ylim(0.015, 0.5); axm.grid(alpha=.3)
    if T == NTOKENS[0]: axm.legend(fontsize=8, loc='upper right')
fig2.suptitle('Strided JSD vs post_search memory budget: baseline vs 2-stage joint search '
              '(★ = ±0.5%-band deployment pick per budget)', fontsize=13)
fig2.tight_layout(rect=[0, 0, 1, 0.98])
o2 = os.path.join(HERE, 'baseline_vs_second_memory.png'); fig2.savefig(o2, dpi=130); print('wrote', o2)

# ================= Figure 3: gap curves over memory =================
fig3, (axg, axr) = plt.subplots(1, 2, figsize=(15, 5.5))
print('\n=== best-achievable strided JSD over each n_token deploy memory range ===')
print(' n_token | second med | baseline med | median gap | max gap | median rel%')
for T, col in zip(NTOKENS, ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']):
    mS = mem(S, T); mB = mem(B, T)
    lo, hi = min(BUDGETS[T]), max(BUDGETS[T]); grid = np.linspace(lo, hi, 80)
    eS = attain_le(mS, S['J'], grid); eB = attain_le(mB, B['J'], grid)
    gap = eB - eS; rel = 100*gap/np.maximum(eB, 1e-6)
    axg.plot(grid/1e9, gap, '-', color=col, lw=2, label=f'n_token={T}')
    axr.plot(grid/1e9, rel, '-', color=col, lw=2, label=f'n_token={T}')
    m = ~np.isnan(gap)
    print(f'  {T:6d} | {np.nanmedian(eS):.4f}     | {np.nanmedian(eB):.4f}       | '
          f'{np.nanmedian(gap):+.4f}    | {np.nanmax(gap[m]):+.4f} | {np.nanmedian(rel[m]):+.1f}%')
for a in (axg, axr):
    a.axhline(0, color='k', lw=.8); a.set_xlabel('total memory (GB)'); a.legend(fontsize=9); a.grid(alpha=.3)
axg.set_ylabel('strided JSD gap (baseline − second)')
axg.set_title('Absolute strided-JSD advantage of 2-stage over baseline\n(>0 = second better at that memory budget)')
axr.set_ylabel('relative gap (%)'); axr.set_title('Relative advantage (%)')
fig3.suptitle('How much does strided JSD differ (baseline vs 2-stage) over the post_search memory ranges?', fontsize=12)
fig3.tight_layout(rect=[0, 0, 1, 0.95])
o3 = os.path.join(HERE, 'baseline_vs_second_memory_delta.png'); fig3.savefig(o3, dpi=130); print('wrote', o3)
