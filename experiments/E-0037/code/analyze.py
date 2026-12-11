"""E-0037 analysis: reads the probe's raw npz files (copied into results/raw/) and writes results/summary.json,
results/metrics.json, results/per_unit.jsonl, results/per_layer.csv, figures. CPU only, numpy + matplotlib.
    python3 code/analyze.py   (from experiments/E-0037)"""
import json, os, shutil, sys
import numpy as np
ED = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = f'{ED}/results'; RAW = f'{RES}/raw'
SRCDIR = '/login2-data/leesangjun/SJ/actquant/search/save/rloop'
os.makedirs(RAW, exist_ok=True); os.makedirs(f'{RES}/figures', exist_ok=True)
for f in ('T18_mask_full.npz', 'T18_mask_onecheck.npz'):
    if os.path.exists(f'{SRCDIR}/{f}'): shutil.copy2(f'{SRCDIR}/{f}', f'{RAW}/{f}')
Z = np.load(f'{RAW}/T18_mask_full.npz'); O = np.load(f'{RAW}/T18_mask_onecheck.npz')
err, sig, copy = Z['err'], Z['sig'], Z['copy']          # err[doc, layer, src, kb, p, t]; sig[doc, layer, t]
SRC = list(Z['sources']); KB = list(Z['kbits']); PS = list(Z['p']); W, T, F = SRC.index('window'), SRC.index('transferred'), SRC.index('full')
ND, L = err.shape[:2]; CAL = [int(c) for c in Z['calib_docs']]; EV = [d for d in range(ND) if d not in CAL]
E = err.sum(-1); S = sig.sum(-1)                         # summed over the 64 continuation queries
rel = E / S[:, :, None, None, None]                      # [doc, layer, src, kb, p]
rng = np.random.default_rng(0); NB = 1000

def ratio_layers(num, den, docs, Ex=E):                  # per-layer pooled ratio over docs
    return Ex[docs][:, :, num].sum(0) / Ex[docs][:, :, den].sum(0)   # [layer, kb, p]
def med_ratio(num, den, docs, Ex=E): return np.median(ratio_layers(num, den, docs, Ex), axis=0)   # [kb, p]
ki, pi = KB.index(2), PS.index(64)
prim = float(med_ratio(F, T, EV)[ki, pi])
boot = np.array([med_ratio(F, T, list(rng.choice(EV, len(EV))))[ki, pi] for _ in range(NB)])
# copy / non-copy continuation queries (bigram (t-1, t) already in the prompt)
Ec = (err * copy[:, None, None, None, None, :]).sum(-1); En = (err * ~copy[:, None, None, None, None, :]).sum(-1)
copy_ratio = float(med_ratio(F, T, EV, Ec)[ki, pi]); noncopy_ratio = float(med_ratio(F, T, EV, En)[ki, pi])

# frozen choice under the common per-layer byte cap (bytes of the 3-bit, depth-0 option)
B = Z['bytes']; cap = float(Z['cap']); feas = B <= cap + 1e-9
def choose(s):
    c = E[CAL][:, :, s].sum(0) / S[CAL].sum(0)[:, None, None]       # [layer, kb, p] calibration error ratio
    c = np.where(feas[None], c, np.inf); return [np.unravel_index(np.argmin(c[l]), c[l].shape) for l in range(L)]
CH = {s: choose(i) for s, i in zip(SRC, (W, T, F))}
def score(s, docs):                                      # summed relative error over layers, docs pooled
    i = SRC.index(s); return sum(rel[docs, l, i, b, p].sum() for l, (b, p) in enumerate(CH[s]))
def gain(a, b_, docs): return 1 - score(a, docs) / score(b_, docs)
sg = float(gain('transferred', 'full', EV)); sg_boot = np.array([gain('transferred', 'full', list(rng.choice(EV, len(EV)))) for _ in range(NB)])
n_switch = int(sum(CH['transferred'][l] != CH['full'][l] for l in range(L)))
def opt(c): return f'k{KB[c[0]]}p{PS[c[1]]}'

# per-document units (eval docs)
pu = []
for d in EV:
    r = np.median(E[d, :, F, ki, pi] / E[d, :, T, ki, pi])
    g = 1 - score('transferred', [d]) / score('full', [d])
    pu += [{'metric': 'transfer_vs_full_ratio_cont', 'group': 'p64_k2', 'unit': f'doc-{d}', 'value': float(r)},
           {'metric': 'switch_gain', 'group': 'transfer_vs_full_cap', 'unit': f'doc-{d}', 'value': float(g)}]
open(f'{RES}/per_unit.jsonl', 'w').write(''.join(json.dumps(x) + '\n' for x in pu))
json.dump({'transfer_vs_full_ratio_cont': {'p64_k2': [prim]}, 'switch_gain': {'transfer_vs_full_cap': [sg]}}, open(f'{RES}/metrics.json', 'w'), indent=1)

sec = {f'{n}_k{b}_p{p}': float(med_ratio(x, y, EV)[KB.index(b), PS.index(p)]) for n, x, y in
       (('full_over_transferred', F, T), ('window_over_transferred', W, T), ('window_over_full', W, F)) for b in KB for p in PS}
san = dict(sanity_a_pass=bool(Z['sanity_pass']), sanity_a_max_rel=float(Z['sanity_fp_p0_rel'].max()),
           planted_pass=bool(Z['planted_pass']), planted_best=Z['planted_best'].tolist(), planted_scorer=Z['planted_probe'].tolist(),
           planted_repo=Z['planted_repo'].tolist(), planted_keyonly=Z['planted_keyonly'].tolist(),
           transfer_self_fallback_full=bool(Z['transfer_self_fallback']))
par = {k: O[k].tolist() for k in O.files if k.startswith('parity')}
summ = dict(n_doc=ND, calib_docs=CAL, eval_docs=EV, n_layers=L, n_boot=NB,
            transfer_vs_full_ratio_cont_p64_k2=prim, ratio_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            switch_gain=sg, switch_gain_ci95=[float(np.percentile(sg_boot, 2.5)), float(np.percentile(sg_boot, 97.5))],
            n_layers_switched_transfer_vs_full=n_switch, gain_window_vs_full=float(gain('window', 'full', EV)), gain_transferred_vs_window=float(gain('transferred', 'window', EV)),
            copy_ratio_p64_k2=copy_ratio, noncopy_ratio_p64_k2=noncopy_ratio, copy_fraction=float(copy[EV].mean()),
            cap_bytes=cap, bytes_kb_p=B.tolist(), choices={s: [opt(c) for c in CH[s]] for s in SRC},
            jaccard_pruned_median={pair: [float(np.median(Z['jaccard_prune'][EV][:, :, j, k])) for k in range(len(PS))] for j, pair in enumerate(['window-transferred', 'window-full', 'transferred-full'])},
            secondary_ratios=sec, sanity=san, parity_onecheck=par)
json.dump(summ, open(f'{RES}/summary.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
with open(f'{RES}/per_layer.csv', 'w') as f:
    f.write('layer,kbits,p,full_over_transferred,window_over_transferred,window_over_full,rel_err_full_eval,rel_err_transferred_eval\n')
    for b in KB:
        for p in PS:
            bi, pj = KB.index(b), PS.index(p)
            a1, a2, a3 = ratio_layers(F, T, EV)[:, bi, pj], ratio_layers(W, T, EV)[:, bi, pj], ratio_layers(W, F, EV)[:, bi, pj]
            for l in range(L):
                f.write(f'{l},{b},{p},{a1[l]:.6f},{a2[l]:.6f},{a3[l]:.6f},{E[EV, l, F, bi, pj].sum() / S[EV, l].sum():.6e},{E[EV, l, T, bi, pj].sum() / S[EV, l].sum():.6e}\n')

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(ratio_layers(F, T, EV)[:, ki, pi], 'o-', label='full-prompt / transferred'); ax.plot(ratio_layers(W, T, EV)[:, ki, pi], 's-', alpha=.6, label='last-32 window / transferred')
for y, c in ((1.08, 'g'), (1.03, 'r'), (1.0, 'k')): ax.axhline(y, ls='--', c=c, lw=.8)
ax.set_xlabel('layer'); ax.set_ylabel('error ratio (>1: transferred better)'); ax.set_title('2-bit keys, prune 64: continuation-query error ratio, docs 8-15'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f'{RES}/figures/ratio_by_layer.png', dpi=110); plt.close(fig)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for bi, b in enumerate(KB):
    for n, x, y in (('full/transferred', F, T), ('window/transferred', W, T), ('window/full', W, F)):
        axs[bi].plot(PS, med_ratio(x, y, EV)[bi], 'o-', label=n)
    axs[bi].axhline(1, c='k', lw=.6); axs[bi].set_title(f'{b}-bit keys'); axs[bi].set_xlabel('pruned channels p (of 128)')
axs[0].set_ylabel('median over 36 layers of error ratio'); axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{RES}/figures/ratio_by_depth.png', dpi=110); plt.close(fig)
open(f'{RES}/figures.yaml', 'w').write(f"""- file: figures/ratio_by_layer.png
  title: Full-prompt mask error over transferred mask error, per layer (2-bit keys, prune 64)
  caption: Pooled over the 8 evaluation documents (8-15), 64 continuation queries each; one run (deterministic, no seeds). Dashed lines at 1.08 (win) and 1.03 (kill) thresholds.
  how_to_read: Points above 1 mean the transferred-moment mask gives lower post-o_proj error than the document's own full-prompt mask in that layer; the preregistered statistic is the median of the circles.
  claim: C-0124
- file: figures/ratio_by_depth.png
  title: Median-over-layers error ratios between mask sources, by key bits and prune depth
  caption: Evaluation documents 8-15; ratios above 1 mean the second-named source has lower error.
  how_to_read: Compare the full/transferred curve with 1.0 across bit widths and depths; window/full shows how much the last-32-query ThinK mask loses against using all prompt queries.
  claim: C-0124
""")
print(json.dumps({k: summ[k] for k in ('transfer_vs_full_ratio_cont_p64_k2', 'ratio_ci95', 'switch_gain', 'switch_gain_ci95', 'n_layers_switched_transfer_vs_full', 'copy_ratio_p64_k2', 'noncopy_ratio_p64_k2')}, indent=1))
print(json.dumps(san), json.dumps(par))
