"""E-0128 p57 analysis (login node, numpy only). usage (cwd E-0128): python3 code/ana_p57.py <calib157.npz> <calib152.npz> <out.json>
Input cost [24 layers, 64 snapshots, 32 heads, 5 widths (2,3,4,6,8), V=1+K, 2 (0=cw (G e)^2 summed per coordinate, 1=dir (sum G e)^2)]; channel V=0 = true labels.
Variants (all divided by 2 like Eq. 8, mean over snapshots):
  a  = true-label cw (Eq. 8 recomputed)      c = true-label dir
  b1 = pseudo-label cw (mean over draws)     b2 = pseudo-label dir (mean over draws)  -> per head, then summed over 96 groups of 8 heads (calib128 rank)."""
import sys, json
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E
Z = np.load(sys.argv[1]); R = np.load(sys.argv[2])
C = Z['cost']; seq = Z['seq']; W = [int(x) for x in Z['widths']]; NS = int(Z['n_seq']); L = int(Z['L'])
nl, ns, H, nw, V, _ = C.shape; assert (nl, H) == (24, 32) and V >= 5, C.shape
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(nl * H, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
rng = np.random.default_rng(0)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def variants(wt):
    """wt [24, 64] snapshot weights (bootstrap multiplicities); -> dict of [768, nw] head costs."""
    w = wt / wt.sum(1, keepdims=True)
    m = lambda x: np.einsum('ls,lshw->lhw', w, x).reshape(nl * H, nw) / 2
    return dict(a=m(C[:, :, :, :, 0, 0]), c=m(C[:, :, :, :, 0, 1]), b1=m(C[:, :, :, :, 1:, 0].mean(4)), b2=m(C[:, :, :, :, 1:, 1].mean(4)))


def grp(x):
    g = np.zeros((96, x.shape[1])); np.add.at(g, gid, x); return g


base = variants(np.ones((nl, ns)))
G = {k: grp(v) for k, v in base.items()}
res = dict(shape=list(C.shape), widths=W, draws=V - 1)
# bootstrap over traces (sequences): snapshot weight = multiplicity of its sequence
B = 200; boots = []
for _ in range(B):
    mult = np.bincount(rng.integers(0, NS, NS), minlength=NS).astype(float); wt = mult[seq]
    if (wt.sum(1) == 0).any(): continue
    boots.append({k: grp(v) for k, v in variants(wt).items()})
pairs = [('a', 'b1'), ('a', 'b2'), ('b1', 'b2'), ('a', 'c'), ('c', 'b2')]
res['spearman'] = {}
for wi, b in enumerate(W):
    d = {}
    for x, y in pairs:
        s = spearman(G[x][:, wi], G[y][:, wi]); bs = [spearman(bt[x][:, wi], bt[y][:, wi]) for bt in boots]
        d[f'{x}~{y}'] = dict(rho=s, se=float(np.std(bs)))
    res['spearman'][b] = d
# ratio (b)/(a) per group
res['ratio'] = {}
for wi, b in enumerate(W):
    d = {}
    for k in ('b1', 'b2', 'c'):
        r = G[k][:, wi] / G['a'][:, wi]; q = np.percentile(r, [25, 50, 75])
        d[k] = dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]), min=float(r.min()), max=float(r.max()), iqr_over_median=float((q[2] - q[0]) / q[1]),
                    rho_ratio_vs_a=spearman(r, G['a'][:, wi]), sum_ratio=float(G[k][:, wi].sum() / G['a'][:, wi].sum()))
    res['ratio'][b] = d
meds = {k: [res['ratio'][b][k]['median'] for b in W] for k in ('b1', 'b2', 'c')}
res['ratio_across_widths'] = {k: dict(medians=v, spread=float(max(v) / min(v))) for k, v in meds.items()}
# draw-to-draw consistency of b2 (per-draw group sums) -> label noise
dd = []
for dr in range(1, V):
    m = np.einsum('ls,lshw->lhw', np.ones((nl, ns)) / ns, C[:, :, :, :, dr, 1]).reshape(nl * H, nw) / 2; dd.append(grp(m))
res['draw_rho_b2'] = {b: float(np.mean([spearman(dd[i][:, wi], dd[j][:, wi]) for i in range(len(dd)) for j in range(i)])) for wi, b in enumerate(W)}
# check against calib152 (columns 2,3,4,6,8,16,32): head-level ratio of the recomputed Eq. 8 to the stored one
W7 = [int(x) for x in R['widths']]; c152 = R['cost']; chk = {}
for wi, b in enumerate(W):
    s = c152[:, W7.index(b)]; r = base['a'][:, wi] / s
    chk[b] = dict(median_ratio=float(np.median(r)), q05=float(np.percentile(r, 5)), q95=float(np.percentile(r, 95)), rho_head=spearman(base['a'][:, wi], s))
res['vs_calib152'] = chk
# normalisation: Eq. 8 = mean over snapshots of 1/2 (G.e)^2, G = d(sum CE over L-1 tokens)/dS  ->  nats of the SEQUENCE loss per one store error
# of that size; one store per token per head over N = L-1 tokens: sum_t cost_t / N = mean over snapshots (h = 1, n_S snapshots averaged, no extra factor).
a_tot = base['a'].sum(0); b2_tot = base['b2'].sum(0); c_tot = base['c'].sum(0)
res['norm'] = dict(sum_over_768_heads_nats_per_token={k: {b: float(v[wi]) for wi, b in enumerate(W)} for k, v in (('a', a_tot), ('b1', base['b1'].sum(0)), ('b2', b2_tot), ('c', c_tot))},
                   ratio_b2_over_a_total={b: float(b2_tot[wi] / a_tot[wi]) for wi, b in enumerate(W)}, tokens_per_seq=L - 1, snapshots_per_layer=ns)
ALPHA = 4.6e-4
# JSD ~ KL/4 for a small perturbation (JSD with the mid-point mixture, nats) and Eq. 8 already contains the 1/2 -> ideal alpha on Eq. 8 = 1/4, on (G.e)^2 = 1/8
res['alpha'] = dict(alpha_fit=ALPHA, ideal_on_dir_square=1 / 8, ideal_on_eq8=1 / 4, gap_vs_eighth=(1 / 8) / ALPHA)
for wi, b in enumerate(W):
    r = float(b2_tot[wi] / a_tot[wi])
    res['alpha'][f'w{b}'] = dict(r_b2_over_a=r, ideal_alpha_on_eq8_with_fisher=r / 4, gap_left=(r / 4) / ALPHA, gap_left_if_eighth=(r / 8) / ALPHA)
json.dump(res, open(sys.argv[3], 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('spearman', 'ratio_across_widths', 'draw_rho_b2', 'vs_calib152')}, indent=1))
print(json.dumps(res['norm']['ratio_b2_over_a_total'])); print(json.dumps({k: v for k, v in res['alpha'].items() if k.startswith('w') or k.startswith('g')}))
