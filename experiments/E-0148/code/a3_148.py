import json, sys, numpy as np, torch
TAU = 10.0; BS = 256
def go(fn, planw, tag):
    o = json.load(open(fn)); r = o['rows']; n = len(r); nb = n // BS; nfit = nb // 2
    g = np.array([x['V'] for x in r]); V0 = o['V0']; Vprev = np.concatenate([[V0], g[:-1]]); gt = g - Vprev          # g_t = V_t - V_{t-1}
    gsum = np.array([x['K'] - x['L'] + x['H'] + x['F'] + x['N'] for x in r])
    tel = float(np.max(np.abs(gt - gsum) / np.maximum(np.abs(gt), np.abs(g) * 1e-3 + 1e-12)))
    C = np.array([x['C'] for x in r]); J = np.array([x['J'] for x in r]); s = np.array([x['s'] for x in r]); R = np.array([x['R'] for x in r])
    gb = gt[:nb * BS].reshape(nb, BS); cum = np.cumsum(gb, 1)             # prefix sums inside each block
    G = cum[:, -1]
    fit = slice(0, nfit); test = slice(nfit, nb)
    Glo, Ghi = G[fit].min(), G[fit].max(); plo, phi = cum[fit].min(0), cum[fit].max(0)
    inblk = ((G[test] >= Glo) & (G[test] <= Ghi)); inpre = ((cum[test] >= plo) & (cum[test] <= phi))
    inpre_all = inpre.all(1)
    Cb = C[:nb * BS]; Jb = J[:nb * BS]; sb = s[:nb * BS]
    cov = lambda a: float(((a[nfit * BS:] >= a[:nfit * BS].min()) & (a[nfit * BS:] <= a[:nfit * BS].max())).mean())
    # theorem 3 verdict from the first half
    w = torch.load(planw) if isinstance(planw, str) else planw; w = np.asarray(w, dtype=float); wmin, wmax = w.min(), w.max()
    m = np.repeat(np.arange(nb), BS); p = np.tile(np.arange(BS), nb)
    Bp = V0 + m * Ghi + phi[p] + Cb.max() * 0 + np.maximum(C[:nfit * BS].max(), 0) * 0 + C[:nfit * BS].max()          # upper: block upper bounds + prefix upper + C upper
    Bm = V0 + m * Glo + plo[p] + C[:nfit * BS].min()
    s_lo, s_hi = s[:nfit * BS].min(), s[:nfit * BS].max(); Jlo, Jhi = J[:nfit * BS].min(), J[:nfit * BS].max()
    # note: Bp used m*Ghi + prefix: cum prefix of block m = sum of m full blocks + prefix p (p index 0 == after first write)
    passv = bool(np.all(Bp <= TAU ** 2 * wmin ** 2 * s_lo)); forbid = bool(np.any(Bm > TAU ** 2 * wmax ** 2 * s_hi))
    passJ = bool(np.all(Bp + Jhi <= TAU ** 2 * s_lo)); forbidJ = bool(np.any(Bm + Jlo > TAU ** 2 * s_hi))
    verdict = 'forbid' if forbid else ('pass' if passv else 'undecided'); verdictJ = 'forbid' if forbidJ else ('pass' if passJ else 'undecided')
    obs_blow = bool(R[nfit * BS:nb * BS].max() > TAU); obs_first = bool(R[:nfit * BS].max() > TAU)
    res = dict(tag=tag, bits=o['b'], n=n, blocks=nb, fit_blocks=nfit, test_blocks=nb - nfit, wmin=wmin, wmax=wmax, telescoping_maxrel=tel,
               G_fit=[float(Glo), float(Ghi)], G_test=[float(x) for x in G[test]], share_blocksum_in=float(inblk.mean()), share_blocks_all_prefix_in=float(inpre_all.mean()),
               share_prefix_points_in=float(inpre.mean()), share_C_in=cov(Cb), share_J_in=cov(Jb), share_s_in=cov(sb),
               verdict_first_half=verdict, verdict_with_J=verdictJ, R_max_first=float(R[:nfit * BS].max()), R_max_second=float(R[nfit * BS:nb * BS].max()), R_end=float(R[-1]),
               R_at_block_ends=[float(R[(i + 1) * BS - 1]) for i in range(nb)], blowup_first_half=obs_first, blowup_second_half=obs_blow,
               first_t_R_gt_tau=int(np.argmax(R > TAU)) + 1 if (R > TAU).any() else None, G_blocks=[float(x) for x in G],
               up_total=int(sum(x['up'] for x in r)), dn_total=int(sum(x['dn'] for x in r)), F_pos_share=float(np.mean([x['F'] > 0 for x in r])),
               H_sign_pos_share=float(np.mean([x['H'] > 0 for x in r])), Nmaxrel=float(np.max([abs(x['N']) / max(x['V'], 1e-12) for x in r])),
               identmax=float(np.max([abs(x['ident']) / x['Z2'] for x in r])))
    return res
if __name__ == '__main__':
    SP = sys.argv[1]; out = []
    for b in (2, 3):
        d = torch.load(f'{SP}/cap148_b{b}.pt', weights_only=False)
        out.append(go(f'{SP}/ana148_b{b}.json', d['plan_w'].float().numpy(), f'L22h16_b{b}'))
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    for x in out: print({k: (v if not isinstance(v, list) or len(v) < 3 else ('list', len(v))) for k, v in x.items()})
