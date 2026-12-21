"""E-0186 scoring (frozen with results/prereg.md). Bootstrap paired over histories, 10,000 resamples, numpy default_rng(0), 95 % percentile.
usage: ana186.py RES.jsonl [RES2.jsonl ...] --out score.json     (groups by (model, bits))
Readout per history: KL_arm = mean over the W window steps of KL(EX || arm); dKL(arm) = KL_R0 - KL_arm (rescue).
Gates (per model x bits): PAR every parity-checked history bitwise; FLOOR mean KL_F <= 0.05 mean KL_R0; ENERGY X, R, Xw removed / target
within 5 % and max/min removed across X, R, Xw <= 1.05; DEN dKL_F CI lower > 0.
Verdict SUPPORTED iff all gates pass, rel = mean dKL_X / mean dKL_F >= 0.5 and (X - R) CI lower > 0; NOT_SUPPORTED iff gates pass and not;
INCONCLUSIVE iff a gate fails."""
import json, sys, argparse, collections
import numpy as np
NB = 10000


def boot(v):
    v = np.asarray(v, float); rng = np.random.default_rng(0)
    if len(v) == 0: return dict(m=None, lo=None, hi=None, n=0)
    b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(v)))


def boot_ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); rng = np.random.default_rng(0)
    ix = rng.integers(0, len(a), (NB, len(a))); r = a[ix].mean(1) / b[ix].mean(1)
    return dict(m=float(a.mean() / b.mean()), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)), n=int(len(a)))


def score(rows):
    R = rows[0]['rows']; sk = {k: i for i, k in enumerate(rows[0]['stat_keys'])}; ak = {k: i for i, k in enumerate(rows[0]['expA_keys'])}
    km = {k: np.array([r['kl_mean'][k] for r in rows]) for k in R}
    d = {k: km['R0'] - km[k] for k in R if k not in ('R0', 'EX')}
    out = dict(n=len(rows), iids=[r['iid'] for r in rows], level=dict(R0=boot(km['R0']), F_floor=boot(km['F'])))
    out['dKL'] = {k: boot(v) for k, v in d.items()}
    out['contrast'] = {'X-R': boot(d['X'] - d['R']), 'X-Xw': boot(d['X'] - d['Xw']), 'V-R': boot(d['V'] - d['R']), 'Xa-X': boot(d['Xa'] - d['X'])}
    out['rel_X_F'] = boot_ratio(d['X'], d['F']); out['rel_XmR_F'] = boot_ratio(d['X'] - d['R'], d['F']); out['rel_V_F'] = boot_ratio(d['V'], d['F'])
    # energy + manipulation check (sums over layers and histories)
    S = {k: np.sum([np.array(r['stats'][k]) for r in rows], 0).sum(0) for k in R}
    man = {}
    for k in R:
        s = S[k]
        man[k] = dict(removed_share=s[sk['removed']] / max(s[sk['e2']], 1e-30), removed_over_target=s[sk['removed']] / max(s[sk['target']], 1e-30),
                      read_share_of_removed=s[sk['read_dE']] / max(s[sk['readE']], 1e-30), read_error_reduction=1 - s[sk['read_rem']] / max(s[sk['readE']], 1e-30),
                      shortfall_head_frac=s[sk['shortfall_heads']] / max(s[sk['heads']], 1))
    out['manip'] = man
    U = np.sum([np.array(r['unc']) for r in rows], 0).sum(0); uk = {k: i for i, k in enumerate(rows[0]['unc_keys'])}
    out['uncapped_rank_r'] = {b: dict(removed_share=U[uk[f'rem_{b}u']] / max(U[uk['e2']], 1e-30), read_error_reduction=1 - U[uk[f'readrem_{b}u']] / max(U[uk['readE']], 1e-30))
                              for b in ('X', 'R', 'Xw')}
    rem = [S[k][sk['removed']] for k in ('X', 'R', 'Xw')]
    par = [r['parity']['bitwise'] for r in rows if 'parity' in r]
    gates = dict(PAR=bool(par) and all(par), FLOOR=bool(km['F'].mean() <= 0.05 * km['R0'].mean()),
                 ENERGY=bool(all(abs(man[k]['removed_over_target'] - 1) <= 0.05 for k in ('X', 'R', 'Xw')) and max(rem) / min(rem) <= 1.05),
                 DEN=bool(out['dKL']['F']['lo'] > 0))
    out['gates'] = gates
    ok = all(gates.values())
    sup = out['rel_X_F']['m'] >= 0.5 and out['contrast']['X-R']['lo'] > 0
    out['verdict'] = ('SUPPORTED' if sup else 'NOT_SUPPORTED') if ok else 'INCONCLUSIVE'
    # Exp A (descriptive): per head means over sampled writes, then quantiles over heads
    A = np.sum([np.array(r['expA']) for r in rows], 0)          # [NL, H, keys]
    n = np.maximum(A[..., ak['n']], 1)
    Kr, r_ = rows[0]['Kr'], rows[0]['r']
    per = {k: A[..., ak[k]] / n for k in ('r80', 'r80_noerase', 'ev_r', 'align', 'align_noerase', 'rho_k', 'ovS', 'ovV', 'loga_mean', 'top1')}
    q = lambda x: [float(v) for v in np.quantile(x, [0.1, 0.5, 0.9])]
    out['expA'] = dict(Kr=Kr, r=r_, chance_overlap=r_ / Kr, heads={k: q(v) for k, v in per.items()},
                       r80_frac=q(per['r80'] / Kr), a_mean=q(np.exp(per['loga_mean'])),
                       read_weighted_ev_r=float(((A[..., ak['ev_r']] / n) * (A[..., ak['readE']] / n)).sum() / max((A[..., ak['readE']] / n).sum(), 1e-30)),   # per-head mean ev_r weighted by per-head mean read energy (fixed 12-21: was inflated by the write count)
                       by_layer_r80=[float(x) for x in per['r80'].mean(1)])
    out['time'] = dict(arms_steps_per_s=float(np.mean([r['steps_per_s_arms'] for r in rows])), wall_s=float(np.mean([r['wall'] for r in rows])),
                       prefix_s=float(np.mean([r['time']['prefix'] for r in rows])))
    out['r0_batch_vs_record_maxabs'] = float(max(r['r0_batch_vs_record_maxabs'] for r in rows))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('files', nargs='+'); p.add_argument('--out', required=True); a = p.parse_args()
    G = collections.defaultdict(list); seen = set()
    for f in a.files:
        for l in open(f):
            r = json.loads(l); key = (r['model'], r['bits'], r['iid'])
            if key in seen: continue
            seen.add(key); G[(r['model'], r['bits'])].append(r)
    res = {f'{m}_b{b}': score(sorted(v, key=lambda r: r['idx'])) for (m, b), v in sorted(G.items())}
    json.dump(res, open(a.out, 'w'), indent=1)
    for k, v in res.items():
        print(k, 'n', v['n'], v['verdict'], 'gates', v['gates'], 'rel', {x: round(y, 3) for x, y in v['rel_X_F'].items() if x != 'n'},
              'X-R', {x: round(y, 5) for x, y in v['contrast']['X-R'].items() if x != 'n'}, 'F', round(v['dKL']['F']['m'], 5))


if __name__ == '__main__':
    main()
