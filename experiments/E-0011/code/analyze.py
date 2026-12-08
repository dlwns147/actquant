"""E-0011 analysis (CPU). Reads results/raw/*.npz written by tests/rloop/e0011_proj.py, writes results/summary.json,
results/per_prompt.csv, results/metrics.json, results/figures/*.png, results/figures.yaml.
Energies: delta = h_arm - h_fp16 (final post-RMSNorm hidden state at the decision position, float32);
Q = orthonormal basis of span{W_gold - W_c : c in FP16 top-5 non-gold competitors} (QR, rank by tolerance);
proj = ||Q^T delta||^2, total = ||delta||^2, orth = total - proj. Averaged over orders within a base prompt, then over prompts."""
import glob, json, os, sys
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
RAW = os.path.join(R, 'raw'); E12 = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(0); BUD = ['4.548', '5.155', '5.357', '5.762']; TGT = ['5.155', '5.762']
ref = np.load(f'{RAW}/fp16.npz'); N = ref['H'].shape[0]; d = ref['H'].shape[2]
U = ref['WROWS'][:, :, :1] - ref['WROWS'][:, :, 1:]                 # [N,4,5,d]
Q = np.zeros((N, 4, d, 5)); RANK = np.zeros((N, 4), int)
for n in range(N):
    for k in range(4):
        q, r = np.linalg.qr(U[n, k].T.astype(np.float64)); dg = np.abs(np.diag(r)); keep = dg > 1e-6 * dg.max()
        RANK[n, k] = keep.sum(); Q[n, k, :, :keep.sum()] = q[:, keep]
def energies(D):
    D = D.astype(np.float64); p = (np.einsum('nkdr,nkd->nkr', Q, D) ** 2).sum(-1); t = (D ** 2).sum(-1); return p, t - p, t
# ---- known-answer fixtures ----
KA = {}
p, o, t = energies(ref['REP'][:, None].repeat(4, 1) - ref['H'][:, :1].repeat(4, 1)); KA['fp16_self_total_energy_max'] = float(t.max())
z = rng.standard_normal((N, 4, 5)); planted = np.einsum('nkdr,nkr->nkd', Q, z); p, o, t = energies(planted)
KA['planted_inspan_proj_fraction_min'] = float((p / t).min())
iso = rng.standard_normal((N, 4, d)); p, o, t = energies(iso)
KA['isotropic_mean_proj_fraction'] = float((p / t).mean()); KA['isotropic_expected_rank_over_d'] = float(RANK.mean() / d)
KA['isotropic_se'] = float((p / t).std() / np.sqrt(p.size)); KA['rank_min'] = int(RANK.min()); KA['rank_mean'] = float(RANK.mean())
KA['passed'] = bool(KA['fp16_self_total_energy_max'] == 0 and KA['planted_inspan_proj_fraction_min'] > 1 - 1e-9
                    and abs(KA['isotropic_mean_proj_fraction'] - KA['isotropic_expected_rank_over_d']) < 4 * KA['isotropic_se'])
print('known answers', KA)
fam = ref['fam']; seed = ref['seed']; GOLD = ref['GOLD']
def boot(x, B=10000):
    x = np.asarray(x, float); i = rng.integers(0, len(x), (B, len(x))); m = x[i].mean(1); return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]
S = dict(known_answers=KA, n_prompts=int(N), orders=4, budgets={}); rows = []
PANELS = {'main_201x4': (np.arange(N), [0, 1, 2, 3]), 'pilot_32x2': (np.arange(32), [0, 1])}
E = {}
for arm in ['knap', 's0le']:
    for b in BUD:
        f = f'{RAW}/{arm}_{b}.npz'
        if not os.path.exists(f): continue
        z_ = np.load(f); assert (z_['sha'] == ref['sha']).all()
        p, o, t = energies(z_['H'] - ref['H']); acc = (z_['PRED'] == GOLD[:, None]).astype(float)
        E[(arm, b)] = dict(p=p, o=o, t=t, acc=acc, rel=float(z_['REL'].max()), pred=z_['PRED'])
S['hook_rel_err_max_fp16_reference'] = float(ref['REL'].max())
S['fp16_accuracy'] = float((ref['PRED'] == GOLD[:, None]).mean())
for b in BUD:
    if ('knap', b) not in E or ('s0le', b) not in E: continue
    S['budgets'][b] = {}
    for pn, (ix, ok) in PANELS.items():
        out = {}
        for arm in ['knap', 's0le']:
            e = E[(arm, b)]; out[arm] = {q: float(e[q][ix][:, ok].mean(1).mean()) for q in 'pot'} | dict(acc=float(e['acc'][ix][:, ok].mean()), proj_frac=float((e['p'][ix][:, ok].mean(1) / e['t'][ix][:, ok].mean(1)).mean()))
            out[arm]['by_family'] = {f_: {q: float(e[q][ix][:, ok].mean(1)[fam[ix] == f_].mean()) for q in 'pot'} | dict(acc=float(e['acc'][ix][:, ok][fam[ix] == f_].mean())) for f_ in ['cls', 'kv']}
        for q in 'pot':
            dd = E[('knap', b)][q][ix][:, ok].mean(1) - E[('s0le', b)][q][ix][:, ok].mean(1)
            out[f'diff_{q}_knap_minus_s0le'] = dict(mean=float(dd.mean()), ci95=boot(dd), frac_prompts_knap_lower=float((dd < 0).mean()))
        out['predicted_separation'] = bool(out['knap']['p'] < out['s0le']['p'] and out['knap']['o'] > out['s0le']['o'])
        out['projected_ranks_like_total'] = bool((out['knap']['p'] < out['s0le']['p']) == (out['knap']['t'] < out['s0le']['t']))
        S['budgets'][b][pn] = out
    for n in range(N):
        rows.append([b, int(seed[n]), int(ref['j'][n]), fam[n]] + [float(E[(a_, b)][q][n].mean()) for a_ in ['knap', 's0le'] for q in 'pot'] + [float(E[(a_, b)]['acc'][n].mean()) for a_ in ['knap', 's0le']])
    S['budgets'][b]['hook_rel_err_max_compressed_arms'] = max(E[('knap', b)]['rel'], E[('s0le', b)]['rel'])
S['hook_rel_err_max_all_arms'] = max([S['hook_rel_err_max_fp16_reference']] + [S['budgets'][b]['hook_rel_err_max_compressed_arms'] for b in S['budgets']])
done = all(b in S['budgets'] for b in TGT)
val = sum(S['budgets'][b]['main_201x4']['predicted_separation'] for b in TGT) if done else None
S['primary'] = dict(metric='target_budgets_with_lower_projected_and_higher_orthogonal_energy', value=val,
                    per_generator_seed=[int(sum(((E[('knap', b)]['p'][seed == s].mean() < E[('s0le', b)]['p'][seed == s].mean()) and (E[('knap', b)]['o'][seed == s].mean() > E[('s0le', b)]['o'][seed == s].mean())) for b in TGT)) for s in (0, 1, 2)] if done else None,
                    pilot_value=sum(S['budgets'][b]['pilot_32x2']['predicted_separation'] for b in TGT) if done else None)
# ---- discordance join with E-0012 (shuffle agreement); audit fix 1: archived inputs, unique keys, gold/flag reconciliation ----
S['discordance'] = 'E-0012 outputs not available'
def discord(PR, b):
    """PR[arm] = int array [N,4] of predicted ids for orders 0-3. Agreement = fraction of the 6 order pairs with equal
    predictions; correctness = fraction of the 4 orders whose prediction equals the FP16-manifest gold id."""
    res = []
    for n in range(N):
        ag = {a_: np.mean([PR[a_][n, i] == PR[a_][n, k] for i in range(4) for k in range(i + 1, 4)]) for a_ in PR}
        co = {a_: float((PR[a_][n] == GOLD[n]).mean()) for a_ in PR}
        gp = E[('knap', b)]['p'][n].mean() - E[('s0le', b)]['p'][n].mean(); ga = ag['knap'] - ag['s0le']
        if gp == 0 or ga == 0: res.append(('tie', 0.0)); continue
        fav_p = 'knap' if gp < 0 else 's0le'; fav_a = 'knap' if ga > 0 else 's0le'
        res.append(('disc', co[fav_p] - co[fav_a]) if fav_p != fav_a else ('conc', 0.0))
    dv = [x for k_, x in res if k_ == 'disc']
    return dict(n_discordant=len(dv), n_ties=sum(k_ == 'tie' for k_, _ in res), n_concordant=sum(k_ == 'conc' for k_, _ in res),
                mean_correct_proj_favored_minus_stability_favored=float(np.mean(dv)) if dv else None, ci95=boot(dv) if len(dv) > 1 else None)
if E12:
    import hashlib
    for l in open(f'{E12}/SHA256SUMS'):                       # archived copies must be byte-identical to what was hashed
        h, fn = l.split(); assert hashlib.sha256(open(f'{E12}/{fn}', 'rb').read()).hexdigest() == h, fn
    MP = json.load(open(f'{E12}/manifest.json'))['prompts']; assert len(MP) == N
    for n, m_ in enumerate(MP):
        assert (int(m_['seed']), int(m_['j']), list(m_['sha'])) == (int(seed[n]), int(ref['j'][n]), list(ref['sha'][n])), ('manifest', n)
    J = {}; nrec = 0
    for f in sorted(glob.glob(f'{E12}/*.jsonl')):
        farm = os.path.basename(f)[:-6].replace('_', ':')
        for l in open(f):
            r = json.loads(l); nrec += 1; key = (r['arm'], int(r['seed']), int(r['j']))
            assert r['arm'] == farm, ('arm field disagrees with file name', f, r['arm'])
            assert key not in J, ('duplicate E-0012 record', key); J[key] = r
    EXP = {(f'{a_}:{b}', int(seed[n]), int(ref['j'][n])) for a_ in ['knap', 's0le'] for b in BUD for n in range(N)}
    assert set(J) == EXP, ('E-0012 key set differs from expected 8 arms x 201 prompts', len(set(J) - EXP), len(EXP - set(J)))
    REC = dict(n_records=nrec, n_unique_keys=len(J), checks_passed=[], pred_match_local={})
    for key, r in J.items():
        n = int(np.where((seed == key[1]) & (ref['j'] == key[2]))[0][0])
        assert [o['k'] for o in r['orders']][:4] == [0, 1, 2, 3], ('order index', key)
        assert list(r['sha']) == list(ref['sha'][n]), ('prompt hash', key)
        assert int(r['gold_id']) == int(GOLD[n]), ('gold id differs from E-0011 FP16 gold', key, r['gold_id'], int(GOLD[n]))
        assert r['gold'] == MP[n]['gold'], ('gold string', key)
        for o in r['orders']: assert int(o['ok']) == int(int(o['pred_id']) == int(r['gold_id'])), ('correctness flag != (pred == gold)', key, o)
    REC['checks_passed'] = ['SHA256 of every archived input', 'manifest (seed, j, 4 order hashes) equals E-0011 FP16 archive for all 201 prompts',
                            'unique (arm, seed, j) keys; arm field equals file name', 'key set equals exactly 8 arms x 201 prompts',
                            'orders 0-3 present in order', 'per-record prompt hashes equal E-0011', 'gold_id equals E-0011 FP16 gold token for every record',
                            'every ok flag equals (pred_id == gold_id)']
    disc, disc_local = {}, {}
    for b in BUD:
        if b not in S['budgets']: continue
        P12, PLOC = {}, {}
        for a_ in ['knap', 's0le']:
            P12[a_] = np.array([[int(o['pred_id']) for o in J[(f'{a_}:{b}', int(seed[n]), int(ref['j'][n]))]['orders'][:4]] for n in range(N)])
            PLOC[a_] = np.asarray(E[(a_, b)]['pred']).astype(int)
            mm = P12[a_] != PLOC[a_]
            REC['pred_match_local'][f'{a_}:{b}'] = dict(frac_equal=float(1 - mm.mean()), n_mismatch=int(mm.sum()), n=int(mm.size),
                                                        correct_E0012=float((P12[a_] == GOLD[:, None]).mean()), correct_E0011=float((PLOC[a_] == GOLD[:, None]).mean()))
        disc[b] = discord(P12, b); disc_local[b] = discord(PLOC, b)
    S['discordance'] = disc; S['discordance_local_predictions_only'] = disc_local; S['e0012_reconciliation'] = REC
json.dump(S, open(f'{R}/summary.json', 'w'), indent=1)
import csv
with open(f'{R}/per_prompt.csv', 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['budget', 'gen_seed', 'j', 'family', 'knap_proj', 'knap_orth', 'knap_total', 's0le_proj', 's0le_orth', 's0le_total', 'knap_acc', 's0le_acc']); w.writerows(rows)
if done:
    json.dump({'target_budgets_with_lower_projected_and_higher_orthogonal_energy': {'knapsack_vs_s0le': [val]}}, open(f'{R}/metrics.json', 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(f'{R}/figures', exist_ok=True); bs = [b for b in BUD if b in S['budgets']]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, (q, nm) in enumerate([('p', 'answer-direction (projected)'), ('o', 'orthogonal'), ('t', 'total')]):
        x = np.arange(len(bs))
        for k, a_ in enumerate(['knap', 's0le']):
            m_ = [S['budgets'][b]['main_201x4'][a_][q] for b in bs]
            ci = [S['budgets'][b]['main_201x4'][f'diff_{q}_knap_minus_s0le'] for b in bs]
            ax[i].bar(x + (k - .5) * .38, m_, .38, label='knapsack' if a_ == 'knap' else 's0le (J search)')
        ax[i].set_xticks(x, [b + ('*' if b in TGT else '') for b in bs]); ax[i].set_title(nm + ' error energy'); ax[i].set_xlabel('budget (GiB); * = target')
    ax[0].set_ylabel('squared L2 norm of h - h_FP16'); ax[0].legend(); fig.tight_layout(); fig.savefig(f'{R}/figures/energy_by_budget.png', dpi=90); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for i, b in enumerate(TGT):
        ix = [r_ for r_ in rows if r_[0] == b]; dp = np.array([r_[4] - r_[7] for r_ in ix]); dt = np.array([r_[6] - r_[9] for r_ in ix])
        cl = ['C0' if r_[3] == 'cls' else 'C1' for r_ in ix]; ax[i].scatter(dt, dp, s=8, c=cl); ax[i].axhline(0, c='k', lw=.6); ax[i].axvline(0, c='k', lw=.6)
        ax[i].set_xlabel('total energy, knapsack - s0le'); ax[i].set_ylabel('projected energy, knapsack - s0le'); ax[i].set_title(f'{b} GiB (blue=classification, orange=retrieval)')
    fig.tight_layout(); fig.savefig(f'{R}/figures/paired_proj_vs_total.png', dpi=90); plt.close(fig)
    open(f'{R}/figures.yaml', 'w').write(
"""- file: figures/energy_by_budget.png
  title: Final-hidden-state error energy versus FP16, split into answer-direction and orthogonal parts
  caption: Mean over 201 base prompts x 4 demonstration/record orders, Qwen3-8B, knapsack vs s0le at four budgets.
  how_to_read: The prediction of C-0039 is that at the starred target budgets the knapsack bar is lower in the left panel and higher in the middle panel.
  claim: C-0039
- file: figures/paired_proj_vs_total.png
  title: Per-prompt paired differences at the two target budgets
  caption: Each point is one base prompt (energies averaged over 4 orders). x = total error difference, y = answer-direction error difference, knapsack minus s0le.
  how_to_read: Points in the lower-right quadrant are prompts where the knapsack has more total error but less answer-direction error, which is the pattern C-0039 predicts.
  claim: C-0039
""")
print(json.dumps(S['primary']), json.dumps({b: {p_: {k: v for k, v in S['budgets'][b][p_].items() if k.startswith('diff') or k.startswith('pred') or k.startswith('proj')} for p_ in PANELS} for b in S['budgets']}, indent=1))
