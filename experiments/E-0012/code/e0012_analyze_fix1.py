"""E-0012 analysis (CPU). Reads results/raw/<arm>.jsonl, writes per-prompt CSV, summary.json, metrics.json, figures.
    python3 tests/rloop/e0012_analyze_fix1.py <results_dir>
fix1 (audit round 0): bar axes fixed to 0-1; statistics code unchanged."""
import csv, itertools, json, os, sys
import numpy as np
R = sys.argv[1]; BUD = ['4.548', '5.155', '5.357', '5.762']
PRED_WIN = {'4.548': 's0le', '5.155': 'knap', '5.357': 's0le', '5.762': 'knap'}   # archived point-estimate winner
rng = np.random.default_rng(0); NB = 10000

def per_prompt(rec, ks):
    preds = [rec['orders'][k]['pred_id'] for k in ks]; oks = [rec['orders'][k]['ok'] for k in ks]
    pairs = list(itertools.combinations(range(len(ks)), 2))
    agr = np.mean([preds[x] == preds[y] for x, y in pairs]); acc = np.mean(oks)
    return agr, acc, int(len(set(preds)) == 1 and not any(oks))     # stable-wrong: all orders identical and wrong

# known-answer test 3: a scripted constant wrong answer gets full agreement and zero correctness
fake = dict(orders=[dict(pred_id=-1, ok=0) for _ in range(5)]); fa = per_prompt(fake, [0, 1, 2, 3])
assert fa[0] == 1.0 and fa[1] == 0.0 and fa[2] == 1, fa

D = {}
for b in BUD:
    for w in ('knap', 's0le'):
        f = f'{R}/raw/{w}_{b}.jsonl'
        D[(w, b)] = {(r['seed'], r['j']): r for r in map(json.loads, open(f))} if os.path.exists(f) else {}
keys = sorted(set.intersection(*[set(v) for v in D.values()]), key=lambda k: (k[1], k[0]))
out = dict(n_base_prompts=len(keys), known_answer={'constant_wrong_arm': dict(agreement=fa[0], accuracy=fa[1], stable_wrong=fa[2])}, designs={})
# known-answer test 1: identical-order repeat (index 4 vs 0)
rep = {f'{w}_{b}': float(np.mean([D[(w, b)][k]['orders'][4]['pred_id'] == D[(w, b)][k]['orders'][0]['pred_id'] for k in keys])) for (w, b) in D}
out['known_answer']['identical_repeat_match_rate'] = rep
# sha consistency of prompts across arms
out['known_answer']['prompt_sha_consistent_across_arms'] = all(len({tuple(D[a_][k]['sha']) for a_ in D}) == 1 for k in keys)
rows = []
for design, kk, ks in (('primary_all_prompts_4_orders', keys, [0, 1, 2, 3]), ('pilot_32_prompts_2_orders', keys[:32], [0, 1])):
    res = {}
    for b in BUD:
        A = {w: np.array([per_prompt(D[(w, b)][k], ks) for k in kk]) for w in ('knap', 's0le')}
        diff = A['knap'][:, 0] - A['s0le'][:, 0]; dacc = A['knap'][:, 1] - A['s0le'][:, 1]
        bi = rng.integers(0, len(kk), (NB, len(kk)))
        ci = lambda x: [float(np.percentile(x[bi].mean(1), 2.5)), float(np.percentile(x[bi].mean(1), 97.5))]
        fam = {f: [i for i, k in enumerate(kk) if D[('knap', b)][k]['fam'] == f] for f in ('cls', 'kv')}
        # discordance: prompts where agreement differs between arms; which arm is more accurate there
        dis = np.where(diff != 0)[0]
        stab_more_acc = int(np.sum(np.sign(diff[dis]) == np.sign(dacc[dis])) - np.sum((np.sign(dacc[dis]) != 0) & (np.sign(diff[dis]) != np.sign(dacc[dis]))))
        res[b] = dict(agreement={w: float(A[w][:, 0].mean()) for w in A}, accuracy={w: float(A[w][:, 1].mean()) for w in A},
                      stable_wrong={w: int(A[w][:, 2].sum()) for w in A},
                      agreement_diff_knap_minus_s0le=float(diff.mean()), agreement_diff_ci95=ci(diff),
                      accuracy_diff_knap_minus_s0le=float(dacc.mean()), accuracy_diff_ci95=ci(dacc),
                      sign=('knap' if diff.mean() > 0 else 's0le' if diff.mean() < 0 else 'tie'), archived_winner=PRED_WIN[b],
                      n_prompts_agreement_differs=int(len(dis)),
                      n_discordant_where_more_stable_arm_more_accurate=int(np.sum((np.sign(diff[dis]) == np.sign(dacc[dis])) & (dacc[dis] != 0))),
                      n_discordant_where_more_stable_arm_less_accurate=int(np.sum((np.sign(diff[dis]) == -np.sign(dacc[dis])) & (dacc[dis] != 0))),
                      per_family={f: dict(agreement={w: float(A[w][ix, 0].mean()) for w in A}, accuracy={w: float(A[w][ix, 1].mean()) for w in A}, n=len(ix)) for f, ix in fam.items()})
        if design.startswith('primary'):
            for i, k in enumerate(kk):
                for w in A: rows.append(dict(budget=b, arm=w, seed=k[0], j=k[1], fam=D[(w, b)][k]['fam'], agreement=A[w][i, 0], accuracy=A[w][i, 1], stable_wrong=int(A[w][i, 2]),
                                             preds='|'.join(D[(w, b)][k]['orders'][x]['pred'].strip() for x in range(5)), gold=D[(w, b)][k]['gold']))
    match = sum(res[b]['sign'] == PRED_WIN[b] for b in BUD); sat = all(res[b]['agreement'][w] > 0.98 for b in BUD for w in ('knap', 's0le'))
    opp = sum(res[b]['sign'] not in (PRED_WIN[b], 'tie') for b in BUD)
    res['_summary'] = dict(budgets_with_sign_matching_archived=match, budgets_with_opposite_sign=opp, every_arm_above_0_98=sat)
    out['designs'][design] = res
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1)
with open(f'{R}/per_prompt.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
P = out['designs']['primary_all_prompts_4_orders']
json.dump({'budgets_with_shuffle_agreement_matching_archived_point_order': {'knapsack_vs_s0le': [P['_summary']['budgets_with_sign_matching_archived']]},
           'shuffle_agreement': {f'{w}_{b}': [P[b]['agreement'][w]] for b in BUD for w in ('knap', 's0le')},
           'accuracy': {f'{w}_{b}': [P[b]['accuracy'][w]] for b in BUD for w in ('knap', 's0le')}}, open(f'{R}/metrics.json', 'w'), indent=1)
# figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs(f'{R}/figures', exist_ok=True); fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); x = np.arange(4)
for i, (met, lab) in enumerate((('agreement', 'Shuffle agreement (fraction of order pairs)'), ('accuracy', 'Accuracy (fraction of orders correct)'))):
    for o, w, c in ((-0.18, 'knap', '#2a6fdb'), (0.18, 's0le', '#e07b39')):
        ax[i].bar(x + o, [P[b][met][w] for b in BUD], 0.36, color=c, label={'knap': 'knapsack', 's0le': 's0le'}[w])
    ax[i].set_xticks(x); ax[i].set_xticklabels([f'{b}\n(arch. win: {PRED_WIN[b]})' for b in BUD], fontsize=7); ax[i].set_xlabel('Memory budget (GiB)')
    ax[i].set_ylabel(lab, fontsize=8); ax[i].set_ylim(0.0, 1.0)   # fix1: full 0-1 axis (audit round 0)
ax[0].legend(fontsize=7); fig.suptitle(f'E-0012: {len(keys)} synthetic base prompts x 4 orders, greedy, Qwen3-8B', fontsize=9); fig.tight_layout()
fig.savefig(f'{R}/figures/agreement_accuracy.png', dpi=110)
print(json.dumps(out['known_answer'], indent=1)); print(json.dumps({d: {b: (v[b]['agreement'], v[b]['accuracy'], v[b]['sign']) if b in BUD else v[b] for b in v} for d, v in out['designs'].items()}, indent=1))
