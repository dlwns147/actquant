"""E-0043 analysis: paired exact-match difference (joint choice minus independent choice) per frozen pair with a 95% bootstrap interval
clustered by item (items resampled, 10,000 draws, seed 0); secondary margins, attended-token readout, alignment arm; known-answer test.
Writes results/summary.json, metrics.json, per_unit.jsonl, figures/*.png, figures.yaml.   python3 code/analyze.py"""
import json, os, sys
import numpy as np
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); E = os.path.abspath(E)
rows = lambda f: [json.loads(l) for l in open(os.path.join(E, 'rows', f))] if os.path.exists(os.path.join(E, 'rows', f)) else []
P = json.load(open(os.path.join(E, 'stage1', 'pairs.json')))
rng = np.random.default_rng(0); B = 10000
def boot(d):
    d = np.asarray(d, float); idx = rng.integers(0, len(d), (B, len(d))); m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
S = dict(pairs={}, sanity={}, secondary={})

# known-answer pair
v2, v8 = {r['j']: r for r in rows('sanity_v2.jsonl')}, {r['j']: r for r in rows('sanity_v8.jsonl')}
js = sorted(set(v2) & set(v8))
if js:
    e2 = np.mean([v2[j]['exact_match'] for j in js]); e8 = np.mean([v8[j]['exact_match'] for j in js])
    S['sanity'] = dict(n=len(js), em_v2=float(e2), em_v8=float(e8), diff=float(e8 - e2), required=0.20, tolerance=0.05, passed=bool(e8 - e2 >= 0.15),
                       read_layers=P['read_layers'])

PU = []; per_pair = {}
for name, pr in P['pairs'].items():
    J = {r['j']: r for r in rows(f'{name}_joint.jsonl')}; I = {r['j']: r for r in rows(f'{name}_indep.jsonl')}
    common = sorted(set(J) & set(I))
    if len(common) < 50: continue
    first50 = common[:50]; disc = float(np.mean([J[j]['exact_match'] != I[j]['exact_match'] for j in first50]))
    N = 600 if disc > 0.20 else 400; use = [j for j in common if j < N]
    assert all(J[j]['prompt_hash'] == I[j]['prompt_hash'] for j in use)
    d = [J[j]['exact_match'] - I[j]['exact_match'] for j in use]; m, lo, hi = boot(d)
    md = [J[j]['gold_minus_rival_logit_margin'] - I[j]['gold_minus_rival_logit_margin'] for j in use]; mm, mlo, mhi = boot(md)
    ro = lambda R: float(np.mean([R[j]['value_err_gold_rows_mean'] for j in use if R[j]['value_err_gold_rows_mean'] is not None]))
    per_pair[name] = dict(n_items=len(use), n_planned=N, discordance_first50=disc, em_joint=float(np.mean([J[j]['exact_match'] for j in use])),
                          em_indep=float(np.mean([I[j]['exact_match'] for j in use])), em_diff=m, em_diff_ci=[lo, hi],
                          n_joint_only=int(sum(x == 1 for x in d)), n_indep_only=int(sum(x == -1 for x in d)),
                          margin_diff=mm, margin_diff_ci=[mlo, mhi], margin_joint_mean=float(np.mean([J[j]['gold_minus_rival_logit_margin'] for j in use])),
                          margin_indep_mean=float(np.mean([I[j]['gold_minus_rival_logit_margin'] for j in use])),
                          value_err_readout_joint=ro(J), value_err_readout_indep=ro(I),
                          gen_tokens_joint=float(np.mean([J[j]['gen_tokens'] for j in use])), gen_tokens_indep=float(np.mean([I[j]['gen_tokens'] for j in use])),
                          memory_bytes=pr['memory_bytes'], S_indep=pr['S_indep'], S_joint=pr['S_joint'], vdiff_layers=pr['vdiff_layers'], read_overlap=pr['read_overlap'])
    for j in use:
        PU.append(dict(metric='em_diff_item', group='joint_choice', vs='indep_choice', unit=f'{name}/item-{j}', value=J[j]['exact_match'] - I[j]['exact_match'], split='eval'))
        PU.append(dict(metric='margin_diff_item', group='joint_choice', vs='indep_choice', unit=f'{name}/item-{j}', value=J[j]['gold_minus_rival_logit_margin'] - I[j]['gold_minus_rival_logit_margin'], split='eval'))
S['pairs'] = per_pair

# alignment arm (FP16, first 100 judge items)
A, O, F0 = ({r['j']: r for r in rows(f)} for f in ('fp16_aligned.jsonl', 'fp16_orth.jsonl', 'fp16.jsonl'))
ja = sorted(set(A) & set(O))
if ja:
    md = [A[j]['gold_minus_rival_logit_margin'] - O[j]['gold_minus_rival_logit_margin'] for j in ja]; m, lo, hi = boot(md)
    S['secondary']['alignment'] = dict(n=len(ja), margin_aligned_minus_orth=m, ci=[lo, hi], em_aligned=float(np.mean([A[j]['exact_match'] for j in ja])),
                                       em_orth=float(np.mean([O[j]['exact_match'] for j in ja])),
                                       em_fp16=float(np.mean([F0[j]['exact_match'] for j in ja if j in F0])) if F0 else None,
                                       margin_fp16=float(np.mean([F0[j]['gold_minus_rival_logit_margin'] for j in ja if j in F0])) if F0 else None)
for nm in [f for f in os.listdir(os.path.join(E, 'rows')) if f.startswith('calib_')]:
    R = rows(nm); S['secondary'][nm[:-6]] = dict(n=len(R), em=float(np.mean([r['exact_match'] for r in R])) if R else None)

if len(per_pair) == len(P['pairs']) and per_pair:
    M = dict(em_diff_ci_lower_min_over_pairs=min(v['em_diff_ci'][0] for v in per_pair.values()),
             em_diff_min_over_pairs=min(v['em_diff'] for v in per_pair.values()),
             em_diff_ci_upper_max_over_pairs=max(v['em_diff_ci'][1] for v in per_pair.values()))
    json.dump({k: {'joint_choice': [v]} for k, v in M.items()}, open(os.path.join(E, 'metrics.json'), 'w'), indent=1)
    for k, v in M.items(): PU.append(dict(metric=k, group='joint_choice', vs='indep_choice', unit='all_pairs', value=v, split='eval'))
    S['metrics'] = M
with open(os.path.join(E, 'per_unit.jsonl'), 'w') as f:
    for r in PU: f.write(json.dumps(r) + '\n')
json.dump(S, open(os.path.join(E, 'summary.json'), 'w'), indent=1)
print(json.dumps(S, indent=1)[:4000])
