"""E-0043 known-answer test summary (no GPU): EM / margin / gold-row value error of sanity_v2 vs sanity_v8 on 100 calibration items,
plus the pair-freeze outcome. Writes results/sanity_summary.json.   python3 code/sanity_check.py"""
import json, os, numpy as np
E = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
P = json.load(open(f'{E}/stage1/pairs.json')); RL = P['read_layers']; C = json.load(open(f'{E}/stage1/pair_candidates.json'))
V = {a: {r['j']: r for r in map(json.loads, open(f'{E}/rows/sanity_{a}.jsonl'))} for a in ('v2', 'v8')}
js = sorted(set(V['v2']) & set(V['v8']))
em = {a: float(np.mean([V[a][j]['exact_match'] for j in js])) for a in V}
mg = {a: float(np.mean([V[a][j]['gold_minus_rival_logit_margin'] for j in js])) for a in V}
err = {a: np.array([[np.nan if x is None else x for x in V[a][j]['value_err_gold_rows']] for j in js]) for a in V}
d = [V['v8'][j]['exact_match'] - V['v2'][j]['exact_match'] for j in js]
md = np.array([V['v8'][j]['gold_minus_rival_logit_margin'] - V['v2'][j]['gold_minus_rival_logit_margin'] for j in js])
rng = np.random.default_rng(0); bi = rng.integers(0, len(js), (10000, len(js))); bd = np.array(d, float)[bi].mean(1)
S = dict(n_items=len(js), split='calibration', items='e0043|calibration|100..199', read_layers=RL,
         em_v2=em['v2'], em_v8=em['v8'], em_diff_v8_minus_v2=em['v8'] - em['v2'], em_diff_ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
         n_v8_only_correct=d.count(1), n_v2_only_correct=d.count(-1), margin_mean_v2=mg['v2'], margin_mean_v8=mg['v8'],
         margin_diff_mean=float(md.mean()), margin_diff_frac_positive=float((md > 0).mean()),
         gold_row_rel_value_err_read_layers_v2=float(np.nanmean(err['v2'][:, RL])), gold_row_rel_value_err_read_layers_v8=float(np.nanmean(err['v8'][:, RL])),
         gold_row_rel_value_err_other_layers_both=float(np.nanmean(np.delete(err['v2'], RL, 1))),
         memory_bytes=dict(v2=V['v2'][js[0]]['memory_bytes'], v8=V['v8'][js[0]]['memory_bytes']),
         required_diff=0.20, tolerance=0.05, passed=bool(em['v8'] - em['v2'] >= 0.15),
         pairs_frozen=list(P['pairs']), candidates={k: dict(n=v['n_byte_matched_disagree'], n_with_read_overlap=sum(bool(c['read_overlap']) for c in v['top'])) for k, v in C.items()},
         screen_checks=P['screen_checks'])
json.dump(S, open(f'{E}/sanity_summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
