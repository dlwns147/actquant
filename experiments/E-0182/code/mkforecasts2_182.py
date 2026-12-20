"""E-0182 forecasts2.json: F2 (quad-priced C5 / flat, separately labeled, + escalation swaps S1,S2) + F3 (forward requested-key vs decoy-key log-odds per plan, frozen STRUCTURE ordering). Reads no truth outcome file."""
import json, glob, numpy as np, hashlib
O = '/SSD/actquant_rloop/E-0182'; fc2 = json.load(open(f'{O}/plans/forecasts2_cost.json')); PL = ['HX1017', 'A', 'B', 'C', 'D', 'AB', 'S1', 'S2']
P = {}
for p in PL:
    rows = [json.loads(l) for l in open(f'{O}/truth/f3/{p}.jsonl.probe')]; P[p] = {r['id']: r['probe'] for r in rows if r['probe']}
ids = sorted(set.intersection(*[set(v) for v in P.values()])); lo = {p: np.array([P[p][i][0] - P[p][i][1] for i in ids]) for p in PL}
rng = np.random.default_rng(182); bi = rng.integers(0, len(ids), (4000, len(ids))); f3 = {}
for p in PL:
    d = lo[p] - lo['HX1017']; bs = d[bi].mean(1); f3[p] = dict(mean_logodds=float(lo[p].mean()), delta_vs_HX1017=float(d.mean()), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], frac_items_req_above_decoy=float((lo[p] > 0).mean()), delta_logp_req_vs_HX1017=float(np.mean([P[p][k][0] - P['HX1017'][k][0] for k in ids])))
order = sorted(PL, key=lambda p: f3[p]['delta_vs_HX1017'])                          # most negative (largest loss of requested-vs-decoy margin) first = predicted WORST for structure
out = dict(note=('frozen AFTER the generation outcomes of HX1017, A, B, C, D (rates and paired CIs) had been read by the executor (session interruption, coordinator message arrived after); the AB outcome file was NOT read. '
                 'Contents here are computed from cost tables (F2) and a forward teacher-forced probe on HX1017-generated prefixes (F3); neither uses any outcome file beyond the HX1017 prefix texts. forecasts.json (sha ff3712f0...) is unchanged.'),
           F2_cost=dict(delta_cost=fc2['delta_cost'], delta_cost_z=fc2['delta_cost_z'], predicted=fc2['predicted'], scale_used=fc2['scale_used'], new_plans=fc2['new_plans'],
                        labels='C5q = C5 label-gradient priced with the 2-bit QUAD column; flatq = flat projected readout error with the 2-bit QUAD column; originals C5/flat (nearest-priced) unchanged; z scales for Gdiag/Gsigned/C5q/flatq re-estimated by permutation of HX1017 (signs and orders are what is frozen)'),
           F3_structure=dict(n_prefixes=len(ids), definition='teacher-forced HX1017 structured-answer prefix (mean ~4.3k tokens) through the plan quad engine; log p(required first key token) - log p(decoy first key token) at the first key position', per_plan=f3,
                             predicted_structure_order_worst_to_best=order, predicted_sign_vs_HX1017={p: ('worse' if f3[p]['delta_vs_HX1017'] < 0 else 'better') for p in PL if p != 'HX1017'}, ci_excludes_0={p: bool(f3[p]['ci'][0] > 0 or f3[p]['ci'][1] < 0) for p in PL if p != 'HX1017'}))
json.dump(out, open(f'{O}/plans/forecasts2.json', 'w'), indent=1); print(hashlib.sha256(open(f'{O}/plans/forecasts2.json', 'rb').read()).hexdigest())
print(json.dumps(out['F3_structure'], indent=0)[:2500])
