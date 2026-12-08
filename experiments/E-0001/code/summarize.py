"""E-0001: render results/inventory.json + results/audit.json into Markdown tables (results/summary.md). Light: reads JSON only."""
import json, sys, collections, os
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
I = json.load(open(f'{R}/inventory.json')); A = json.load(open(f'{R}/audit.json')) if os.path.exists(f'{R}/audit.json') else None
HR = json.load(open(f'{R}/helmet_rescore.json'))
o = []
o.append('## Inventory (S0): per task, 16K pool\n')
o.append('| task | pool clusters | exposed | eligible clusters | eligible rows/items | unresolved rows | extra |')
o.append('|---|---|---|---|---|---|---|')
for k, v in I.items():
    if k.startswith('H:'):
        o.append(f"| {k} | {v['pool_clusters']} | {v['exposed_clusters']} | {v['eligible_clusters']} | {v['eligible_rows']} | {v['unresolved_rows']} | not seen as in-prompt demo: {v['eligible_not_seen_as_demo']} |")
for k, v in I.items():
    if k.startswith('L:'):
        o.append(f"| {k} | {v['pool_clusters']} ({'+'.join(v['splits'])}, {v['pool_items']} items) | {v['exposed_clusters']} | {v['eligible_clusters']} | {v['eligible_items']} | {v['unresolved_rows']} | fit 16K untruncated: {v['eligible_items_fit_16k_untruncated']} |")
o.append(f"\nTREC coarse/fine shared eligible clusters: {I['_trec_shared']['eligible_shared']}. json_kv generator scripts found: {I['_json_kv_regenerable']['generator_scripts_found']}.")
o.append(f"KA1: {I['_KA1']['seeded_used_flagged']} seeded used items flagged; re-insert test {I['_KA1']['reinsert']}; passed={I['_KA1']['passed']}.")
o.append(f"Light-vs-full HELMET selection replication at 16K: {sum(I['_light_vs_full_16k'].values())}/{len(I['_light_vs_full_16k'])} identical.")
g = collections.Counter(x['status'] for x in I['_groups']); o.append(f"HELMET output groups (model x length x task x row signature): {dict(g)}")
o.append(f"Other hash-bearing files: {len(I['_other_files'])}; rows with hashes {sum(x['hash_rows'] for x in I['_other_files'])}, mapped {sum(x['mapped'] for x in I['_other_files'])}; LongBench unresolved: {I['_lb_unresolved']}")
bad = {k: v for k, v in HR.items() if not (v['hash_match'] == v['n'] == v['rescore_equal'] == v['score_is_metric'] and v['recorded_equal'])}
o.append(f"\nHELMET rescoring of archived generations: {len(HR)} files, {len(HR) - len(bad)} exact on hash, score==metric, rescore and recorded mean.")
for k, v in list(bad.items())[:30]: o.append(f'  - {k}: {v}')
st = collections.Counter((k.split('|')[1], k.split('|')[3], tuple(v.get('setting') or [])) for k, v in HR.items())
o.append('Resolved settings (HELMET dir, task, (samples, rows)): ' + '; '.join(f'{a}/{b}/{c}: {n}' for (a, b, c), n in sorted(st.items())))
if A:
    o.append('\n## Outcome checks\n')
    oc = A['outcome_checks']; o.append(f"Ordered outcome: **{A['OUTCOME']}**\n"); o += [f'- {m}' for m in oc['missing']]
    o.append(f"- zero-eligible tasks: {oc['zero_eligible_tasks']}"); o.append(f"- complete-source budgets on the verdict (HELMET-200+LB16K): {oc['source_complete_budgets']}")
    ka = A['known_answer']
    o.append('\n## Known-answer tests\n')
    o.append(f"- KA1 (inventory): passed={I['_KA1']['passed']}")
    o.append(f"- KA2 recorded scores exact: passed={ka['KA2_recorded_scores_exact']['passed']} failing={ka['KA2_recorded_scores_exact']['failing'][:10]}")
    o.append(f"- KA2 C-0001 reproduction: {ka['KA2_C0001']}")
    o.append(f"- KA3 self-contrast: {ka['KA3_self']}")
    o.append(f"- KA4 recentring (exploratory runs): all passed={ka['KA4_all_passed']}; sd ratio range {min(v['sd_ratio_min'] for v in ka['KA4_recentring'].values()):.3f}-{max(v['sd_ratio_max'] for v in ka['KA4_recentring'].values()):.3f}")
    fails = [k for k, v in ka['KA4_recentring'].items() if not v['passed']]; o.append(f"  failing cells: {fails[:12]}")
    o.append(f"- KA5 planted vs MVN: max |dev| {ka['KA5_planted_vs_MVN']['max_abs_dev']} passed={ka['KA5_planted_vs_MVN']['passed']}")
    o.append(f"  power {['%.3f' % x for x in ka['KA5_planted_vs_MVN']['power']]}\n  MVN   {['%.3f' % x for x in ka['KA5_planted_vs_MVN']['analytic']]}")
    o.append(f"- KA6 seed agreement (exploratory): {ka['KA6_seed_agreement']}")
    o.append('\n## S1 replay audit\n')
    o.append(f"Valid audited pairs: {len(A['S1_discordant'])}; disqualified: {len(A['S1_disqualified'])}")
    for d in A['S1_disqualified'][:40]: o.append(f'  - {d}')
    o.append('\nPer pair x budget, all tasks: discordant rows (X better / C better), gold-span lp available/missing\n')
    o.append('| pair | budget | HELMET set | discordant | X better | C better | gold-span avail / missing |')
    o.append('|---|---|---|---|---|---|---|')
    for k, rep in A['S1_discordant'].items():
        p, b, h = k.split('|')
        o.append(f"| {p} | {b} | {h.split('_')[1]} | {sum(r['n_discordant'] for r in rep.values())} | {sum(r['x_better'] for r in rep.values())} | {sum(r['c_better'] for r in rep.values())} | {sum(r['goldspan_available'] for r in rep.values())} / {sum(r['goldspan_missing'] for r in rep.values())} |")
    ex = A['exploratory']
    o.append(f"\n## EXPLORATORY operating characteristic (deviation; not part of the decision)\n\n{ex['label']}; sources {ex['sources']}")
    o.append(f"knapsack - grid paired macro gap per budget [95% CI] (HELMET-50+LB16K): {A['exploratory_gap_knapsack_minus_grid']}\n")
    o.append('| scenario | source | seed | delta80 | P(>=1 sig. non-target loss) at delta=0 (Holm) | unadjusted | power at 3.0 |')
    o.append('|---|---|---|---|---|---|---|')
    for k, v in ex['per'].items():
        g_, X, s = k.split('|'); o.append(f"| {g_} | {X} | {s} | {v['delta80_txt']} | {v['floss_at_0']:.3f} | {v['floss_unadj'][0]:.3f} | {v['power'][-1]:.3f} |")
    o.append(f"\nExploratory classification by seed: { {s: (c['final'], round(c['median_delta80'], 3), round(c['median_floss0'], 3)) for s, c in ex['class'].items()} }")
    o.append(f"Resample sizes (verdict-size units): {next(iter(ex['per'].values()))['sizes']}")
    b = A['baseline_independence']; o.append(f"\nIndependence baseline (C-0001 SEs {b['se_used']}, other {b['se_other']}): delta80 {b['delta80']}, false-loss at 0 {b['floss_at_0']:.3f}")
    o.append(f"\nLongBench-E consumers: {A['longbench_e_consumers']}")
open(f'{R}/summary.md', 'w').write('\n'.join(o) + '\n'); print('\n'.join(o))
