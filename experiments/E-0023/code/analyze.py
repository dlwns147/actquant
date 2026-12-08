"""E-0023 analysis (CPU, numpy only). Run from anywhere:
    python3 analyze.py --exp /path/to/E-0023 [--known_only]
1) Known-answer tests of the paired bootstrap / macro / hash-rejection code (the same functions used on real data).
2) Completeness, provenance (memory bytes, prompt hashes across all four arms), logit checks (finite, non-placeholder, greedy first token
   == argmax of first-step logits), pilot-row reproducibility (E-0013 knap7/knap13, first 10 clusters per task).
3) Per task x budget: native means, paired diffs, paired SD, truncation, output types, generated tokens; macro grid - knapsack (pp)
   with 10,000 paired cluster-bootstrap draws (seed 0, stratified by task, same draws for both budgets and arms), two-sided 97.5% intervals.
4) metrics.json, per_unit.jsonl, tables, covariance, figures."""
import argparse, json, os, sys
import numpy as np

TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
BUD = {'5.155': ('grid344', 'knap7'), '5.762': ('grid89', 'knap13')}
GKEY = {'5.155': 'budget_5_155', '5.762': 'budget_5_762'}
NB, SEED, ALPHA = 10000, 0, 0.025


def boot_idx(n_per_task, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    return {t: rng.integers(0, n, size=(nb, n)) for t, n in n_per_task.items()}


def macro(d):                                   # d: {task: array of paired diffs (unit scale)} -> pp
    return 100.0 * np.mean([np.mean(d[t]) for t in d])


def boot_macro(d, idx):                         # returns NB macro values in pp
    return 100.0 * np.mean([d[t][idx[t]].mean(axis=1) for t in d], axis=0)


def interval(draws):
    return float(np.quantile(draws, ALPHA / 2)), float(np.quantile(draws, 1 - ALPHA / 2))


def pair_rows(A, B):                            # A, B: {(task, cluster): row}; reject pairs whose prompt hash differs
    ok, rej = {}, []
    for k in A:
        if k not in B: rej.append((k, 'missing')); continue
        if A[k]['input_sha256'] != B[k]['input_sha256']: rej.append((k, 'hash')); continue
        ok[k] = (A[k]['score'], B[k]['score'])
    return ok, rej


def known_answer():
    res = {}
    rng = np.random.default_rng(1); s = {t: rng.integers(0, 2, 100).astype(float) for t in TASKS}
    idx = boot_idx({t: 100 for t in TASKS})
    d0 = {t: s[t] - s[t] for t in TASKS}; bd = boot_macro(d0, idx)
    res['identical_arms_all_draws_zero'] = bool(np.all(bd == 0.0) and macro(d0) == 0.0)
    z = {t: np.zeros(100) for t in TASKS}; z1 = {t: v.copy() for t, v in z.items()}; z1['kilt_nq'][17] = 1.0
    m0 = np.mean([z[t].mean() for t in TASKS]); m1 = np.mean([z1[t].mean() for t in TASKS])
    res['one_of_100_raises_macro_by_1_6_pp'] = bool(abs(100 * (m1 - m0) - 1 / 6) < 1e-12)
    A = {('json_kv', 'c1'): dict(input_sha256='h1', score=1.0), ('json_kv', 'c2'): dict(input_sha256='h2', score=0.0)}
    B = {('json_kv', 'c1'): dict(input_sha256='h1', score=0.0), ('json_kv', 'c2'): dict(input_sha256='hX', score=1.0)}
    ok, rej = pair_rows(A, B)
    res['changed_hash_rejects_pair'] = bool(list(ok) == [('json_kv', 'c1')] and rej == [(('json_kv', 'c2'), 'hash')])
    res['passed'] = bool(all(res.values()))
    return res


def otype(r):
    p = r.get('parsed_output'); o = r.get('output', '')
    if not str(o).strip(): return 'empty'
    if p is None or not str(p).strip(): return 'unparsed'
    return 'parsed'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True); ap.add_argument('--known_only', action='store_true')
    a = ap.parse_args(); R = os.path.join(a.exp, 'results'); os.makedirs(os.path.join(R, 'analysis'), exist_ok=True)
    ka = known_answer(); json.dump(ka, open(os.path.join(R, 'analysis', 'known_answer.json'), 'w'), indent=1); print('[known]', ka, flush=True)
    if a.known_only or not ka['passed']: sys.exit(0 if ka['passed'] else 1)
    man = json.load(open(os.path.join(R, 'prep', 'manifest.json')))
    panel = [json.loads(x) for x in open(os.path.join(a.exp, '..', 'E-0013', 'results', 'panel', 'panel_items.jsonl'))]
    keys = [(x['task'], x['cluster']) for x in panel]
    RUN = {}
    for c in man['configs']:
        rows = [json.loads(x) for x in open(os.path.join(R, 'runs', c, f'{c}.jsonl'))]
        RUN[c] = {(r['task'], r['cluster']): r for r in rows}
    integ = {}
    for c, D in RUN.items():
        mems = {r['memory_bytes'] for r in D.values()}
        lg = [r['top20_logits'] for r in D.values()]
        integ[c] = dict(n_rows=len(D), complete=set(D) == set(keys), memory_ok=mems == {man['configs'][c]['memory_bytes']},
                        nonfinite_logit_rows=int(sum(not np.all(np.isfinite(v)) for v in lg)),
                        placeholder_logit_rows=int(sum(len(set(v)) <= 1 for v in lg)),
                        first_token_ne_argmax=[f'{k[0]}|{k[1]}' for k, r in D.items() if r['gen_ids'] and r['gen_ids'][0] != r['top20_ids'][0]],
                        empty_generation=int(sum(len(r['gen_ids']) == 0 for r in D.values())))
    hashes_all_equal = all(len({RUN[c][k]['input_sha256'] for c in RUN if k in RUN[c]}) == 1 for k in keys)
    # pilot reproducibility (E-0013 pilot, A100, same scorer): exact text / hash / token-count match on the shared clusters
    pil = {}
    for c in ('knap7', 'knap13'):
        p = os.path.join(a.exp, '..', 'E-0013', 'results', 'pilot', f'{c}.jsonl')
        P = [json.loads(x) for x in open(p)]; m = [(RUN[c].get((r['task'], r['cluster'])), r) for r in P]
        pil[c] = dict(n=len(P), hash_match=sum(x is not None and x['input_sha256'] == r['input_sha256'] for x, r in m),
                      text_match=sum(x is not None and x['output'] == r['output'] for x, r in m),
                      score_match=sum(x is not None and x['score'] == r['score'] for x, r in m))
    # paired data
    D, REJ, TAB, PU = {}, {}, [], []
    for b, (g, k) in BUD.items():
        ok, rej = pair_rows(RUN[g], RUN[k]); REJ[b] = [f'{x[0][0]}|{x[0][1]}:{x[1]}' for x in rej]
        excl = set()
        for c in (g, k): excl |= set(tuple(s.split('|', 1)) for s in integ[c]['first_token_ne_argmax'])
        D[b] = {}
        for t in TASKS:
            kk = [x for x in keys if x[0] == t and x in ok]
            gs = np.array([ok[x][0] for x in kk]); ks = np.array([ok[x][1] for x in kk]); d = gs - ks; D[b][t] = d
            for x, gv, kv in zip(kk, gs, ks):
                u = f'{x[0]}|{x[1]}'
                PU += [dict(metric='score', group=f'grid_{GKEY[b][7:]}', unit=u, value=float(gv)), dict(metric='score', group=f'knapsack_{GKEY[b][7:]}', unit=u, value=float(kv)),
                       dict(metric='grid_minus_knapsack_pp', group=GKEY[b], unit=u, value=float(100 * (gv - kv)))]
            def st(c):
                rr = [RUN[c][x] for x in kk]; ty = {}
                for r in rr: ty[otype(r)] = ty.get(otype(r), 0) + 1
                return dict(mean_score_pct=100 * float(np.mean([r['score'] for r in rr])), hit_max=int(sum(r['hit_max'] for r in rr)),
                            mean_gen_tokens=float(np.mean([r['generated_tokens'] for r in rr])), output_types=ty)
            TAB.append(dict(budget=b, task=t, n_pairs=len(kk), grid=g, knapsack=k, grid_stats=st(g), knap_stats=st(k), diff_pp=100 * float(d.mean()),
                            paired_sd=float(d.std(ddof=1)), n_grid_only_win=int((d > 0).sum()), n_knap_only_win=int((d < 0).sum()),
                            first_token_flagged=int(sum(x in excl for x in kk))))
    n_per = {t: len(D['5.155'][t]) for t in TASKS}
    assert all(len(D['5.762'][t]) == n_per[t] for t in TASKS), 'pair counts differ across budgets; joint bootstrap needs a common index'
    idx = boot_idx(n_per)
    OUT, BD = {}, {}
    for b in BUD:
        BD[b] = boot_macro(D[b], idx); lo, hi = interval(BD[b])
        OUT[b] = dict(macro_diff_pp=macro(D[b]), lower_97_5_pp=lo, upper_97_5_pp=hi, boot_sd_pp=float(BD[b].std(ddof=1)),
                      outcome='grid leads' if lo > 0 else ('knapsack leads' if hi < 0 else 'interval includes zero'))
    cov = dict(macro_boot_cov_pp2=float(np.cov(BD['5.155'], BD['5.762'])[0, 1]), macro_boot_corr=float(np.corrcoef(BD['5.155'], BD['5.762'])[0, 1]),
               task_paired_cov={t: float(np.cov(D['5.155'][t], D['5.762'][t])[0, 1]) for t in TASKS},
               task_paired_var={b: {t: float(np.var(D[b][t], ddof=1)) for t in TASKS} for b in BUD},
               rms_within_task_paired_sd={b: float(np.sqrt(np.mean([np.var(D[b][t], ddof=1) for t in TASKS]))) for b in BUD})
    res = dict(known_answer=ka, integrity=integ, prompt_hashes_equal_across_4_arms=hashes_all_equal, rejected_pairs=REJ, pilot_reproduction=pil,
               primary=OUT, covariance=cov, tasks=TAB, bootstrap=dict(draws=NB, seed=SEED, interval='two-sided 97.5% percentile (1.25%, 98.75%)',
               scheme='cluster resampling stratified by task; same draws for both arms and both budgets; 0 shared queries across tasks'),
               unscored_here='budgets 4.548, 4.750, 4.953, 5.357, 5.559/5.560, 5.964, 6.165/6.166, 6.368 and the historical eight-family verdict')
    json.dump(res, open(os.path.join(R, 'analysis', 'summary.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(R, 'analysis', 'bootstrap_draws.npz'), **{GKEY[b]: BD[b] for b in BUD})
    json.dump({'grid_minus_knapsack_lower_97_5_pp': {GKEY[b]: [OUT[b]['lower_97_5_pp']] for b in BUD},
               'grid_minus_knapsack_upper_97_5_pp': {GKEY[b]: [OUT[b]['upper_97_5_pp']] for b in BUD},
               'grid_minus_knapsack_macro_pp': {GKEY[b]: [OUT[b]['macro_diff_pp']] for b in BUD}}, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
    with open(os.path.join(R, 'per_unit.jsonl'), 'w') as f:
        for x in PU: f.write(json.dumps(x) + '\n')
    with open(os.path.join(R, 'analysis', 'task_table.csv'), 'w') as f:
        f.write('budget,task,n_pairs,grid_pct,knap_pct,diff_pp,paired_sd,grid_only_wins,knap_only_wins,grid_hit_max,knap_hit_max,grid_mean_gen_tok,knap_mean_gen_tok,grid_types,knap_types\n')
        for r in TAB:
            gs, ks = r['grid_stats'], r['knap_stats']
            f.write(f"{r['budget']},{r['task']},{r['n_pairs']},{gs['mean_score_pct']:.2f},{ks['mean_score_pct']:.2f},{r['diff_pp']:.2f},{r['paired_sd']:.4f},{r['n_grid_only_win']},{r['n_knap_only_win']},"
                    f"{gs['hit_max']},{ks['hit_max']},{gs['mean_gen_tokens']:.1f},{ks['mean_gen_tokens']:.1f},\"{gs['output_types']}\",\"{ks['output_types']}\"\n")
    figs(R, D, OUT, idx, TAB)
    print('[primary]', json.dumps(OUT), flush=True)


def figs(R, D, OUT, idx, TAB):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, b in zip(axs, BUD):
        ys = TASKS + ['MACRO']; vals, los, his = [], [], []
        for t in TASKS:
            bd = 100 * D[b][t][idx[t]].mean(axis=1); vals.append(100 * D[b][t].mean()); lo, hi = interval(bd); los.append(lo); his.append(hi)
        vals.append(OUT[b]['macro_diff_pp']); los.append(OUT[b]['lower_97_5_pp']); his.append(OUT[b]['upper_97_5_pp'])
        yy = np.arange(len(ys))[::-1]
        ax.errorbar(vals, yy, xerr=[np.array(vals) - los, np.array(his) - vals], fmt='o', color='k', capsize=3)
        ax.plot(vals[-1], yy[-1], 'o', color='tab:red'); ax.axvline(0, color='gray', ls='--')
        ax.set_yticks(yy); ax.set_yticklabels(ys); ax.set_xlabel('grid − knapsack score (percentage points)'); ax.set_title(f'{b} GiB cap')
    fig.suptitle('Paired difference per task, 100 clusters/task, 97.5% bootstrap interval'); fig.tight_layout()
    fig.savefig(os.path.join(R, 'figures', 'paired_diff.png'), dpi=90); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, b in zip(axs, BUD):
        rr = [r for r in TAB if r['budget'] == b]; x = np.arange(len(rr))
        ax.bar(x - 0.2, [r['grid_stats']['mean_score_pct'] for r in rr], 0.4, label=f'grid ({rr[0]["grid"]})')
        ax.bar(x + 0.2, [r['knap_stats']['mean_score_pct'] for r in rr], 0.4, label=f'knapsack ({rr[0]["knapsack"]})')
        ax.set_xticks(x); ax.set_xticklabels([r['task'].replace('icl_', '').replace('kilt_', '') for r in rr], rotation=30); ax.set_title(f'{b} GiB cap')
        ax.set_ylabel('native task score (%)'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'task_scores.png'), dpi=90); plt.close(fig)
    with open(os.path.join(R, 'figures.yaml'), 'w') as f:
        f.write("- file: figures/paired_diff.png\n  title: Grid minus knapsack per task at each memory cap\n"
                "  caption: Points are exact panel differences over 100 question clusters per task (seed 0, greedy, one run per configuration); bars are two-sided 97.5% paired cluster-bootstrap intervals (10,000 draws); red = equal-weight six-task macro.\n"
                "  how_to_read: A macro bar entirely right of the dashed zero line means the grid leads at that cap; entirely left means the knapsack leads; crossing zero means unresolved.\n  claim: C-0073\n"
                "- file: figures/task_scores.png\n  title: Native task scores of the four configurations\n"
                "  caption: Mean native HELMET metric (%) over 100 clusters per task for each arm at each cap.\n"
                "  how_to_read: Compare adjacent bars within a task; differences are the per-task values in paired_diff.png.\n  claim: C-0073\n")


if __name__ == '__main__':
    main()
