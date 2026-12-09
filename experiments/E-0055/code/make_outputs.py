"""E-0055: raw scores + code/verdict.py outputs -> per_unit.jsonl, metrics.json, outputs.jsonl, breakdown.json (CPU).
    python3 -u code/make_outputs.py --raw <dir with fp16/knapsack/s0le.jsonl> --res <results dir holding
        registered_verdict.json + item_table.jsonl>
per_unit: one line per unit (question) x arm-condition, metric correct_constrained (groups <arm>_<cond>), metric
correct_production (groups <arm>), and the registered flags (verdict_win_flag / verdict_kill_flag, group all, the
verdict-of-record value repeated on every question; the verdict itself is registered_verdict.json).
by = every prereg Breakdown factor: task, class (gold semantic class), arm, calib (raw vs calibrated), q_in_demos."""
import argparse, collections, json, os
ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--res', required=True); a = ap.parse_args()
AN = {'F': 'fp16', 'K': 'knapsack', 'S': 's0le'}
V = json.load(open(f'{a.res}/registered_verdict.json'))
rows = [json.loads(l) for l in open(f'{a.res}/item_table.jsonl')]
raw = {x: {json.loads(l)['h']: json.loads(l) for l in open(f'{a.raw}/{AN[x]}.jsonl') if l.strip()} for x in AN}
pu = open(f'{a.res}/per_unit.jsonl', 'w')
def put(metric, group, unit, value, by):
    pu.write(json.dumps(dict(metric=metric, group=group, unit=unit, value=value, by=by)) + '\n')
CONDS = ['raw', 'S', 'L', 'J', 'full_S', 'full_L', 'per_item', 'batch_S', 'batch_L']
trans = collections.Counter(); prod_tab = collections.Counter()
for r in rows:
    u = f"{r['task']}:{r['i']}"; base = dict(task=r['task'], **{'class': f"{r['task']}:{r['gold_class']}"}, q_in_demos=str(r['q_in_demos']).lower())
    for x in 'FKS':
        for c in CONDS:
            if x == 'F' and c in ('S', 'L', 'J'):
                continue                                      # FP16 is never corrected (allocation-induced offsets)
            if c == 'raw':
                v = r['F']['correct'] if x == 'F' else r[x]['raw']
            elif c in ('S', 'L', 'J'):
                v = r[x][c]['cor']
            else:
                v = r[c][x]
            put('correct_constrained', f'{AN[x]}_{c}', u, float(v), dict(base, arm=AN[x], calib=c))
        put('correct_production', AN[x], u, float(r[x]['prod'] if x != 'F' else r['F']['prod']), dict(base, arm=AN[x], calib='production'))
        if x in 'KS':
            for c in ('S', 'L', 'J'):
                trans[(r['task'], AN[x], c, r[x]['raw'], r[x][c]['cor'])] += 1
        cons = r['F']['correct'] if x == 'F' else r[x]['raw']; prod = r['F']['prod'] if x == 'F' else r[x]['prod']
        prod_tab[(r['task'], AN[x], int(cons), int(prod))] += 1
    put('verdict_win_flag', 'all', u, float(V['verdict_win_flag']), dict(base, arm='all', calib='verdict'))
    put('verdict_kill_flag', 'all', u, float(V['verdict_kill_flag']), dict(base, arm='all', calib='verdict'))
    # the prereg rows read `vs: none`; scripts/score.py takes "none" as a rival group name, so a zero "none" group on the
    # same units makes the paired difference equal the flag itself (no other effect)
    put('verdict_win_flag', 'none', u, 0.0, dict(base, arm='none', calib='verdict'))
    put('verdict_kill_flag', 'none', u, 0.0, dict(base, arm='none', calib='verdict'))
pu.close()
# production attribution (reported): production signed discordant items (knapsack-only minus s0le-only, parsed generations)
pd = [r for r in rows if r['K']['prod'] != r['S']['prod']]
same = [r for r in pd if all(raw[x][r['h']]['argmax_sum'] == str(raw[x][r['h']]['parsed']).strip() for x in 'KS')]
attr = dict(n_prod_discordant=len(pd), net_prod=sum(r['K']['prod'] - r['S']['prod'] for r in pd),
            share_constrained_equals_production=(len(same) / len(pd)) if pd else None)
for c in ('S', 'L', 'J'):
    fixed = [r for r in same if (r['K'][c]['cor'] - r['S'][c]['cor']) == 0]
    attr[f'share_of_those_removed_by_{c}'] = (len(fixed) / len(same)) if same else None
# breakdown: accuracy per task x arm x condition, per q_in_demos, per class (counts)
acc = collections.defaultdict(lambda: [0, 0])
for l in open(f'{a.res}/per_unit.jsonl'):
    p = json.loads(l)
    if p['metric'] not in ('correct_constrained', 'correct_production'):
        continue
    for k in (('task', p['by']['task']), ('q_in_demos', p['by']['q_in_demos']), ('all', 'all')):
        acc[(p['metric'], p['group'], k[0], k[1])][0] += p['value']; acc[(p['metric'], p['group'], k[0], k[1])][1] += 1
bd = {f'{m}|{g}|{f}={lv}': dict(acc=s / n, n=n) for (m, g, f, lv), (s, n) in sorted(acc.items())}
json.dump(dict(breakdown=bd, transitions={'|'.join(map(str, k)): v for k, v in sorted(trans.items())},
               constrained_vs_production={'|'.join(map(str, k)): v for k, v in sorted(prod_tab.items())}),
          open(f'{a.res}/breakdown.json', 'w'), indent=1)
# outputs.jsonl: per item x arm, what the Recorded line names (label-score arrays stay in the raw files, pointed to)
with open(f'{a.res}/outputs.jsonl', 'w') as fo:
    for r in rows:
        for x in 'FKS':
            q = raw[x][r['h']]; lp = q['lp']; lc = q['lp_cf']; g = q['gold']
            srt = sorted(lp, key=lambda k: -lp[k])
            out = dict(task=r['task'], i=r['i'], arm=AN[x], prompt_sha256=r['h'], cf_prompt_sha256=q['h_cf'], gold=g, gold_class=q['gold_class'],
                       q_in_demos=r['q_in_demos'], n_labels=q['n_labels'], ctx_tok=q['n_ctx_tok'],
                       pred_raw=q['argmax_sum'], raw_margin_gold_minus_best_other=round(lp[g] - max(v for k, v in lp.items() if k != g), 5),
                       top3_real=[[k, lp[k]] for k in srt[:3]], gold_score_real=lp[g], gold_score_cf=lc[g],
                       pred_cf=max(lc, key=lambda k: lc[k]),
                       gen_text=q['gen_text'], gen_ids=q['gen_ids'], gen_len=q['gen_len'], gen_top5_first=q['gen_top5_first'],
                       parsed=q['parsed'], parsed_class=q['parsed_class'], correct_production=q['correct_production'],
                       scores_file=os.path.abspath(f'{a.raw}/{AN[x]}.jsonl'))
            if x in 'KS':
                out.update({f'pred_{c}': str(r[x][c]['pred']) for c in ('S', 'L', 'J')})
                out.update({f'credit_{c}': dict(changed=r[x][c]['changed'], ok_i=r[x][c]['ok_i'], ok_ii=r[x][c]['ok_ii'], rival=r[x][c]['rival'],
                                                m_F=r[x][c]['m_F'], m_raw=r[x][c]['m_raw'], m_cor=r[x][c]['m_cor']) for c in ('S', 'L', 'J')})
            out.update({f'correct_{k}': r[k][x] for k in ('full_S', 'full_L', 'per_item', 'batch_S', 'batch_L')})
            fo.write(json.dumps(out) + '\n')
m = dict(verdict=V['verdict'], reason=V['reason'], passed=V['passed'], verdict_win_flag=V['verdict_win_flag'], verdict_kill_flag=V['verdict_kill_flag'],
         gap_raw=V['point']['gap_raw'], f=V['point']['f'], d=V['point']['d'], lower=V['lower'], upper=V['upper'], tied_changes=V['point']['tied'],
         n_items=V['n_items'], per_task=V['per_task'], reported=V['reported'], cf_kl_to_uniform=V['cf_kl_to_uniform'],
         cf_kl_ordering_knapsack_closest=V['cf_kl_ordering_knapsack_closest'], demonstration_dependent=V['demonstration_dependent'],
         production_attribution=attr)
json.dump(m, open(f'{a.res}/metrics.json', 'w'), indent=1)
print(json.dumps(dict(verdict=m['verdict'], gap_raw=m['gap_raw'], f=m['f'], d=m['d'], production_attribution=attr)))
