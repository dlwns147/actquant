"""E-0053 smoke analysis: label-set scoring on the 16K path, 3 arms x 12 items (3 per ICL task, 5.762 GiB discordant items).
Checks: prompt hash = stored run; constrained argmax (sum / length-normalised mean) vs stored generated prediction (R17 L40S map0
and A100 HELMET-200); gold rank; content-free argmax; contextual-calibration argmax (Zhao 2021: score - content-free score,
on the normalised probabilities over the label set); cost per item. Known-answer contrast: adding +delta to one label in both
the real and the content-free scores moves the raw argmax but leaves the calibrated scores unchanged (difference exactly 0).
Writes results/smoke/{per_unit.jsonl, metrics.json, outputs.jsonl, smoke_analysis.json}."""
import json, math, collections, statistics as st
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0053'; D = '/SSD/actquant_rloop/E-0053'
ARMS = {'fp16': 'fp16', 'finals:13': 'finals_13', 's0le:6': 's0le_6'}
A100 = {'finals:13': 'knap_13', 's0le:6': 's0le_6', 'fp16': 'fp16_50'}
r17 = {}
for a, f in ARMS.items():
    for l in open(f'{D}/rename/Qwen3-8B_{f}.jsonl'):
        r = json.loads(l)
        for q in r['recs']:
            r17[(a, r['task'], q['h'])] = [x for x in q['maps'] if x['k'] == 0][0]
a100 = {}
for a, d in A100.items():
    for t in ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']:
        for l in open(f'{D}/a100/{d}/{t}.jsonl'):
            x = json.loads(l); a100.setdefault((a, t, x['input_sha256']), x['parsed_output'])
def logsm(d):
    m = max(d.values()); z = m + math.log(sum(math.exp(v - m) for v in d.values())); return {k: v - z for k, v in d.items()}
def calib(lp, lpcf, key=0):
    p = logsm({k: v[key] for k, v in lp.items()}); q = logsm({k: v[key] for k, v in lpcf.items()})
    return logsm({k: p[k] - q[k] for k in p})        # Zhao 2021: W = diag(p_cf)^-1, renormalised
recs, per_unit, outputs = [], [], []
for a, f in ARMS.items():
    for l in open(f'{E}/results/smoke/lp_{f}.jsonl'):
        r = json.loads(l); recs.append(r)
        s = {k: v[0] for k, v in r['lp'].items()}; mn = {k: v[0] / v[1] for k, v in r['lp'].items()}
        cal = calib(r['lp'], r['lp_cf'])
        am_cal = max(cal, key=cal.get)
        rank_gold = sorted(s, key=lambda k: -s[k]).index(r['gold']) + 1 if r['gold'] in s else None
        st17 = r17.get((a, r['task'], r['h'])); sa = a100.get((a, r['task'], r['h']))
        top2 = sorted(s.values(), reverse=True)[:2]
        o = dict(arm=a, task=r['task'], i=r['i'], h=r['h'], gold=r['gold'], hash_ok=r['hash_match_stored'], n_labels=r['n_labels'],
                 gold_in_labelset=r['gold_in_labelset'], argmax_sum=r['argmax_sum'], argmax_mean=r['argmax_mean'], argmax_cf=r['argmax_cf_sum'],
                 argmax_calibrated=am_cal, gold_rank=rank_gold, margin_top2=round(top2[0] - top2[1], 4),
                 lp_gold=round(s.get(r['gold'], float('nan')), 4), lp_top=round(top2[0], 4),
                 stored_r17_pred=st17['pred'] if st17 else None, stored_a100_pred=sa,
                 agree_r17=(st17['pred'] == r['argmax_sum']) if st17 else None, agree_a100=(sa == r['argmax_sum']) if sa is not None else None,
                 n_label_tokens=sorted({v[1] - 1 for v in r['lp'].values()}),
                 sec_per_item=round(r['t_prefill'] + r['t_labels'] + r['t_prefill_cf'] + r['t_labels_cf'], 2), n_ctx_tok=r['n_ctx_tok'])
        outputs.append(o)
        by = {'task': r['task'], 'budget': '5.762', 'arm': a, 'predicted class': r['argmax_sum']}
        for met, v in (('constrained_ok', float(r['argmax_sum'] == r['gold'])), ('calibrated_ok', float(am_cal == r['gold'])),
                       ('agree_stored_r17', float(o['agree_r17']) if o['agree_r17'] is not None else None), ('sec_per_item', o['sec_per_item'])):
            if v is not None:
                per_unit.append(dict(metric=met, group=a, unit=f"{r['task']}|{r['h'][:12]}", value=v, by=by))
# known-answer contrast on the first fp16 item: +delta to label L in both prompts
r0 = recs[0]; L = sorted(r0['lp'], key=lambda k: r0['lp'][k][0])[0]; delta = 50.0
lp2 = {k: [v[0] + (delta if k == L else 0), v[1]] for k, v in r0['lp'].items()}; cf2 = {k: [v[0] + (delta if k == L else 0), v[1]] for k, v in r0['lp_cf'].items()}
c1 = calib(r0['lp'], r0['lp_cf']); c2 = calib(lp2, cf2)
ka = dict(item=f"{r0['arm']} {r0['task']} i={r0['i']}", label_shifted=L, delta=delta,
          raw_argmax_before=max(r0['lp'], key=lambda k: r0['lp'][k][0]), raw_argmax_after=max(lp2, key=lambda k: lp2[k][0]),
          expected_raw_argmax_after=L, max_abs_change_calibrated=max(abs(c1[k] - c2[k]) for k in c1), expected_change=0.0, tol=1e-9)
ka['pass'] = ka['raw_argmax_after'] == L and ka['max_abs_change_calibrated'] <= ka['tol']
# summaries
summ = {}
for a in ARMS:
    O = [o for o in outputs if o['arm'] == a]
    for t in sorted({o['task'] for o in O}):
        U = [o for o in O if o['task'] == t]
        summ[f'{a}|{t}'] = dict(n=len(U), hash_ok=sum(o['hash_ok'] for o in U), gold_in_labelset=sum(o['gold_in_labelset'] for o in U),
                               n_labels=U[0]['n_labels'], acc_constrained=sum(o['argmax_sum'] == o['gold'] for o in U),
                               acc_mean_norm=sum(o['argmax_mean'] == o['gold'] for o in U), acc_calibrated=sum(o['argmax_calibrated'] == o['gold'] for o in U),
                               sum_vs_mean_argmax_differ=sum(o['argmax_sum'] != o['argmax_mean'] for o in U),
                               agree_r17=sum(bool(o['agree_r17']) for o in U), agree_a100=f"{sum(bool(o['agree_a100']) for o in U if o['agree_a100'] is not None)}/{sum(o['agree_a100'] is not None for o in U)}",
                               cf_argmax=collections.Counter(o['argmax_cf'] for o in U).most_common(), sec_per_item=round(st.mean(o['sec_per_item'] for o in U), 2),
                               label_tokens=U[0]['n_label_tokens'])
res = dict(per_arm_task=summ, known_answer=ka)
json.dump(res, open(f'{E}/results/smoke/smoke_analysis.json', 'w'), indent=1)
with open(f'{E}/results/smoke/outputs.jsonl', 'w') as f:
    for o in outputs: f.write(json.dumps(o) + '\n')
with open(f'{E}/results/smoke/per_unit.jsonl', 'w') as f:
    for o in per_unit: f.write(json.dumps(o) + '\n')
met = {}
for p in per_unit:
    met.setdefault(f"{p['metric']}|{p['group']}", []).append(p['value'])
json.dump({k: dict(n=len(v), mean=sum(v) / len(v)) for k, v in met.items()}, open(f'{E}/results/smoke/metrics.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
