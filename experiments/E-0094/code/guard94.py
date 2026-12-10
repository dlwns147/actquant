"""Q-035 ranking guard on the existing check data (exec_2 check_b + exec_3 check_c, m = 4,096).

Per trace: for every pair of the 6 components whose DECODE dNLL differs by > 0.002 nats/token, the scorer's
(parallel) dNLL must order the pair the same way. Also reports the check error (|q_offset|) next to the
median |component dNLL| (scorer and decode). Writes results/smoke/guard/{guard.json,guard.md}. No GPU.
"""
import json, itertools, os, statistics as st

R = 'results/smoke'
THR = 0.002
rows = {}
for f in ['check_b/check.json', 'check_c/check.json']:
    d = json.load(open(f'{R}/{f}'))
    assert d['M'] == 4096
    for r in d['rows']:
        if r['comp'] == 'fp16':
            continue
        rows[(r['idx'], r['comp'])] = dict(par=r['dnll_parallel'], dec=r['dnll_decode'], src=f.split('/')[0])
# q_offset (exec_2 from diag.json, exec_3 from check_c)
qo = {}
for r in json.load(open(f'{R}/check_b/diag.json')):
    qo[(r['idx'], r['comp'])] = r['m4096']['q_offset']
for r in json.load(open(f'{R}/check_c/check.json'))['rows']:
    if r['comp'] != 'fp16':
        qo[(r['idx'], r['comp'])] = r['q_offset']['m4096']
assert set(qo) == set(rows) and len(rows) == 48, (len(rows), len(qo))

traces = sorted({k[0] for k in rows})
pairs, fails = [], []
per_trace = {}
for t in traces:
    comps = sorted(c for (i, c) in rows if i == t)
    assert len(comps) == 6
    dec_rank = sorted(comps, key=lambda c: -rows[(t, c)]['dec'])
    par_rank = sorted(comps, key=lambda c: -rows[(t, c)]['par'])
    n_t = 0
    for a, b in itertools.combinations(comps, 2):
        dd = rows[(t, a)]['dec'] - rows[(t, b)]['dec']
        if abs(dd) <= THR:
            continue
        dp = rows[(t, a)]['par'] - rows[(t, b)]['par']
        ok = (dd > 0) == (dp > 0)
        rec = dict(trace=t, a=a, b=b, dec_diff=dd, par_diff=dp, agree=ok)
        pairs.append(rec); n_t += 1
        if not ok:
            fails.append(rec)
    per_trace[t] = dict(n_pairs_gt_thr=n_t, decode_rank=dec_rank, scorer_rank=par_rank,
                        rank_identical=dec_rank == par_rank)

absq = [abs(v) for v in qo.values()]
summ = dict(
    threshold=THR, n_traces=len(traces), n_pairs_tested=len(pairs), n_pairs_disagree=len(fails),
    PASS=len(fails) == 0,
    check_error=dict(max_abs_q_offset=max(absq), median_abs_q_offset=st.median(absq)),
    median_abs_dnll_scorer=st.median(abs(r['par']) for r in rows.values()),
    median_abs_dnll_decode=st.median(abs(r['dec']) for r in rows.values()),
    n_pairs_all=len(traces) * 15,
    max_abs_dec_pair_diff=max(abs(rows[(t, a)]['dec'] - rows[(t, b)]['dec'])
                              for t in traces for a, b in itertools.combinations(
                                  sorted(c for (i, c) in rows if i == t), 2)),
)
# Spearman-like agreement over ALL pairs (informational)
agree_all = tot = 0
for t in traces:
    comps = sorted(c for (i, c) in rows if i == t)
    for a, b in itertools.combinations(comps, 2):
        dd = rows[(t, a)]['dec'] - rows[(t, b)]['dec']; dp = rows[(t, a)]['par'] - rows[(t, b)]['par']
        tot += 1; agree_all += (dd > 0) == (dp > 0)
summ['all_pairs_sign_agree'] = f'{agree_all}/{tot}'
summ['n_traces_rank_identical'] = sum(v['rank_identical'] for v in per_trace.values())

os.makedirs(f'{R}/guard', exist_ok=True)
json.dump(dict(summary=summ, pairs=pairs, per_trace=per_trace,
               rows=[dict(trace=k[0], comp=k[1], q_offset=qo[k], **v) for k, v in sorted(rows.items())]),
          open(f'{R}/guard/guard.json', 'w'), indent=1)
L = ['# Q-035 ranking guard (m 4,096; 8 traces x 6 components)', '', '```', json.dumps(summ, indent=1), '```', '',
     '| trace | a | b | decode diff | scorer diff | agree |', '|---|---|---|---|---|---|']
for p in pairs:
    L.append(f"| {p['trace']} | {p['a']} | {p['b']} | {p['dec_diff']:+.5f} | {p['par_diff']:+.5f} | {p['agree']} |")
L += ['', '| trace | decode ranking (high dNLL first) | scorer ranking | identical |', '|---|---|---|---|']
for t, v in per_trace.items():
    L.append(f"| {t} | {' > '.join(v['decode_rank'])} | {' > '.join(v['scorer_rank'])} | {v['rank_identical']} |")
open(f'{R}/guard/guard.md', 'w').write('\n'.join(L) + '\n')
print(json.dumps(summ, indent=1))
