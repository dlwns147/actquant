"""E-0118 p4 fact (2) analysis: accuracy per arm x cap x length x task, paired differences vs PK (same cap, same instance) with SE over
instances (SD of the per-instance difference / sqrt(n)), eviction / ledger columns, throughput per job.
  python ana118p4.py <per_unit.jsonl> <rows dir (timing_*.jsonl)> <out.json>  -> prints markdown tables"""
import glob, json, math, sys
from collections import defaultdict

ARMS = ['PK', 'S-9', 'S20', 'S30', 'ALL16']
TASKS = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']; LENS = ['8k', '16k', '32k']


def mean(v): return sum(v) / len(v) if v else float('nan')


def se(v):
    if len(v) < 2: return float('nan')
    m = mean(v); return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def main(pu, rows_dir, out):
    R = [json.loads(l) for l in open(pu)]
    by = defaultdict(dict)                                              # (arm, M, L) -> id -> row
    for r in R: by[(r['arm'], r['M'] // 10 ** 6, r['L'])][r['id']] = r
    cells = sorted({(M, L) for (_, M, L) in by}, key=lambda x: (LENS.index(x[1]), x[0]))
    J = dict(acc=[], diff=[], timing=[])
    print('### accuracy (%) per arm x cap x length x task (n = 50 per task)\n')
    print('| len | M (MB) | arm | all (n) | mk3 | vt | cwe | qa2 | rows evicting | prompt tokens evicted (mean / max) | width @P | hit cap | preempted | over M |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for M, L in cells:
        for a in ARMS:
            d = by.get((a, M, L))
            if not d: continue
            v = list(d.values()); pt = {t: [100 * r['score'] for r in v if r['task'] == t] for t in TASKS}
            ev = [r['evicted_prompt'] for r in v]
            rec = dict(L=L, M=M, arm=a, n=len(v), all=mean([100 * r['score'] for r in v]), task={t: mean(x) for t, x in pt.items()}, n_task={t: len(x) for t, x in pt.items()},
                       rows_evicting=sum(e > 0 for e in ev), ev_mean=mean(ev), ev_max=max(ev), widths=sorted({r['width_prompt_end'] for r in v}),
                       hit_cap=sum(r['hit_cap'] for r in v), preempted=sum(r['preempted'] > 0 for r in v), over_M=sum(r['over_M'] for r in v))
            J['acc'].append(rec)
            print(f"| {L} | {M} | {a} | {rec['all']:.1f} ({rec['n']}) | " + ' | '.join(f"{rec['task'][t]:.1f}" for t in TASKS) +
                  f" | {rec['rows_evicting']}/{rec['n']} | {rec['ev_mean']:,.0f} / {rec['ev_max']:,} | {','.join(map(str, rec['widths']))} | {rec['hit_cap']} | {rec['preempted']} | {rec['over_M']} |")
    print('\n### paired difference arm - PK (pt; SE over instances in parentheses; same cap, same instance)\n')
    print('| len | M (MB) | arm - PK | all | mk3 | vt | cwe | qa2 | arm only / PK only |')
    print('|---|---|---|---|---|---|---|---|---|')
    for M, L in cells:
        pk = by.get(('PK', M, L))
        if not pk: continue
        for a in ARMS[1:]:
            d = by.get((a, M, L))
            if not d: continue
            ids = sorted(set(d) & set(pk))
            dd = {i: 100 * (d[i]['score'] - pk[i]['score']) for i in ids}
            allv = list(dd.values()); tv = {t: [dd[i] for i in ids if d[i]['task'] == t] for t in TASKS}
            ao = sum(d[i]['score'] > pk[i]['score'] for i in ids); po = sum(d[i]['score'] < pk[i]['score'] for i in ids)
            rec = dict(L=L, M=M, arm=a, n=len(ids), d=mean(allv), se=se(allv), task={t: (mean(x), se(x), len(x)) for t, x in tv.items()}, arm_only=ao, pk_only=po)
            J['diff'].append(rec)
            print(f"| {L} | {M} | {a} - PK | {rec['d']:+.1f} ({rec['se']:.1f}) | " + ' | '.join(f"{rec['task'][t][0]:+.1f} ({rec['task'][t][1]:.1f})" for t in TASKS) + f" | {ao} / {po} |")
    print('\n### throughput per job (wall-clock from the first engine step; RTX PRO 6000)\n')
    print('| arm | M (MB) | cells | rows | sec | input tok/s | gen tok/s | evicted tokens (run-time counter) |')
    print('|---|---|---|---|---|---|---|---|')
    for fn in sorted(glob.glob(f'{rows_dir}/timing_*.jsonl')):
        for l in open(fn):
            t = json.loads(l); J['timing'].append(t)
            Ls = sorted({c.split('@')[1] for c in t['cells'].split(',')})
            print(f"| {t['arm']} | {t['M']:.0f} | {','.join(Ls)} | {t['finished']} | {t['sec']:.0f} | {t['in_tokens'] / t['sec']:,.0f} | {t['gen_tokens'] / t['sec']:,.1f} | {t['p4'].get('evicted_tokens', 0) if t.get('p4') else 0:,} |")
    json.dump(J, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
