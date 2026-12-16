"""E-0128 p60: uniform state width ceiling. 4 arms x 2 jobs (seeds 6-9 + 10-13), per-item mean over 8 seeds, paired SE over 120 items; also per-job-pair (matched job) contrasts.
usage: ana_p60.py <acc52 dir> <out.md>"""
import json, sys, os, numpy as np
d, outf = sys.argv[1:3]
ARMS = dict(F32='P60F32', U16='P60U16', U8='P60U8', U6='P60U6', U8N='P60U8N'); SUF = ['', 's10']
def load(t, suf):
    by, ng, cp = {}, {}, {}
    for l in open(f'{d}/pu_{t}{suf}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
    for l in open(f'{d}/{t}{suf}_pm.jsonl'): r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, suf, len(by))
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids]); return f(by) * 100, f(ng), f(cp) * 100, ids
se = lambda x: x.std(ddof=1) / len(x) ** .5
A = {}
for k, t in ARMS.items():
    parts = [load(t, s) for s in SUF if os.path.exists(f'{d}/pu_{t}{s}.jsonl')]
    if parts: A[k] = dict(parts=parts, m=[np.mean([p[i] for p in parts], 0) for i in range(3)], ns=len(parts))
out = ['| arm | jobs (x4 seeds) | acc % ± SE | cap-hit % ± SE | mean n_gen ± SE |', '|---|---|---|---|---|']
for k, v in A.items(): out.append(f'| {k} | {v["ns"]} | {v["m"][0].mean():.1f} ± {se(v["m"][0]):.1f} | {v["m"][2].mean():.1f} ± {se(v["m"][2]):.1f} | {v["m"][1].mean():.0f} ± {se(v["m"][1]):.0f} |')
out += ['', '| contrast (differs: see 2x2 note (U8-U8N: PW queue only; U16-U8N: width only, both no PW; others: width, U8/U6 with PW vs U16/U8N without); same: W4, K3, items, cap, seeds) | acc pt ± SE (8 seeds) | z | seeds 6-9 | seeds 10-13 | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|---|---|']
for a, b in [('U16', 'F32'), ('U8', 'F32'), ('U6', 'F32'), ('U8', 'U16'), ('U8N', 'F32'), ('U8', 'U8N'), ('U16', 'U8N')]:
    if a in A and b in A:
        n = min(A[a]['ns'], A[b]['ns']); x = np.mean([A[a]['parts'][i][0] - A[b]['parts'][i][0] for i in range(n)], 0)
        c = np.mean([A[a]['parts'][i][2] - A[b]['parts'][i][2] for i in range(n)], 0); g = np.mean([A[a]['parts'][i][1] - A[b]['parts'][i][1] for i in range(n)], 0)
        per = [(lambda y: f'{y.mean():+.1f} ± {se(y):.1f}')(A[a]['parts'][i][0] - A[b]['parts'][i][0]) for i in range(n)] + ['-'] * (2 - n)
        out.append(f'| {a} − {b} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {per[0]} | {per[1]} | {c.mean():+.1f} ± {se(c):.1f} | {g.mean():+.0f} ± {se(g):.0f} |')
out += ['', '2x2 (width x PW queue): U16P (16 bit + PW) is not realizable: the codec has no 16-bit GGA code, 16 = fp16 pivot head without queue; PW needs a GGA residual to hold. Cells: U8 (8, PW), U8N (8, no PW), U16 (16, no PW).']
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))
