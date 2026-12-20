"""E-0184 Exp 1 jobs (frozen design; see results/exp1/prereg.md):
 LONG jobs (16,384 steps): every history x point p0 (t=1) and p1 (t=1024): 5 forced rows (W=512) + 5 free full-cap rows (seed k=0, n_end 16384) + 2 exp0 twins (original RNG, n_end t+1024);
                           p2/p3 of the prespecified full-cap subset (panel index % 4 == 0): 5 free full-cap rows (k=0) + their action source row.
 SHORT jobs (max t_b + 1024 steps): every history x p2, p3: 5 forced rows + 5 arms x K screening rows (seeds k=1..K, n_end t+1024) + 2 exp0 twins.
Groups are kept whole inside one job (common MF, common random numbers). Jobs are packed by end step.
usage: mkjobs184.py PANEL OUTDIR [--K 3] [--rows 330]"""
import json, sys, argparse, os, hashlib
sys.path.insert(0, os.path.dirname(__file__))
from mkspec184 import rows_for
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('outdir'); p.add_argument('--K', type=int, default=3); p.add_argument('--rows', type=int, default=330)
a = p.parse_args(); P = json.load(open(a.panel)); os.makedirs(a.outdir, exist_ok=True)
LONG, SHORT = [], []
for h in P:
    for pi in (0, 1):
        g = rows_for(h, pi, 1, 512, 1024, True, True)
        for r in g:
            if r['meta']['row'] == 'free': r['n_end'] = 16384; r['meta']['full'] = True
        LONG.append(g)
    for pi in (2, 3):
        g = rows_for(h, pi, a.K + 1, 512, 1024, False, True)
        srt = [r for r in g if not (r['meta']['row'] == 'free' and r['meta']['k'] == 0)]
        SHORT.append(srt)
        if h['fullcap']:
            fl = [dict(r, n_end=16384, meta=dict(r['meta'], full=True)) for r in g if r['meta']['row'] == 'free' and r['meta']['k'] == 0]
            need = {x.split(':')[1] for r in fl for x in r['actions'] if ':' in x}
            src = [dict(r, klref=None) for r in g if r['rid'] in need]
            LONG.append(src + fl)


def pack(groups, cap, key):
    groups = sorted(groups, key=key); jobs, cur = [], []
    for g in groups:
        if sum(len(x) for x in cur) + len(g) > cap: jobs.append(cur); cur = []
        cur.append(g)
    if cur: jobs.append(cur)
    return jobs


man = []
for kind, gs in (('L', LONG), ('S', SHORT)):
    for i, job in enumerate(pack(gs, a.rows, key=lambda g: max(r['n_end'] for r in g))):
        rows = [r for g in job for r in g]; fn = f'{a.outdir}/exp1_{kind}{i:02d}.json'
        json.dump(dict(rows=rows), open(fn, 'w'))
        man.append(dict(job=f'exp1_{kind}{i:02d}', rows=len(rows), groups=len(job), steps=max(r['n_end'] for r in rows), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
json.dump(man, open(f'{a.outdir}/exp1_manifest.json', 'w'), indent=1)
for m in man: print(m)
print('row-steps', sum(m['rows'] * m['steps'] for m in man))
