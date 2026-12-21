"""E-0184 Exp 3 spec builder (br184q, Q rows only, B2T plan under quad). Per panelq item x point: arms (all Q rows):
 R0 (B2T quad), Rall = stopq on all 24 GDN layers, RJ = stopq@11,12,14, RL = stopq@20-23, RB2 = stopq@8,11,14,17,20-23 (the layers B2T puts entirely at 2 bit)
 K free rows per arm (seeds common to all arms of a group), n_end = min(16384, t_b + L) ; optional forced row per arm (W tokens, KL to none).
usage: mkqspec184.py PANELQ OUTDIR --points pB,pA [--K 4] [--L 4096] [--arms R0,Rall,RJ,RL,RB2] [--W 0] [--rows 250] [--tag q] [--hids z00,...]"""
import json, argparse, os, hashlib
A = dict(R0=[], Rall=['stopq'], RJ=['stopq@11,12,14'], RL=['stopq@20,21,22,23'], RB2=['stopq@8,11,14,17,20,21,22,23'])
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('outdir'); p.add_argument('--points', default='pB'); p.add_argument('--K', type=int, default=4)
p.add_argument('--L', type=int, default=4096); p.add_argument('--arms', default='R0,Rall,RJ,RL,RB2'); p.add_argument('--W', type=int, default=0)
p.add_argument('--rows', type=int, default=250); p.add_argument('--tag', default='q'); p.add_argument('--hids', default=''); p.add_argument('--seed0', type=int, default=184300)
a = p.parse_args(); P = json.load(open(a.panel)); os.makedirs(a.outdir, exist_ok=True); groups = []
for h in P:
    if a.hids and h['hid'] not in a.hids.split(','): continue
    for pn in a.points.split(','):
        if pn not in h['points']: continue
        t = h['points'][pn]; g = f"{h['hid']}{pn}_"; rows = []
        base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t, kind='Q', klref=None)
        meta = dict(hid=h['hid'], point=pn, stratum=h['stratum'], task='zebra', item=h['id'])
        for an in a.arms.split(','):
            if a.W: rows.append(dict(base, rid=g + an + 'f', actions=A[an], after='forced', seed=184000, n_end=min(t + a.W, len(h['hist'])), meta=dict(meta, arm=an, row='forced')))
            for k in range(a.K):
                ne = min(16384, t + a.L)
                rows.append(dict(base, rid=g + an + f's{k}', actions=A[an], after='free', seed=a.seed0 + k, n_end=ne, meta=dict(meta, arm=an, row='free', k=k, full=ne == 16384)))
        groups.append(rows)
jobs, cur = [], []
for gr in groups:
    if sum(map(len, cur)) + len(gr) > a.rows: jobs.append(cur); cur = []
    cur.append(gr)
if cur: jobs.append(cur)
man = []
for i, job in enumerate(jobs):
    rows = [r for gr in job for r in gr]; fn = f'{a.outdir}/{a.tag}_{i:02d}.json'; json.dump(dict(rows=rows), open(fn, 'w'))
    man.append(dict(job=f'{a.tag}_{i:02d}', rows=len(rows), groups=len(job), steps=max(r['n_end'] for r in rows), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
json.dump(dict(points=a.points, K=a.K, L=a.L, arms=a.arms, jobs=man), open(f'{a.outdir}/{a.tag}_manifest.json', 'w'), indent=1); print(man)
