"""E-0184 Exp 2 confirmation (binding, check c1): paired FREE full-cap rows at p1 for the layer group J nominated by the forced-KL sweep,
with the all-layer controls in the SAME job (common MF, common random numbers).
 Q history (rescue): R0 (quantised), RJ = stopq@J, Rall = stopq on all layers (= Exp 1 R5), optional extra groups RG = stopq@G
 F history (harm):   H0 (fp32),      HJ = reencode@J, Hall = reencode on all layers (= Exp 1 H5), optional HG = reencode@G
 K free rows per arm (seeds common to all arms of a group), n_end 16384. Decision (frozen before launch, prereg_conf.md):
 rescue(J) = nostop(R0) - nostop(RJ) >= 19.44 pp and harm(J) = nostop(HJ) - nostop(H0) >= 7.7 pp, both bootstrap CIs (over histories) excluding 0.
usage: mkconf184.py PANEL OUTDIR --J 20,21,22,23 [--extra Glate=20,21,22,23;GB2=8,...] [--K 2] [--point 1] [--rows 330] [--NL 24]"""
import json, argparse, os, hashlib
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('outdir'); p.add_argument('--J', required=True); p.add_argument('--extra', default='')
p.add_argument('--K', type=int, default=2); p.add_argument('--point', type=int, default=1); p.add_argument('--rows', type=int, default=330); p.add_argument('--NL', type=int, default=24); p.add_argument('--hids', default='')
a = p.parse_args(); P = json.load(open(a.panel)); os.makedirs(a.outdir, exist_ok=True)
L = lambda s: [int(x) for x in s.split(',')]; S = lambda l: ','.join(map(str, l))
G = dict(J=L(a.J), all=list(range(a.NL)))
for kv in filter(None, a.extra.split(';')): n, v = kv.split('='); G[n] = L(v)
groups = []
for h in P:
    if a.hids and h['hid'] not in a.hids.split(','): continue
    t = h['points'][a.point]; g = f"{h['hid']}p{a.point}_"; Q = h['stratum'] != 'FH'
    base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t, after='free', n_end=16384, klref=None)
    arms = [('R0' if Q else 'H0', 'Q' if Q else 'F', [])] + [(('R' if Q else 'H') + n, 'Q' if Q else 'F', [('stopq@' if Q else 'reencode@') + S(l)]) for n, l in G.items()]
    rows = []
    for an, kind, acts in arms:
        for k in range(a.K):
            rows.append(dict(base, rid=g + an + f's{k}', kind=kind, actions=acts, seed=184500 + 1000 * a.point + k,
                             meta=dict(hid=h['hid'], point=a.point, stratum=h['stratum'], task=h['task'], arm=an, row='free', k=k, full=True, layers=acts[0].split('@')[1] if acts else '')))
    groups.append(rows)
jobs, cur = [], []
for gr in groups:
    if sum(map(len, cur)) + len(gr) > a.rows: jobs.append(cur); cur = []
    cur.append(gr)
if cur: jobs.append(cur)
man = []
for i, job in enumerate(jobs):
    rows = [r for gr in job for r in gr]; fn = f'{a.outdir}/conf_{i:02d}.json'; json.dump(dict(rows=rows), open(fn, 'w'))
    man.append(dict(job=f'conf_{i:02d}', rows=len(rows), groups=len(job), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
json.dump(dict(groups=G, K=a.K, point=a.point, jobs=man), open(f'{a.outdir}/conf_manifest.json', 'w'), indent=1); print(man)
