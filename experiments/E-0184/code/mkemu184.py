"""E-0184 Exp 2 decomposition spec for br184c.py (per-step state-codec emulator on mode-0 rows), at point p (default p1), on the given layers (default all 24).
 Q history (rescue): R0 (deployed DB7), R1 (fp32; forced = KL reference), R5 (stopq: exact from t_b), EN/ED/EL/ER = stopq + emulator near / dith / lost / rmask from t_b
 F history (harm):   H0 (fp32; forced = KL reference), H5 (reencode: deployed DB7 from t_b), EN/ED/EL/ER = exact state + emulator from t_b
 per arm: one forced row (W tokens of the history, KL to the reference) + K free rows (seeds common to all arms of a group; n_end 16384 or t_b + L).
 Validation (prereg_emu.md): EN must reproduce the deployed arm (R0 / H5) before ED / EL are read.
usage: mkemu184.py PANEL OUTDIR --hids h00,h01 [--point 1] [--K 2] [--W 512] [--L 0 (=full cap)] [--layers 0,...,23] [--rows 330] [--tag emu]"""
import json, argparse, os, hashlib
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('outdir'); p.add_argument('--hids', required=True)
p.add_argument('--point', type=int, default=1); p.add_argument('--K', type=int, default=2); p.add_argument('--W', type=int, default=512); p.add_argument('--L', type=int, default=0)
p.add_argument('--layers', default=','.join(map(str, range(24)))); p.add_argument('--rows', type=int, default=330); p.add_argument('--tag', default='emu')
p.add_argument('--arms', default='EN:near,ED:dith,EL:lost,ER:rmask', help='NAME:op[:alpha],...')
a = p.parse_args(); P = {h['hid']: h for h in json.load(open(a.panel))}; os.makedirs(a.outdir, exist_ok=True)
LY = [int(x) for x in a.layers.split(',')]; groups = []
for hid in a.hids.split(','):
    h = P[hid]; t = h['points'][a.point]; g = f"{hid}p{a.point}_"; Q = h['stratum'] != 'FH'
    EA = [x.split(':') for x in a.arms.split(',')]
    emu = lambda e: dict(layers=LY, op=e[1], seed=184, **({'alpha': float(e[2])} if len(e) > 2 else {}))
    if Q: arms = [('R0', 'Q', [], None), ('R1', 'F', [], None), ('R5', 'Q', ['stopq'], None)] + [(e[0], 'Q', ['stopq'], emu(e)) for e in EA]
    else: arms = [('H0', 'F', [], None), ('H5', 'F', ['reencode'], None)] + [(e[0], 'F', [], emu(e)) for e in EA]
    ref = g + ('R1f' if Q else 'H0f'); base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t)
    meta = dict(hid=hid, point=a.point, stratum=h['stratum'], task=h['task']); rows = []
    for an, kind, acts, e in arms:
        x = dict(base, kind=kind, actions=acts)
        if e: x['emu'] = e
        rows.append(dict(x, rid=g + an + 'f', after='forced', seed=184000, n_end=min(t + a.W, len(h['hist'])), klref=ref, meta=dict(meta, arm=an, row='forced')))
        if an == 'R1': continue                                      # R1 free = Exp 1 (not repeated)
        for k in range(a.K):
            ne = 16384 if a.L == 0 else t + a.L
            rows.append(dict(x, rid=g + an + f's{k}', after='free', seed=184700 + 1000 * a.point + k, n_end=ne, klref=None, meta=dict(meta, arm=an, row='free', k=k, full=ne == 16384)))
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
json.dump(dict(layers=LY, K=a.K, point=a.point, W=a.W, L=a.L, jobs=man), open(f'{a.outdir}/{a.tag}_manifest.json', 'w'), indent=1); print(man)
