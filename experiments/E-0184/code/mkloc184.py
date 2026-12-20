"""E-0184 Exp 2 step 0 (localisation of the ONGOING-quantisation effect) spec for br184b.py. Per history x point, forced rows (W tokens of the original
continuation, per-step KL to the fp32 reference row):
 Q history (rescue): R0f (quantised), R1f (full fp32 = KL reference), R5f (stopq on all GDN layers),
   Sj = stopq@j (only layer j stops being quantised from t_b; the others keep the DB7 codec)        j = 0..23
   Oj = stopq on all layers except j                                                                   j = 0..23
   G_late = stopq@20-23, G_B2 = stopq@8,11,14,17,20-23 (prespecified candidate loci, coordinator input from E-0183)
 F history (harm): H0f (fp32 = KL reference), H5f (reencode on all layers: quantised from t_b), Qj = reencode@j, Pj = reencode on all but j,
   G_late / G_B2 = reencode@group.
usage: mkloc184.py PANEL OUT.json --groups h00:1,... [--W 512] [--NL 24] [--free K L]"""
import json, argparse
GROUPS = dict(Glate=[20, 21, 22, 23], GB2=[8, 11, 14, 17, 20, 21, 22, 23])
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('out'); p.add_argument('--groups', required=True); p.add_argument('--W', type=int, default=512); p.add_argument('--NL', type=int, default=24)
a = p.parse_args(); P = {h['hid']: h for h in json.load(open(a.panel))}; rows = []
for gp in a.groups.split(','):
    hid, pi = gp.split(':'); h = P[hid]; pi = int(pi); t = h['points'][pi]; g = f'{hid}p{pi}_'; Q = h['stratum'] != 'FH'
    base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t, after='forced', seed=184000, n_end=min(t + a.W, len(h['hist'])))
    ref = g + ('R1f' if Q else 'H0f'); act = 'stopq' if Q else 'reencode'; kind = 'Q' if Q else 'F'
    def row(name, k, acts): return dict(base, rid=g + name, kind=k, actions=acts, klref=ref, meta=dict(hid=hid, point=pi, stratum=h['stratum'], task=h['task'], arm=name, row='forced'))
    allL = list(range(a.NL)); J = lambda L: ','.join(str(i) for i in L)
    if Q: rows += [row('R0f', 'Q', []), row('R1f', 'F', []), row('R5f', 'Q', ['stopq'])]
    else: rows += [row('H0f', 'F', []), row('H5f', 'F', ['reencode'])]
    for j in allL:
        rows.append(row(('S' if Q else 'Q') + str(j), kind, [f'{act}@{j}']))
        rows.append(row(('O' if Q else 'P') + str(j), kind, [f'{act}@' + J([i for i in allL if i != j])]))
    for gn, L in GROUPS.items(): rows.append(row(gn, kind, [f'{act}@' + J(L)]))
    rows.append(row('CHKall', kind, [f'{act}@' + J(allL)]))      # must equal R5f / H5f bitwise (per-layer path check)
json.dump(dict(rows=rows), open(a.out, 'w')); print(len(rows), 'rows')
