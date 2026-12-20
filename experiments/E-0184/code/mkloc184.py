"""E-0184 Exp 2 step 0 (localisation) spec for br184b.py: per Q history x point, forced rows (W tokens of the original continuation, KL to the full-fp32 row R1f):
  R0f (quantised), R1f (full fp32, source), R2f (all GDN layers restored to fp32, sustained),
  Lj  = only GDN layer j restored (f32_from:R1f@j, sustained; other layers stay quantised)       j = 0..23
  Xj  = all layers restored except j (f32_from:R1f@all-but-j)                                       j = 0..23
F history x point (harm): H0f (source), H1f (quantised source), Hq_j = F row with only layer j quantised state (q_from:H1f@j), Hx_j = all but j.
usage: mkloc184.py PANEL OUT.json --groups h00:1,... [--W 512] [--NL 24]"""
import json, argparse
p = argparse.ArgumentParser(); p.add_argument('panel'); p.add_argument('out'); p.add_argument('--groups', required=True); p.add_argument('--W', type=int, default=512); p.add_argument('--NL', type=int, default=24)
a = p.parse_args(); P = {h['hid']: h for h in json.load(open(a.panel))}; rows = []
for gp in a.groups.split(','):
    hid, pi = gp.split(':'); h = P[hid]; pi = int(pi); t = h['points'][pi]; g = f'{hid}p{pi}_'; Q = h['stratum'] != 'FH'
    base = dict(group=g[:-1], prompt_ids=h['prompt_ids'], hist=h['hist'], t_b=t, after='forced', seed=184000, n_end=min(t + a.W, len(h['hist'])))
    ref = g + ('R1f' if Q else 'H0f'); src = g + ('R1f' if Q else 'H1f'); act = 'f32_from' if Q else 'q_from'; kind = 'Q' if Q else 'F'
    def row(name, k, acts): return dict(base, rid=g + name, kind=k, actions=acts, klref=ref, meta=dict(hid=hid, point=pi, stratum=h['stratum'], task=h['task'], arm=name, row='forced'))
    if Q: rows += [row('R0f', 'Q', []), row('R1f', 'F', []), row('R2f', 'Q', [f'f32_from:{src}'])]
    else: rows += [row('H0f', 'F', []), row('H1f', 'Q', []), row('H2f', 'F', [f'q_from:{src}'])]
    allL = list(range(a.NL))
    for j in allL:
        rows.append(row(f'L{j}', kind, [f'{act}:{src}@{j}']))
        rows.append(row(f'X{j}', kind, [f'{act}:{src}@' + ','.join(str(i) for i in allL if i != j)]))
json.dump(dict(rows=rows), open(a.out, 'w')); print(len(rows), 'rows')
