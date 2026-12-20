"""E-0178 held-out exchange-ordering check. RUN ONLY AFTER alloc178.json (frozen exchanges + allocations, sha256 recorded) exists: it reads the 'held' traces' replay (and S178_held.json for B2).
For the three frozen exchanges and for ALL same-layer byte-neutral HX1017 donor(3->2)/recipient(2->3) pairs: sign of the held-out measured delta (B1 endpoint price / flat mean / S-weighted) vs the sign predicted by
Eq. 8 (calib152), by the fit-table price. Reports per-exchange rows and pairwise sign agreement.  usage: heldcheck178.py --rep DIR --split S --alloc alloc178.json --out DIR [--S S178_held.json]"""
import sys, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--rep', required=True); p.add_argument('--split', required=True); p.add_argument('--alloc', required=True); p.add_argument('--out', required=True); p.add_argument('--S', default='')
p.add_argument('--costfit', required=True); p.add_argument('--calib', default='/SSD/actquant_rloop/E-0128/p52/calib152.npz'); p.add_argument('--hx', default='/SSD/actquant_rloop/E-0172/plans/HX1017.pt')
a = p.parse_args(); import torch
sp = json.load(open(a.split))['traces']; ks = [t['k'] for t in sp if t['role'] == 'held']
Es, Ls, Fs = [], [], []
for k in ks:
    E = np.zeros((768, 5)); Lt = np.zeros((768, 5)); F = np.zeros((768, 5))
    for j in range(24):
        e = np.load(f'{a.rep}/t{k}_L{j}.npz')['err'].astype(np.float64); E[j * 32:(j + 1) * 32] = e[:, :4].mean((0, 1)).T; Lt[j * 32:(j + 1) * 32] = e[:, 4:].mean((0, 1)).T; F[j * 32:(j + 1) * 32] = e.mean((0, 1)).T
    Es.append(E); Ls.append(Lt); Fs.append(F)
E, Lm, F = np.mean(Es, 0), np.mean(Ls, 0), np.mean(Fs, 0); held = dict(B1=np.maximum(0.0, Lm + 176 * (Lm - E) / 256), flat=F)
S = np.array(json.load(open(a.S))['S']) if a.S else None
if S is not None: held['B2'] = F * np.repeat(S, 32)[:, None]
fit = np.load(a.costfit); C7 = np.load(a.calib)['cost'].astype(float)
d = torch.load(a.hx, map_location='cpu', weights_only=False); hx = np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
def dp(c, x, y): return (c[x, 0] + c[y, 1]) - (c[x, 1] + c[y, 0])
al = json.load(open(a.alloc)); out = dict(exchanges={}, pairs={})
for nm, e in al['exchanges'].items():
    x, y = e['donor'], e['recipient']; r = dict(donor=x, recipient=y, eq8=dp(C7, x, y), fit_B1=dp(fit['B1'], x, y), fit_flat=dp(fit['B1c'], x, y), held_B1=dp(held['B1'], x, y), held_flat=dp(held['flat'], x, y))
    if S is not None: r.update(held_B2=dp(held['B2'], x, y), fit_B2=dp(fit['B2'], x, y) if 'B2' in fit.files else None, fit_unit=dp(fit['B2c'], x, y) if 'B2c' in fit.files else None)
    sg = lambda v: int(np.sign(v)); r['sign_agree_B1_vs_held_B1'] = sg(r['fit_B1']) == sg(r['held_B1']); r['sign_agree_eq8_vs_held_B1'] = sg(r['eq8']) == sg(r['held_B1']); out['exchanges'][nm] = r
# pairwise panel: all same-layer (3->2 donor, 2->3 recipient) pairs of HX1017; agreement of the fit sign with the held-out sign, per method
ag = {'B1': [], 'eq8': [], 'flat': []}
for l in range(24):
    ds = [h for h in range(l * 32, (l + 1) * 32) if hx[h] == 3]; rs = [h for h in range(l * 32, (l + 1) * 32) if hx[h] == 2]
    for x in ds:
        for y in rs:
            t = np.sign(dp(held['B1'], x, y)); ag['B1'].append(np.sign(dp(fit['B1'], x, y)) == t); ag['eq8'].append(np.sign(dp(C7, x, y)) == t); ag['flat'].append(np.sign(dp(fit['B1c'], x, y)) == t)
out['pairs'] = {k: dict(n=len(v), agree=float(np.mean(v)) if v else None) for k, v in ag.items()}; out['truth'] = 'held-out B1 endpoint price delta'
json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))
