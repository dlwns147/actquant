"""E-0178 prices -> DP -> frozen allocations and exchanges (runs on CPU; numpy + torch for plan files).
Tables [768 heads (layer*32 + head), 5 widths {2,3,4,6,8}] built ONLY from the 'cal' traces (split178.json) of rep178 outputs (t{k}_L{j}.npz) and, for B2, S178_cal.json (per-layer mean 1/r^2):
  B1  price = max(0, L + 176 (L - E)/256), E = mean of reads at lags 32..128 (4), L = mean of reads at lags 160..512 (12); E, L averaged over blocks, then traces equally, then the clip.
  B1c flat  = uniform mean of the same 16 reads.
  B2  price = S_l x flat;   B2c = 1 x flat  (identical numbers to B1c => identical allocation: reported as an exact tie).
DP = lib157.eq8_plan (menu {2,3,4,6,8}, 6,998,368 B incl. queue + 96 B metadata, largest solution <= REF, strict-improvement tie rule), same call for every table.
usage: dp178.py --rep DIR --split split178.json --out DIR [--S S178_cal.json] [--freeze]"""
import sys, os, json, argparse, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch
import lib157 as L
p = argparse.ArgumentParser(); p.add_argument('--rep', required=True); p.add_argument('--split', required=True); p.add_argument('--out', required=True); p.add_argument('--S', default=''); p.add_argument('--roles', default='cal')
p.add_argument('--hx', default='/SSD/actquant_rloop/E-0172/plans/HX1017.pt'); p.add_argument('--db7', default='/SSD/actquant_rloop/E-0172/plans/DB7.pt'); p.add_argument('--calib', default='/SSD/actquant_rloop/E-0128/p52/calib152.npz')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
WL = [2, 3, 4, 6, 8]; sp = json.load(open(a.split))['traces']


def tables(role):
    ks = [t['k'] for t in sp if t['role'] == role]; Es, Ls, Fs = [], [], []
    for k in ks:
        E = np.zeros((768, 5)); Lt = np.zeros((768, 5)); F = np.zeros((768, 5))
        for j in range(24):
            z = np.load(f'{a.rep}/t{k}_L{j}.npz'); e = z['err'].astype(np.float64)               # [blk, 16, 5, 32]
            E[j * 32:(j + 1) * 32] = e[:, :4].mean((0, 1)).T; Lt[j * 32:(j + 1) * 32] = e[:, 4:].mean((0, 1)).T; F[j * 32:(j + 1) * 32] = e.mean((0, 1)).T
        Es.append(E); Ls.append(Lt); Fs.append(F)
    E, Lm, F = np.mean(Es, 0), np.mean(Ls, 0), np.mean(Fs, 0)
    return dict(B1=np.maximum(0.0, Lm + 176 * (Lm - E) / 256), B1c=F, E=E, L=Lm, flat=F, traces=ks)


def alloc(c):
    b = L.eq8_plan(np.concatenate([c, np.zeros((768, 2))], 1)); return b                         # eq8_plan reads c7[:, :5]


def save_plan(name, b, base):
    tm = torch.load(base, map_location='cpu', weights_only=False); ks = sorted(tm['plan']); e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{a.out}/{name}.pt'; torch.save(e, f); return f, hashlib.sha256(open(f, 'rb').read()).hexdigest()


def plan_bits(f):
    d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)


fit = tables('cal'); S = None
if a.S: S = np.array(json.load(open(a.S))['S'], dtype=np.float64)                                      # [24]
cost = {'B1': fit['B1'], 'B1c': fit['B1c']}
if S is not None: cost['B2'] = fit['flat'] * np.repeat(S, 32)[:, None]; cost['B2c'] = fit['flat'].copy()
arms = {}
for nm, c in cost.items(): arms[nm] = alloc(c)
hx = plan_bits(a.hx); db7 = plan_bits(a.db7); C7 = np.load(a.calib)['cost'].astype(float)
rep = {}
for nm, b in arms.items():
    f, h = save_plan(nm, b, a.db7); rep[nm] = dict(file=f, sha256=h, bytes=L.by(b), hist={int(w): int((b == w).sum()) for w in np.unique(b)}, diff_DB7=int((b != db7).sum()), diff_HX1017=int((b != hx).sum()))
ties = [[x, y] for x in arms for y in arms if x < y and np.array_equal(arms[x], arms[y])]
ties += [[x, y] for x in arms for y in ('DB7', 'HX1017') if np.array_equal(arms[x], {'DB7': db7, 'HX1017': hx}[y])]
# ---- frozen exchanges (chosen from the fit table only; widths of HX1017: donor 3 -> 2, recipient 2 -> 3, same bytes)
def dprice(c, hd, hr): return (c[hd, 0] + c[hr, 1]) - (c[hd, 1] + c[hr, 0])                         # exchange: donor 3->2, recipient 2->3 ; negative = exchange lowers the DP sum
def head(l, h): return l * 32 + h
ex = {}
ex['B1_L17_H16_H27'] = dict(donor=head(17, 16), recipient=head(17, 27), note='HX1017: L17 H16 = 3 bits, H27 = 2 bits; exchange = H16 -> 2, H27 -> 3', hx_widths=[int(hx[head(17, 16)]), int(hx[head(17, 27)])])
ex['B2_L22_H12_H16'] = dict(donor=head(22, 12), recipient=head(22, 16), note='HX1017: L22 H12 = 3 bits, H16 = 2 bits; exchange = H12 -> 2, H16 -> 3', hx_widths=[int(hx[head(22, 12)]), int(hx[head(22, 16)])])
if S is not None:
    best = None
    d3 = np.where(hx == 3)[0]; r2 = np.where(hx == 2)[0]
    for d_ in d3:
        for r_ in r2:
            if d_ // 32 == r_ // 32: continue
            du = dprice(cost['B2c'], d_, r_); dw = dprice(cost['B2'], d_, r_)
            if du * dw < 0:
                m = min(abs(du), abs(dw))
                if best is None or m > best[0] or (m == best[0] and (d_, r_) < best[1]): best = (m, (int(d_), int(r_)))
    if best: ex['B2_cross_layer'] = dict(donor=best[1][0], recipient=best[1][1], note='byte-neutral cross-layer HX1017 pair (3->2 / 2->3) where unit-sensitivity and S-weighted prices disagree in sign, largest min(|d_unit|, |d_S|)', hx_widths=[int(hx[best[1][0]]), int(hx[best[1][1]])])
for nm, e in ex.items():
    d_, r_ = e['donor'], e['recipient']
    e['eq8_delta'] = float(dprice(C7, d_, r_)); e['B1_delta_fit'] = float(dprice(cost['B1'], d_, r_)); e['flat_delta_fit'] = float(dprice(cost['B1c'], d_, r_))
    if S is not None: e['B2_delta_fit'] = float(dprice(cost['B2'], d_, r_)); e['unit_delta_fit'] = float(dprice(cost['B2c'], d_, r_)); e['S_donor'] = float(S[d_ // 32]); e['S_recipient'] = float(S[r_ // 32])
out = dict(fit_traces=fit['traces'], arms=rep, exact_ties=ties, exchanges=ex, REF=L.REF)
json.dump(out, open(f'{a.out}/alloc178.json', 'w'), indent=1); np.savez(f'{a.out}/cost_fit.npz', **{k: v for k, v in cost.items()}, E=fit['E'], L=fit['L'])
print(json.dumps(out, indent=1)[:6000])
