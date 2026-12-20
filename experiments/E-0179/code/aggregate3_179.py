"""E-0179 S4 aggregate (CPU).  Reads rep3/ (rep3_179.py --rtn2) + grad3/ (grad3_179.py) and writes to --out (agg3/):
  raw_t{k}.npz : proj5 (label gradient g5 = dlog p(y_{t+1})), proj6..proj9 (4 teacher draws, T=1, no top-k/p) [24, nR, 6, 32] (width axis 2q,3,4,6,8,2n), err, nrm, gnorm (=|g5|), tpos,
                 feat_draws [nR,4], feat_lp_draw [nR,4], feat_lp_label, feat_entropy, feat_p_close, feat_label
  cost3.npz    : c5 = mean_reads proj5^2 ; cF = mean_reads (1/4) sum_{k=6..9} proj_k^2 (unbiased Fisher estimate d^T F d) ; both [768,6]; per-trace c5_t{k}, cF_t{k}
  plan_sums3.json : plan sums C5, CF (2q/2n pricing) and Eq. 8.  No accuracy / cap data touched.
usage: aggregate3_179.py --rep rep3 --grad grad3 --traces 0,..,11 --out agg3"""

import argparse, json, hashlib, glob, os
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument('--rep', required=True); p.add_argument('--grad', required=True); p.add_argument('--traces', required=True); p.add_argument('--out', required=True)
p.add_argument('--calib', default='/SSD/actquant_rloop/E-0128/p52/calib152.npz')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); TR = [int(x) for x in a.traces.split(',')]; LAB = ['2q', '3', '4', '6', '8', '2n']
S = np.zeros((2, 24, 6, 32)); n = 0; per = {}
for k in TR:
    g = torch.load(f'{a.grad}/grad_t{k}.pt', map_location='cpu', weights_only=False); nR = len(g['pos'])
    P = np.zeros((5, 24, nR, 6, 32), np.float32); E = np.zeros((24, nR, 6, 32), np.float32); N = np.zeros((24, nR, 32), np.float32); GN = np.zeros((24, nR), np.float32); tp0 = None
    for j in range(24):
        z = np.load(f'{a.rep}/t{k}_L{j}.npz'); assert list(z['labels']) == LAB; m = (z['tpos'] >= 0).reshape(-1); assert int(m.sum()) == nR, (k, j, m.sum(), nR)
        tpos = z['tpos'].reshape(-1)[m]; assert (tpos == g['pos'].numpy()).all(), 'read positions differ'
        for i, nm in enumerate(('proj5', 'proj6', 'proj7', 'proj8', 'proj9')): P[i, j] = z[nm].reshape(-1, 6, 32)[m]
        e5 = z['err'].reshape(-1, 5, 32)[m]; E[j] = np.concatenate([e5, z['rtn2'].reshape(-1, 1, 32)[m]], 1); N[j] = z['nrm'].reshape(-1, 32)[m]; GN[j] = z['gnorm'].reshape(-1)[m]
    feats = {f'feat_{nm}': v.numpy() for nm, v in g['features'].items()}
    np.savez_compressed(f'{a.out}/raw_t{k}.npz', proj5=P[0], proj6=P[1], proj7=P[2], proj8=P[3], proj9=P[4], err=E, nrm=N, gnorm=GN, tpos=g['pos'].numpy(), labels=np.array(LAB), T=g['T'], **feats)
    Q = P.astype(np.float64) ** 2; s = np.stack([Q[0].sum(1), Q[1:].sum(0).sum(1) / 4.0]); S += s; n += nR; per[k] = s / nR
def heads(x): return x.transpose(0, 1, 3, 2).reshape(2, 768, 6)
C = heads(S / n); out = dict(c5=C[0], cF=C[1])
for k, v in per.items():
    h = heads(v)
    out[f'c5_t{k}'] = h[0]; out[f'cF_t{k}'] = h[1]
np.savez(f'{a.out}/cost3.npz', labels=np.array(LAB), traces=np.array(TR), n_reads=n, **out)
cz = np.load(a.calib); E8 = cz['cost'].astype(float); WA = [int(x) for x in cz['widths']]
def plan_bits(f):
    d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][kk][0].numpy() for kk in sorted(d['plan'])]).astype(int)
files = [f'/SSD/actquant_rloop/E-0172/plans/{x}.pt' for x in ('HX1017', 'DB7')] + sorted(glob.glob('/SSD/actquant_rloop/E-0177/plans/*.pt')) + sorted(glob.glob('/SSD/actquant_rloop/E-0172/plans/R6*.pt') + glob.glob('/SSD/actquant_rloop/E-0172/plans/G7*.pt'))
plans = {}; ar = np.arange(768); cols = {2: (0, 5), 3: 1, 4: 2, 6: 3, 8: 4}
for f in files:
    tag = f.split('/')[-3] + '/' + os.path.basename(f)[:-3]; b = plan_bits(f); d = dict(mean_bits=float(b.mean()))
    for mode, two in (('quad', 0), ('nearest', 5)):
        ci = np.array([cols[x][0] if x == 2 and two == 0 else (two if x == 2 else cols[x]) if x in cols else -1 for x in b])
        for i, nm_ in enumerate(('C5', 'CF')): d[f'{nm_}_{mode}'] = float(np.where(ci >= 0, C[i][ar, np.maximum(ci, 0)], 0.0).sum())       # widths 16/32 -> 0
    d['Eq8'] = float(E8[ar, [WA.index(x) for x in b]].sum()); plans[tag] = d
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
json.dump(dict(traces=TR, n_reads_total=n, labels=LAB, plans=plans, note='C_k = sum_h mean_reads(proj_k^2) at the plan width; 16/32-bit heads cost 0; quad = 2-bit heads priced with the dithered 2q column, nearest = with 2n'), open(f'{a.out}/plan_sums3.json', 'w'), indent=1)
fl = sorted(glob.glob(f'{a.out}/*')); open(f'{a.out}/SHA256SUMS', 'w').write(''.join(f'{sha(f)}  {os.path.basename(f)}\n' for f in fl if not f.endswith('SHA256SUMS')))
print(open(f'{a.out}/SHA256SUMS').read()); print(json.dumps(plans, indent=1)[:1500])
