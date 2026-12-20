"""E-0179 S1 aggregate (CPU).  Reads rep2/ (t{k}_L{j}.npz from rep2_179.py --rtn2) + grad2/ (grad_t{k}.pt) and writes to --out (agg2/):
  raw_t{k}.npz  : per trace, per read (read order = readpos179), everything needed to re-weight offline:
      proj1..proj4 [24, nR, 6, 32]  (g, g2=dlog p_close, g3=repeat-mass, g4=pivot-mass readouts; width axis = 2q,3,4,6,8,2n; head axis = head in layer)
      err [24,nR,6,32] = ||y_w,h - y32_h||^2 ; nrm [24,nR,32] = ||y32_h||^2 ; gnorm [24,nR] = |g_j,t| (g readout) ; tpos [nR]
      feat_<name> [nR] : p_close, rank, in_support, p_support, boundary, loop, tfrac, n_cand, rep_L, n_rep, rep_hit, p_rep, p_piv, tok
  cost2.npz     : c1..c4 [768,6] = pooled mean over all reads of all traces of proj_k^2 (head = layer*32+head), widths labels 2q,3,4,6,8,2n, per-trace c*_t{k}
  plan_sums2.json : plan sums C1..C4 for the S0 plan set, with 2-bit heads priced as 2q (quad, default) and as 2n (nearest), + Eq. 8
No accuracy / cap data touched.  usage: aggregate2_179.py --rep rep2 --grad grad2 --traces 0,..,11 --out agg2"""
import argparse, json, hashlib, glob, os
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument('--rep', required=True); p.add_argument('--grad', required=True); p.add_argument('--traces', required=True); p.add_argument('--out', required=True)
p.add_argument('--calib', default='/SSD/actquant_rloop/E-0128/p52/calib152.npz')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); TR = [int(x) for x in a.traces.split(',')]; LAB = ['2q', '3', '4', '6', '8', '2n']
S = np.zeros((4, 24, 6, 32)); n = 0; per = {}
for k in TR:
    g = torch.load(f'{a.grad}/grad_t{k}.pt', map_location='cpu', weights_only=False); nR = len(g['pos'])
    P = np.zeros((4, 24, nR, 6, 32), np.float32); E = np.zeros((24, nR, 6, 32), np.float32); N = np.zeros((24, nR, 32), np.float32); GN = np.zeros((24, nR), np.float32); tp0 = None
    for j in range(24):
        z = np.load(f'{a.rep}/t{k}_L{j}.npz'); assert list(z['labels']) == LAB; m = (z['tpos'] >= 0).reshape(-1); assert int(m.sum()) == nR, (k, j, m.sum(), nR)
        tpos = z['tpos'].reshape(-1)[m]; assert (tpos == g['pos'].numpy()).all(), 'read positions differ'
        for i, nm in enumerate(('proj', 'proj2', 'proj3', 'proj4')): P[i, j] = z[nm].reshape(-1, 6, 32)[m]
        e5 = z['err'].reshape(-1, 5, 32)[m]; E[j] = np.concatenate([e5, z['rtn2'].reshape(-1, 1, 32)[m]], 1); N[j] = z['nrm'].reshape(-1, 32)[m]; GN[j] = z['gnorm'].reshape(-1)[m]
    feats = {f'feat_{nm}': v.numpy() for nm, v in g['features'].items()}
    np.savez_compressed(f'{a.out}/raw_t{k}.npz', proj1=P[0], proj2=P[1], proj3=P[2], proj4=P[3], err=E, nrm=N, gnorm=GN, tpos=g['pos'].numpy(), labels=np.array(LAB), T=g['T'], **feats)
    s = (P.astype(np.float64) ** 2).sum(2); S += s; n += nR; per[k] = s / nR
def heads(x): return x.transpose(0, 1, 3, 2).reshape(4, 768, 6)
C = heads(S / n); out = {f'c{i + 1}': C[i] for i in range(4)}
for k, v in per.items():
    h = heads(v)
    for i in range(4): out[f'c{i + 1}_t{k}'] = h[i]
np.savez(f'{a.out}/cost2.npz', labels=np.array(LAB), traces=np.array(TR), n_reads=n, **out)
cz = np.load(a.calib); E8 = cz['cost'].astype(float); WA = [int(x) for x in cz['widths']]
def plan_bits(f):
    d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][kk][0].numpy() for kk in sorted(d['plan'])]).astype(int)
files = [f'/SSD/actquant_rloop/E-0172/plans/{x}.pt' for x in ('HX1017', 'DB7')] + sorted(glob.glob('/SSD/actquant_rloop/E-0177/plans/*.pt')) + sorted(glob.glob('/SSD/actquant_rloop/E-0172/plans/R6*.pt') + glob.glob('/SSD/actquant_rloop/E-0172/plans/G7*.pt'))
plans = {}; ar = np.arange(768); cols = {2: (0, 5), 3: 1, 4: 2, 6: 3, 8: 4}
for f in files:
    tag = f.split('/')[-3] + '/' + os.path.basename(f)[:-3]; b = plan_bits(f); d = dict(mean_bits=float(b.mean()))
    for mode, two in (('quad', 0), ('nearest', 5)):
        ci = np.array([cols[x][0] if x == 2 and two == 0 else (two if x == 2 else cols[x]) if x in cols else -1 for x in b])
        for i in range(4): d[f'C{i + 1}_{mode}'] = float(np.where(ci >= 0, C[i][ar, np.maximum(ci, 0)], 0.0).sum())       # widths 16/32 -> 0
    d['Eq8'] = float(E8[ar, [WA.index(x) for x in b]].sum()); plans[tag] = d
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
json.dump(dict(traces=TR, n_reads_total=n, labels=LAB, plans=plans, note='C_k = sum_h mean_reads(proj_k^2) at the plan width; 16/32-bit heads cost 0; quad = 2-bit heads priced with the dithered 2q column, nearest = with 2n'), open(f'{a.out}/plan_sums2.json', 'w'), indent=1)
fl = sorted(glob.glob(f'{a.out}/*')); open(f'{a.out}/SHA256SUMS', 'w').write(''.join(f'{sha(f)}  {os.path.basename(f)}\n' for f in fl if not f.endswith('SHA256SUMS')))
print(open(f'{a.out}/SHA256SUMS').read()); print(json.dumps(plans, indent=1)[:1500])
