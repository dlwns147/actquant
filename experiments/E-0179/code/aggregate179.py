"""E-0179 aggregate (CPU).  c1/c2 [768 heads, 5 widths] = mean over ALL reads (pooled over the given traces) of proj^2 / proj2^2 (head index = layer*32 + head, widths 2,3,4,6,8),
plus per-trace means, mean p_close at read tokens per trace, and plan-level sums C(plan) = sum_h c_h(b_h) for c1, c2 and the existing Eq. 8 cost (calib152.npz['cost']).
Looks at NO accuracy / cap-rate numbers.  usage: aggregate179.py --rep DIR --grad DIR --traces 0,1,2 --out DIR"""
import argparse, json, hashlib, glob, os, sys
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument('--rep', required=True); p.add_argument('--grad', required=True); p.add_argument('--traces', required=True); p.add_argument('--out', required=True)
p.add_argument('--calib', default='/SSD/actquant_rloop/E-0128/p52/calib152.npz'); p.add_argument('--plans', default='')
a = p.parse_args(); WL = [2, 3, 4, 6, 8]; os.makedirs(a.out, exist_ok=True)
TR = [int(x) for x in a.traces.split(',')]
sum1 = np.zeros((24, 5, 32)); sum2 = np.zeros((24, 5, 32)); n = 0; per = {}; pc = {}
for k in TR:
    s1 = np.zeros((24, 5, 32)); s2 = np.zeros((24, 5, 32)); nk = None
    for j in range(24):
        z = np.load(f'{a.rep}/t{k}_L{j}.npz'); m = z['tpos'] >= 0; pr, pr2 = z['proj'][m], z['proj2'][m]       # [n_reads, 5, 32]
        assert (z['tpos'][m] > 0).all() and list(z['widths']) == WL
        s1[j] = (pr.astype(np.float64) ** 2).sum(0); s2[j] = (pr2.astype(np.float64) ** 2).sum(0)
        if nk is None: nk = int(m.sum())
        assert nk == int(m.sum()), (k, j)
    g = torch.load(f'{a.grad}/grad_t{k}.pt', map_location='cpu', weights_only=False); pcl = g['p_close'][:nk].numpy()
    assert g['pos'][:nk].tolist() == np.load(f'{a.rep}/t{k}_L0.npz')['tpos'][np.load(f'{a.rep}/t{k}_L0.npz')['tpos'] >= 0].tolist()
    sum1 += s1; sum2 += s2; n += nk; per[k] = dict(n_reads=nk, c1=(s1 / nk), c2=(s2 / nk)); pc[k] = dict(mean=float(pcl.mean()), max=float(pcl.max()), n_reads=nk)
def heads(x): return x.transpose(0, 2, 1).reshape(768, 5)           # [24,5,32] -> [layer*32+head, width]
c1 = heads(sum1 / n); c2 = heads(sum2 / n)
np.savez(f'{a.out}/cost179.npz', c1=c1, c2=c2, widths=np.array(WL), traces=np.array(TR), n_reads=n, **{f'c1_t{k}': heads(v['c1']) for k, v in per.items()}, **{f'c2_t{k}': heads(v['c2']) for k, v in per.items()})
def plan_bits(f):
    d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
cz = np.load(a.calib); E8 = cz['cost'].astype(float); WA = [int(x) for x in cz['widths']]; assert E8.shape == (768, len(WA)) and WA[:5] == WL, (E8.shape, WA)
Z = np.zeros((768, len(WA) - 5)); c1x = np.concatenate([c1, Z], 1); c2x = np.concatenate([c2, Z], 1)   # widths 16/32 (if a plan holds any): no quantized state -> cost 0 for c1/c2 (same as Eq. 8's own 32 column)
files = [f'/SSD/actquant_rloop/E-0172/plans/{x}.pt' for x in ('HX1017', 'DB7')] + sorted(glob.glob('/SSD/actquant_rloop/E-0177/plans/*.pt')) + sorted(glob.glob('/SSD/actquant_rloop/E-0172/plans/R6*.pt') + glob.glob('/SSD/actquant_rloop/E-0172/plans/G7*.pt') + glob.glob('/SSD/actquant_rloop/E-0177/plans/R6*.pt'))
if a.plans: files += a.plans.split(',')
seen = set(); out = {}
for f in files:
    if f in seen: continue
    seen.add(f); b = plan_bits(f); tag = f.split('/')[-3] + '/' + os.path.basename(f)[:-3]
    if b.shape != (768,) or not set(np.unique(b).tolist()) <= set(WA): out[tag] = dict(error=f'bits shape {b.shape}, values {sorted(set(b.tolist()))}'); continue
    col = np.array([WA.index(x) for x in b]); ar = np.arange(768)
    out[tag] = dict(C1=float(c1x[ar, col].sum()), C2=float(c2x[ar, col].sum()), Eq8=float(E8[ar, col].sum()), mean_bits=float(b.mean()), hist={int(w): int((b == w).sum()) for w in WA})
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
res = dict(traces=TR, n_reads_total=n, p_close_read_mean=pc, plans=out, table_file=f'{a.out}/cost179.npz', table_sha256=sha(f'{a.out}/cost179.npz'),
           note='c = pooled mean of proj^2 over all reads of all listed traces; head index = layer*32+head; widths 2,3,4,6,8')
json.dump(res, open(f'{a.out}/plan_sums179.json', 'w'), indent=1); res['plan_sums_sha256'] = sha(f'{a.out}/plan_sums179.json')
open(f'{a.out}/SHA256SUMS', 'w').write(f"{res['table_sha256']}  cost179.npz\n{res['plan_sums_sha256']}  plan_sums179.json\n"); print(json.dumps(res, indent=1))
