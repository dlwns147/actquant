"""E-0121 p1 (3): the one cost scale. Whole plans measured by run121 trace mode (teacher A0 = bf16 KV + fp32 state; 32 calib traces, prompt 128,
1,920 replayed tokens; JSD on the 65-bucket partition, nats / token): KV plans with fp32 state (K2 / K3 / K4 / kv_mix25 / 30 / 35) and state plans
with bf16 KV (SPK = S-9 GGA@4+PW, S15, S20, S30, ALL16). Noise floor = REF16 (rotation only, no quantization) and A0 itself (= 0).
fit121b (replaces fit121's fit for the joint plans; decided after kvcal121 finished, before any vLLM anchor was read):
kvcal121 showed that each single-unit HF cost carries a floor of ~1e-4 nats that does not add up across units (one unit @4 b: 1.09e-4 mean;
all 64 units @4 b together: 4.6e-4, not 64 x 1.09e-4 = 6.9e-3). This is the bf16 'any change' floor: any perturbation in one layer
changes bf16 rounding downstream. A fit through the origin would read the 64-unit floor as signal and give beta about half its slope.
The joint cost needs only the slopes (every plan picks one width per unit, so a per-family constant does not change the argmin), so the
fits here are least squares WITH an intercept per family:  JSD_kv = beta x sum_u c_kv + c_kv0,  JSD_state = alpha x sum_h Eq8 + c_s0.
The origin fits (fit121) are kept in the output (alpha0 / beta0) for the record. Fallback to the origin fit (flagged) if a family has
< 3 anchors or a slope <= 0. Additivity across families: JSD(K3 + S20) vs JSD(K3) + JSD(S20).
usage: python fit121b.py <anchor dir> <kvcal121.pt> <calib118.pt> <E67 gga_plan.pt> <plans dir> <out.json>"""
import glob, json, sys
import numpy as np
import torch
d, kvf, cf, e67, pdir, out = sys.argv[1:7]
R = {}
for f in glob.glob(f'{d}/timing_*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if 'jsd_mean' in r: R[r['arm']] = r
K = torch.load(kvf, weights_only=False); kc = K['cost'].numpy()
C = torch.load(cf, weights_only=False); sc = C['cost'].numpy(); names = C['names']; SW = C['widths']
def kv_sum(W): return float(sum(kc[(l * 4 + h) * 2 + k, [2, 3, 4].index(int(W[l][h][k]))] for l in range(8) for h in range(4) for k in range(2)))
def st_sum(path):
    p = torch.load(path, map_location='cpu', weights_only=False)['plan']; assert sorted(p) == list(names), (sorted(p)[:3], names[:3])
    bits = torch.cat([p[n][0] for n in names]); return float(sum(sc[i, SW.index(int(b))] for i, b in enumerate(bits))), {int(b): int((bits == b).sum()) for b in bits.unique()}
uni = lambda b: [[[b, b] for _ in range(4)] for _ in range(8)]
KVP = {'K2': uni(2), 'K3': uni(3), 'K4': uni(4)}
for m in ('kv_mix25', 'kv_mix30', 'kv_mix35'):
    KVP[m] = json.load(open(f'{pdir}/{m}.json'))['W']
STP = {'SPK': e67, 'S15': f'{pdir}/plan_S15.pt', 'S20': f'{pdir}/plan_S20.pt', 'S30': f'{pdir}/plan_S30.pt', 'ALL16': f'{pdir}/plan_ALL16.pt'}
kx, ky, kn, sx, sy, sn = [], [], [], [], [], []
rows = []
for nm, W in KVP.items():
    a = f'{nm}T'
    if a in R: x = kv_sum(W); kx.append(x); ky.append(R[a]['jsd_mean']); kn.append(nm); rows.append(dict(plan=nm, family='kv', sum_cost=x, jsd=R[a]['jsd_mean'], dnll=R[a]['dnll_mean'], top1=R[a]['top1_agree'], by_pos=R[a]['jsd_by_pos']))
for nm, pth in STP.items():
    a = f'{nm}T'
    if a in R: x, h = st_sum(pth); sx.append(x); sy.append(R[a]['jsd_mean']); sn.append(nm); rows.append(dict(plan=nm, family='state', sum_cost=x, hist=h, jsd=R[a]['jsd_mean'], dnll=R[a]['dnll_mean'], top1=R[a]['top1_agree'], by_pos=R[a]['jsd_by_pos']))
def fit(x, y):
    x, y = np.array(x), np.array(y); k = float((x * y).sum() / (x * x).sum()); res = y - k * x
    return k, float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()) if len(y) > 1 else None, [float(v) for v in y / x]
beta0, r2k0, rk = fit(kx, ky); alpha0, r2s0, rs = fit(sx, sy)
def fit1(x, y, k0, r0):
    x, y = np.array(x), np.array(y)
    if len(y) < 3: return k0, 0.0, r0, 'origin (fewer than 3 anchors)'
    k, c = np.polyfit(x, y, 1); res = y - (k * x + c); r2 = float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum())
    if k <= 0: return k0, 0.0, r0, 'origin (slope <= 0)'
    return float(k), float(c), r2, 'intercept'
beta, ck, r2k, how_k = fit1(kx, ky, beta0, r2k0); alpha, cs, r2s, how_s = fit1(sx, sy, alpha0, r2s0)
noise = {a: R[a]['jsd_mean'] for a in ('REF16T', 'A0J') if a in R}
add = None
if 'K3S20T' in R and 'K3T' in R and 'S20T' in R: add = dict(joint=R['K3S20T']['jsd_mean'], sum=R['K3T']['jsd_mean'] + R['S20T']['jsd_mean'])
o = dict(alpha=alpha, beta=beta, exchange_alpha_over_beta=alpha / beta, r2_kv=r2k, r2_state=r2s, intercept_kv=ck, intercept_state=cs, fit_kv=how_k, fit_state=how_s,
         alpha0=alpha0, beta0=beta0, exchange0=alpha0 / beta0, r2_kv0=r2k0, r2_state0=r2s0, ratio_kv=dict(zip(kn, rk)), ratio_state=dict(zip(sn, rs)), noise=noise,
         additivity_K3_S20=add, rows=rows, hf_whole=K.get('whole'), definition=__doc__)
json.dump(o, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in o.items() if k not in ('rows', 'definition')}, indent=None))
for r in rows: print(r['family'], r['plan'], f"sum {r['sum_cost']:.4g} jsd {r['jsd']:.4g} dnll {r['dnll']:.4g} top1 {r['top1']:.4f}")
