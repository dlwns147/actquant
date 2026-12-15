"""p12 step 0: relation between E-0118 A1 head cost sums and measured full-window JSD excess (E-0136 p1/p2 plans). Runs in aqrl_main (CPU)."""
import torch, json, numpy as np, re
C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False); W = [int(x) for x in C['widths']]; cost = C['cost'].numpy().astype(float)
print(W, cost.shape, cost.sum(0))
names = C['names']; H = C['H']
def bits_of(f):
    P = torch.load(f, map_location='cpu', weights_only=False)['plan']; out = []
    for nm in names: out += [int(x) for x in P[nm][0]]
    return np.array(out)
def psum(b): return sum(cost[i, W.index(w)] for i, w in enumerate(b))
import glob
res = {}
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0136/plans2/plan_*.pt')) + sorted(glob.glob('/SSD/actquant_rloop/E-0136/plans/plan_G*.pt')) + ['/SSD/actquant_rloop/E-0118/plans/plan_S9.pt', '/SSD/actquant_rloop/E-0118/plans/plan_S20.pt', '/SSD/actquant_rloop/E-0118/plans/plan_S30.pt', '/SSD/actquant_rloop/E-0118/plans/plan_S15.pt']:
    try: b = bits_of(f)
    except Exception as e: print(f, 'ERR', e); continue
    print(f.split('/')[-2] + '/' + f.split('/')[-1], 'A1sum %.5g' % psum(b))
