import torch
W = torch.load('results/W.pt'); C = torch.load('cap/cap_a.pt', map_location='cpu'); R = len(C['layers'])
o = torch.load('results/h_DB7.pt')
G = {}
for j in range(24):
    lay = [C['layers'][r][j] for r in range(R)]
    A = lay[0]['A_log'].float(); dtb = lay[0]['dt_bias'].float()
    a = torch.stack([x['a'][:2048].reshape(2048, -1) for x in lay]).float()   # [R,T,H]
    g = -A.exp() * torch.nn.functional.softplus(a + dtb)
    G[j] = g   # log decay per step
    if j == 0: print('a shape', a.shape)
# at checkpoints t=64k: decay value
def ld(j, h): g = G[j][:, :, h]; return g.mean().item(), g.min().item(), g.max().item()
steps = o['layers'][0]['steps']
rows = []
for j, r in o['layers'].items():
    for h, b in enumerate(r['bits']):
        if b == 2:
            tot = r['nz'][:, :, h].sum().item(); gm = G[j][:, steps, h]   # log decay at ckpt steps
            rows.append((tot, j, h, gm.mean().item(), gm.max().item()))
rows.sort(reverse=True)
print('top 12 2-bit: nz, layer, head, mean ln decay at ckpts, max ln decay')
for x in rows[:12]: print(x)
import numpy as np
nzv = np.array([x[0] for x in rows]); gmean = np.array([x[3] for x in rows]); gmax = np.array([x[4] for x in rows])
for thr in (-5, -10, -20, -40):
    m = gmax < thr
    print(f'heads with max ln-decay at ckpts < {thr}: {m.sum()} heads, nz share {nzv[m].sum()/nzv.sum():.4f}; others heads with nz>1000: {((~m)&(nzv>1000)).sum()}')
print('min ln-decay over ckpts of ordinary heads (nz<=3):', np.median(gmax[nzv<=3]), 'max', gmax[nzv<=3].max())
print('top51 gmax range', gmax[:51].min(), gmax[:51].max(), ' ordinary gmax range', gmax[nzv<=3].min(), gmax[nzv<=3].max())
print('drifting heads ln decay:', [(j,h,round(ld(j,h)[0],3)) for j,h in [(22,16),(22,17),(19,14),(19,15),(17,13)]])
# b outliers
for (j,h) in [(5,21),(3,13),(2,20),(23,12),(6,30),(0,20)]: print('head',j,h,'ln decay mean/min/max', ld(j,h))
torch.save(rows, 'results/rows2.pt')
