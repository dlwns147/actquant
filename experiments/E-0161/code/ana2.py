import torch
o = torch.load('results/h_DB7.pt'); ob = torch.load('results/h_b.pt'); od = torch.load('results/h_d.pt')
steps = o['layers'][0]['steps']; print('steps', len(steps), steps[:3], steps[-1])
def show(o, j, h, tag):
    r = o['layers'][j]; b = r['bits'][h]
    nz = r['nz'][:, :, h]   # [S,R]
    print(f'--- {tag} layer {j} head {h} bits {b}; items {o["items"]}')
    print(' nz per ckpt (sum items):', nz.sum(1).tolist()[::3])
    print(' nz per item total:', nz.sum(0).tolist(), ' first ckpt with nz>0 (per item):', [steps[(nz[:, i] > 0).nonzero()[0].item()] if (nz[:, i] > 0).any() else None for i in range(nz.shape[1])])
    for k in ('stnorm', 'stmax', 'rmin', 'rmax', 'cmin', 'cmax', 'zrow', 'rowf', 'colf'):
        v = r[k][:, :, h].float(); print(f' {k}: ckpt1 {v[0].tolist()} mid {v[len(v)//2].tolist()} last {v[-1].tolist()}')
    print(' frac codes unequal at last ckpt per item:', (nz[-1].float() / (128 * 128)).tolist())
# top 2-bit heads in DB7
rows = []
for j, r in o['layers'].items():
    for h, b in enumerate(r['bits']):
        if b == 2: rows.append((r['nz'][:, :, h].sum().item(), j, h))
rows.sort(reverse=True); 
for _, j, h in rows[:3]: show(o, j, h, 'DB7 top 2-bit')
# a typical low 2-bit head (median)
print('2-bit head nz distribution (sum over all steps/items): median', rows[len(rows)//2], 'p90', rows[len(rows)//10], 'frac heads with 0:', sum(1 for x in rows if x[0]==0)/len(rows))
show(o, rows[len(rows)//2][1], rows[len(rows)//2][2], 'DB7 median 2-bit')
for tag, oo, j, h in [('b', ob, 5, 21), ('b', ob, 3, 13), ('b', ob, 2, 20), ('b', ob, 23, 12), ('d', od, 2, 20)]: show(oo, j, h, 'outlier ' + tag)
# drifting heads
for j, h in [(22,16),(22,17),(19,14),(19,15),(17,13)]:
    r = o['layers'][j]; print('drift head', j, h, 'bits', r['bits'][h], 'nz total', r['nz'][:, :, h].sum().item())
# top-51 2-bit heads: layer histogram, state norm at ckpt1, rank by stnorm
import statistics
top = [(j,h) for _,j,h in rows[:51]]; 
print('top51 layer hist', sorted([(l, sum(1 for x in top if x[0]==l)) for l in set(x[0] for x in top)]))
tn = [o['layers'][j]['stnorm'][len(steps)//2,:,h].mean().item() for j,h in top]; allr = [o['layers'][j]['stnorm'][len(steps)//2,:,h].mean().item() for _,j,h in rows]
print('stnorm mid mean top51', statistics.mean(tn), 'all 2-bit', statistics.mean(allr))
# first step with nz>0 in top heads, which step range
fs=[]
for j,h in top:
    nz=o['layers'][j]['nz'][:,:,h].sum(1); fs.append(steps[(nz>0).nonzero()[0].item()] if (nz>0).any() else None)
print('first ckpt step of top51:', sorted(fs))
# frac of unequal at ckpt 1 per item for top
