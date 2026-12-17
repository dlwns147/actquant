import json, numpy as np
from scipy.stats import spearmanr
sel=json.load(open('results/p71/heads48.json')); W=(2,3,4,8)
def L(p): return np.array(json.load(open(p))['per_item'])
r={}
for j,h in sel:
    for w in W:
        t=f'S_{j}_{h}_{w}'
        a=L(f'results/p71/cells_s16/PLAN_{t}_m1000_s16.json'); b=L(f'/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/results/p69/cellsf64/PLAN_{t}_m1000_s128.json')
        r[(j,h,w)]=(a,b[:len(a)],b)
n=len(sel); out={}
print('n windows s16',len(next(iter(r.values()))[0]))
M16=np.array([[r[(j,h,w)][0].mean() for w in W] for j,h in sel]); M128=np.array([[r[(j,h,w)][1].mean() for w in W] for j,h in sel]); M128f=np.array([[r[(j,h,w)][2].mean() for w in W] for j,h in sel])
for i,w in enumerate(W):
    ratio=M16[:,i]/np.maximum(M128[:,i],1e-30)
    # paired bootstrap-free SE of ratio of sums over windows
    A=np.stack([r[k][0] for k in r if k[2]==w]).sum(0); B=np.stack([r[k][1] for k in r if k[2]==w]).sum(0)
    bs=[A[ix].sum()/B[ix].sum() for ix in (np.random.default_rng(0).integers(0,len(A),(1000,len(A))))]
    rho=spearmanr(M16[:,i],M128[:,i]).statistic
    print(f'w{w}: ratio of sums s16/s128 {A.sum()/B.sum():.2f} [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}]  median per-head {np.median(ratio):.2f}  IQR {np.percentile(ratio,25):.2f}-{np.percentile(ratio,75):.2f}  heads ratio>1 {(ratio>1).sum()}/48  Spearman(s16,s128) over heads {rho:.3f}  sum e-6 s16 {M16[:,i].sum()*1e6:.1f} s128 {M128[:,i].sum()*1e6:.1f}')
    out[w]=dict(ratio_sums=float(A.sum()/B.sum()),median=float(np.median(ratio)),spearman=float(rho))
# cross-width ranking: ranking of the 192 cells
print('Spearman all 192 cells',spearmanr(M16.ravel(),M128.ravel()).statistic)
# ratio vs layer
lay=np.array([j for j,h in sel]); 
for lo,hi in ((0,5),(6,11),(12,17),(18,23)):
    m=(lay>=lo)&(lay<=hi); print('layers %d-%d ratio sums by width:'%(lo,hi),[round(float(M16[m,i].sum()/M128[m,i].sum()),2) for i in range(4)])
# does the 2-bit ranking change in the sense that matters: DP marginal cost (cost2-cost4) etc: rank of heads by cost(2) - cost(4)
d16=M16[:,0]-M16[:,2]; d128=M128[:,0]-M128[:,2]; print('Spearman of (c2-c4) s16 vs s128',spearmanr(d16,d128).statistic)
# s16 monotone in width?
print('monotone s16 (c2>=c3>=c4>=c8):',int(((M16[:,0]>=M16[:,1])&(M16[:,1]>=M16[:,2])&(M16[:,2]>=M16[:,3])).sum()),'/48; s128:',int(((M128[:,0]>=M128[:,1])&(M128[:,1]>=M128[:,2])&(M128[:,2]>=M128[:,3])).sum()))
# sanity: s128 on 32 windows vs 64 windows
print('s128 32-win vs 64-win sums',M128.sum()*1e6,M128f.sum()*1e6)
# H-c
Z=np.load('results/p69/costs69.npz'); c=np.maximum(Z['mean'].reshape(24,32,5),0)
for k in range(1,5): c[:,:,k]=np.minimum(c[:,:,k],c[:,:,k-1])
import glob
for nm in ('H7','DB7','HG7','H9','DB9','HG9'):
    b=np.load(f'results/p71/bits/{nm}.npy').reshape(24,32); idx=np.searchsorted([2,3,4,6,8],b)
    s=np.take_along_axis(c,idx[...,None],2).sum()
    w128=json.load(open(f'results/p71/cells_s128/PLAN_P_0_{nm}_m1000_s128.json')); w16=json.load(open(f'results/p71/cells_s16/PLAN_P_0_{nm}_m1000_s16.json'))
    print(f'{nm}: unit-sum {s*1e3:.3f}e-3 | whole s128 {w128["last512"]*1e3:.3f}e-3 (sum/whole {s/w128["last512"]:.2f}) | whole s16 {w16["last512"]*1e3:.3f}e-3 (s16/s128 {w16["last512"]/w128["last512"]:.2f})')
