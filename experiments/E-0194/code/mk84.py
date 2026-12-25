"""mk84.py (dry|go): step 84 (partner p36): A2R = A2F's extra loss moved to other heads of the same layer and the same speed class (memory < 5, 5 to 40, > 40 writes): same dose per layer and class, same gate; two draws (rng 84: a for seed 1, b for seed 2). RES84.npz (A2Ra, A2Rb), specs bA2R_0k, bA2R2_0k (= bA2F / bA2F2 with meta.res). Host"""
import sys,json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';C=D+'out/coef/';x=np.load(C+'RES78.npz')['A2F'];mem=np.load(C+'RES16.npz')['mem'];g=np.random.default_rng(84);cl=np.digitize(mem,(5,40));o={}
for n in('A2Ra','A2Rb'):
    y=np.zeros_like(x)
    for l in range(24):
        for q in range(3): i=np.nonzero(cl[l]==q)[0];y[l,i]=x[l,g.permutation(i)] if len(i) else 0
    o[n]=y;assert abs(y.sum()-x.sum())<1e-9
    e=lambda v:np.minimum(mem,16384)*v
    print(n,'heads',int((y<0).sum()),'sum %.3f'%y.sum(),'heads in both',int(((y<0)&(x<0)).sum()),'of',int((x<0).sum()),'| cosine with A2F %.2f'%((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())),'| slow heads: number',int(((x<0)&(cl==2)).sum()),'both',int(((y<0)&(x<0)&(cl==2)).sum()),'sum %.3f'%x[cl==2].sum(),'cosine %.2f'%((x*y)[cl==2].sum()/np.sqrt((x*x)[cl==2].sum()*(y*y)[cl==2].sum())),'| dose in memories: sum x*mem A2F %.0f, moved %.0f'%(e(x).sum(),e(y).sum()))
if sys.argv[1]=='go':
    np.savez(C+'RES84.npz',**o)
    for z,n in(('','A2Ra'),('2','A2Rb')):
        for k in range(8):
            J=json.load(open(D+f'specs/bA2F{z}_{k:02d}.json'));[r['meta'].update(res=n) for r in J['rows']];json.dump(J,open(D+f'specs/bA2R{z}_{k:02d}.json','w'))
    print('specs ok')
