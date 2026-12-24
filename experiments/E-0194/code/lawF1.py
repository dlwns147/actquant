import numpy as np,torch,sys
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';sys.path.insert(0,R+'work/rloop/experiments/E-0191/code');import mkcmp as K
p=torch.load(R+'E-0194/F1.pt',weights_only=False,map_location='cpu')['plan'];b=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);U={w:np.load(C+f'U{w}_lin.npz') for w in(2,3,4,6,8)};L=np.load(C+'LF1_lin.npz');mem=np.load(C+'RES16.npz')['mem']
for x in 'abc': u=sum(np.where(b==w,U[w][x],0) for w in U);print(x,'uniform sum %.2f in plan %.2f r %.3f'%(u.sum(),L[x].sum(),np.corrcoef(u.ravel(),L[x].ravel())[0,1]))
g=lambda n:np.clip(K.fit(np.load(R+f'E-0194/law/{n}.jsonl.gain.npz')['gram'].astype(float).sum(0))[0],[-.5,-1,-1],[.02,.5,.5])
for n in('F1','F1p1','F1u'):
    l=g(n);a=l[...,0];print(n,'sums a b c',l.sum((0,1)).round(2).tolist(),'median rest |b| |c|',np.median(abs(l[...,1:]),(0,1)).round(4).tolist(),'| memory > 40: heads with a > 0',int(((a>0)&(mem>40)).sum()),'forget (a<-.01) in 10-17',int(((a<-.01)&(mem>40))[10:18].sum()))
