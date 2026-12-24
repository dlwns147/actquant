"""grp194.py: the heads in which the forgetting of HX1017 and C9 differs (|da| > .01): group P = HX1017 forgets more, N = C9 forgets more. Size, native memory, layer, predicted effect on closing (steps 9: exact texts), and the same for all forgetting-only arms on file"""
import numpy as np,glob
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';A=lambda n:np.nan_to_num(np.load(C+n+'_lin.npz')['a'].astype(float))
h=A('LHa');c=A('LC9a');own=A('L22')!=0;P=(h<c-.01);N=(c<h-.01)
g=np.load(R+'work/rloop/experiments/E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=1/np.clip(-g[...,0,1]/g[...,0,0],1e-4,None)
def ld(p):
    Z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/'+p))];return np.concatenate([z['E'] for z in Z],1).astype(float).mean(1),list(Z[0]['laws'])
E,L=ld('r9_q*.npz');E1,L1=ld('t9_q*.npz');print('laws',L,L1);i=0
L0=np.arange(24)[:,None].repeat(32,1);q=lambda x:np.percentile(x,[10,50,90]).round(1).tolist()
for n,m in(('P HX1017 only',P),('N C9 only',N),('both forget',(h<-.01)&(c<-.01)),('the 22',own),('S77',A('S77')!=0)):
    print(f'{n}: heads {m.sum()} in 22 {int((m&own).sum())} | sum a HX {h[m].sum():.2f} C9 {c[m].sum():.2f} | memory (writes) p10/50/90 {q(mem[m])} >40: {int((mem[m]>40).sum())} >200: {int((mem[m]>200).sum())} | layers 0-5,6-11,12-17,18-23 {np.bincount(L0[m]//6,minlength=4).tolist()} | predicted dlogH law0 random {E[0][m].sum():+.2f}, selected {E1[0][m].sum():+.2f}, positive {int((E[0][m]>0).sum())}')
kill=lambda a,m:np.minimum(1,-a*mem)*m    # share of what the head would hold that is gone (a against own decay)
for n in 'LHa LC9a LUa LDa LDo LDp LP0 LP1 LDf LHf L3 L22 S77 T1 T21 U1 U21 U76'.split():
    a=A(n);x=-a*mem/(1-a*mem);print(f'{n:5s} forgetting heads {int((a<-.01).sum())}, long (>40) {int(((a<-.01)&(mem>40)).sum())}, lost share of memory summed: the 22 {x[own].sum():.1f}, long others {x[~own&(mem>40)].sum():.1f}, 10-40 {x[~own&(mem<=40)&(mem>10)].sum():.1f}, short {x[~own&(mem<=10)].sum():.1f} | predicted {(E[0]*(a<-.01)).sum():+.2f}')
np.savez(R+'E-0194/grp194.npz',P=P,N=N,mem=mem)
