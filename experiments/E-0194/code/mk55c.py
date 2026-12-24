"""mk55c.py: builds F3 (11-15 <= 3), F3m (<= 9), F3p (16-23 loss 26 below F1) of step 54, and their composed compensation F3u, F3mu: step 55, ONE static map F3 from the causes: largest closing effect E (as F1, mk39.py) at damage <= 1.5 x least, bytes <= cap, with step 52's places kept: loss of old content of long-memory heads (> 40 writes) in layers 11-15 <= LB, layer 0 damage <= the least-damage map's. Nothing from HX1017, no accuracy"""
import sys
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk39.py').read();a_=sys.argv;sys.argv=['x','dry'];exec(s[s.index('import numpy'):s.index("at=lambda")]);sys.argv=a_
C=R+'E-0191/out/coef/';lay=np.arange(768)//32;mem=np.load(C+'RES16.npz')['mem'].ravel();a=np.stack([np.load(C+f'U{w}_lin.npz')['a'].ravel() for w in BW],1).astype(float);L=1-np.exp(np.minimum(a,0)*np.minimum(mem,16384)[:,None]);bw=np.array(BW);at=lambda A,j:A[np.arange(768),j].sum()
lg=mem>40;L1=L*(lg&(lay>=11)&(lay<=15))[:,None];L2=L*(lg&(lay>=16))[:,None];D0=dm*(lay==0)[:,None]
def sol(obj,cons):
    K=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0)]+[LinearConstraint(csr_matrix(A.reshape(1,-1)),0,c) for A,c in cons];r=milp(obj.ravel(),constraints=K,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=40,mip_rel_gap=1e-4));return None if r.x is None else r.x.reshape(768,5).argmax(1)
g=sol(dm,[]);d0=at(dm,g);d00=at(D0,g);T={}
def show(n,j): w=bw[j];print(f'{n:7} E %+.2f damage %.2f layer 0 %.3f loss 11-15 %.1f, 16-23 %.1f bytes %d'%(at(e,j),at(dm,j),at(D0,j),at(L1,j),at(L2,j),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'E of layers 0-10 / 11-15 / 16-23',[round(float(e[np.arange(768),j][(lay>=x)&(lay<y)].sum()),1) for x,y in((0,11),(11,16),(16,24))])
wd=lambda f:(lambda p:np.searchsorted(bw,np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
for n,f in dict(HX1017='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',F1='E-0194/F1.pt',F0='E-0194/F0.pt',C9='E-0194/C9.pt',D9='E-0194/D9.pt').items(): show(n,wd(f))

L0=L*(lg&(lay<=10))[:,None];F1=wd('E-0194/F1.pt');print('F1 loss of long-memory heads per layer',[round(float((L*lg[:,None])[np.arange(768),F1][lay==l].sum()),1) for l in range(24)]);b=[(dm,1.5*d0),(D0,d00*1.001)]

bs="E-0183/plans/HX1017.pt"
for nm,c in(('F3',[(L1,3)]),('F3m',[(L1,9)]),('F3p',[(L2,at(L2,F1)-26)])):
    j=sol(-e,b+c);show(nm,j);tm=torch.load(R+bs,weights_only=False,map_location='cpu')
    for l,k in enumerate(sorted(tm['plan'])): tm['plan'][k][0].copy_(torch.as_tensor(bw[j][32*l:32*l+32]).to(tm['plan'][k][0].dtype))
    torch.save(tm,R+f'E-0194/{nm}.pt');assert (wd(f'E-0194/{nm}.pt')==j).all()
    if nm!='F3p':
        U={q:np.load(C+f'U{q}u_cmp.npz') for q in BW};w=bw[j].reshape(24,32);np.savez(C+nm+'u_cmp.npz',**{x:sum(np.where(w==q,U[q][x],0) for q in BW).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan=nm)
print('saved')
