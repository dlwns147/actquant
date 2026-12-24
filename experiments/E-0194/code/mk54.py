"""mk54.py (dry|go): step 54, answer map A2: least published damage (Eq. 8) with step 52's two places kept: loss of old content (as mk51.py) of long-memory heads in layers 11-15 at most LB, damage of layer 0 at most the least-damage map's. Prints the price of LB"""
import re,sys
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/mk51.py').read();exec(s[s.index('import numpy'):s.index("d0=at(")] if 0 else s[s.index('import numpy'):s.index("at=lambda")]);lay=np.arange(768)//32
at=lambda A,j:A[np.arange(768),j].sum();B=((mem>40)&(lay>=11)&(lay<=15))[:,None];L1=L*B;D0=dm*(lay==0)[:,None]
def sol(cons):
    K=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0)]+[LinearConstraint(csr_matrix(A.reshape(1,-1)),0,c) for A,c in cons];r=milp(dm.ravel(),constraints=K,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=40,mip_rel_gap=1e-4));return None if r.x is None else r.x.reshape(768,5).argmax(1)
g=sol([]);d00=at(D0,g);print('least damage %.2f, layer 0 %.3f, loss 11-15 %.1f, loss 16-23 %.1f'%(at(dm,g),d00,at(L1,g),at(L*((mem>40)&(lay>15))[:,None],g)))
R_={}
for LB in(12,9,7,5,4,3,2):
    j=sol([(L1,LB),(D0,d00*1.001)])
    if j is None: print(LB,'no map');continue
    R_[LB]=j;w=bw[j];print('LB',LB,'damage %.2f layer 0 %.3f loss 11-15 %.1f, 16-23 %.1f bytes %d'%(at(dm,j),at(D0,j),at(L1,j),at(L*((mem>40)&(lay>15))[:,None],j),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'heads other than least-damage map',int((j!=g).sum()),'sum b %.0f'%at(b,j))
if sys.argv[1]=='go':
    j=R_[float(sys.argv[2])];tm=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu');[tm['plan'][k][0].copy_(torch.as_tensor(bw[j][32*l:32*l+32]).to(tm['plan'][k][0].dtype)) for l,k in enumerate(sorted(tm['plan']))];torch.save(tm,R+'E-0194/A2.pt')
    U={q:np.load(C+f'U{q}u_cmp.npz') for q in BW};w=bw[j].reshape(24,32);np.savez(C+'A2u_cmp.npz',**{x:sum(np.where(w==q,U[q][x],0) for q in BW).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan='A2');print('saved A2, A2u')
