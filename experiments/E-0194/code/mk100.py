"""mk100.py (dry|go): step 100, lower budgets. For each cap: S = our score by A2's rule unchanged (mk194s.py: least loss of old content, layer 0's damage <= the least-damage map's, total <= 1.5 x least, all at that cap), G = published cost (Eq. 8) by the same integer program. No accuracy, nothing from HX1017. Compensation of both from the same uniform-map constants U{w}u_cmp. Must rebuild A2 at 6,998,368 B"""
import sys
mode=sys.argv[1];s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/mk51.py').read();exec(s[s.index('import numpy'):s.index('at=lambda')]);lay=np.arange(768)//32
at=lambda A,j:A[np.arange(768),j].sum();D0=dm*(lay==0)[:,None]
def wd(f): p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];return np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
a2=wd('E-0194/A2.pt');db=wd('E-0189/plans/DB7.pt');print('bytes all 2 bit',by(np.full(768,2)),'all 3 bit',by(np.full(768,3)),'heads of memory > 40:',int((mem>40).sum()))
def ours(g):
    K=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0),LinearConstraint(csr_matrix(dm.reshape(1,-1)),0,1.5*at(dm,g)),LinearConstraint(csr_matrix(D0.reshape(1,-1)),0,at(D0,g)*1.001)];r=milp(L.ravel(),constraints=K,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=60,mip_rel_gap=1e-4));assert r.x is not None;return r.x.reshape(768,5).argmax(1)
for cap in(6998368,6748368,6498368,6248368,5998368):
    CAP=cap;g=solve(dm);P={'G':g,'S':ours(g)}
    for n,j in P.items():
        w=bw[j];l=L[np.arange(768),j];print(cap,n,'loss of old content %.1f (memory > 40: %.1f) damage %.2f layer 0 %.3f bytes %d'%(l.sum(),l[mem>40].sum(),at(dm,j),at(D0,j),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'S vs G',int((P['S']!=P['G']).sum()),*(['heads other than A2 / DB7',int((w!=(a2 if n=='S' else db)).sum())] if cap==6998368 else []))
        if mode=='go' and cap in(6498368,5998368):
            k=n+str(cap)[:2];tm=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu');[tm['plan'][q][0].copy_(torch.as_tensor(w[32*i:32*i+32]).to(tm['plan'][q][0].dtype)) for i,q in enumerate(sorted(tm['plan']))];torch.save(tm,R+f'E-0194/{k}b.pt')
            U={q:np.load(C+f'U{q}u_cmp.npz') for q in BW};W_=w.reshape(24,32);np.savez(C+f'{k}b_cmp.npz',**{x:sum(np.where(W_==q,U[q][x],0) for q in BW).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan=k+'b');print('saved',k+'b')
