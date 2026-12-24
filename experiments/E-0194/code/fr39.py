"""fr39.py: frontier of (closing effect of forgetting E, damage Eq. 8) at HX1017's bytes; options = widths of HX1017, DB7, W5S (E known there). First look before the full option table of 39b"""
import os;S=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/eq39.py').read();exec(S.replace('print(','(lambda *a,**k:None)('))
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csr_matrix,lil_matrix
src=open(W+'E-0156/code/mkplans156.py').read();ns=dict(np=np);exec(src[src.index('D = 128'):src.index('cal, stepf')],ns);by=ns['by'];u={b:by(np.full(768,b))/768 for b in(2,3,4,6,8)};print('bytes per head',u,'HX',by(P['HX']),'DB7',by(P['DB7']))
V=[];
for i in range(768):
    s={}
    for m in('HX','DB7','W5S'): s.setdefault(int(P[m][i]),e[Q[m]][i])
    V+=[(i,b,x,c[i,col[b]]) for b,x in s.items()]
N=len(V);B=np.array([u[b] for _,b,_,_ in V]);x2=np.array([x if b==2 else 0 for _,b,x,_ in V]);xa=np.array([x for *_,x,_ in V]);dm=np.array([d for *_,d in V]);M=lil_matrix((768,N))
for j,(i,*_) in enumerate(V): M[i,j]=1
def solve(obj,cap=None):
    L=[LinearConstraint(M.tocsr(),1,1),LinearConstraint(csr_matrix(B[None]),0,by(P['HX']))]+([LinearConstraint(csr_matrix(dm[None]),0,cap)] if cap else []);s=milp(-obj,constraints=L,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=8,mip_rel_gap=1e-3));return s.x>.5
z=solve(-dm);d0=dm[z].sum();print('least damage %.2f, E2 %+.2f, E %+.2f'%(d0,x2[z].sum(),xa[z].sum()))
for f in(1.25,1.5,2,3,5):
    z=solve(xa,f*d0);w=np.array([V[j][1] for j in np.where(z)[0]]);print(f'damage <= {f} x least = {f*d0:.1f}: E all %+.2f (2-bit %+.2f), bytes %d, widths'%(xa[z].sum(),x2[z].sum(),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'heads differ from HX',int((w!=P['HX']).sum()),'from DB7',int((w!=P['DB7']).sum()))
import copy,sys
if len(sys.argv)>1 and sys.argv[1]=='go':
    a_={n:np.load(R+f'E-0191/out/coef/{n}_lin.npz')['a'].ravel() for n in LN};g0=np.load(R+'work/rloop/experiments/E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=(1/np.clip(-g0[...,0,1]/g0[...,0,0],1e-4,None)).ravel();rk=np.argsort(np.argsort(mem))/767;sl=[]
    for i in range(768):
        s={}
        for m in('HX','DB7','W5S'): s.setdefault(int(P[m][i]),a_[Q[m]][i])
        sl+=[rk[i]*max(-x,0) for x in s.values()]
    sl=np.array(sl);tm=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu')
    for n,obj in(('F0',xa),('S0',sl)):
        z=solve(obj,1.5*d0);w=np.array([V[j][1] for j in np.where(z)[0]]);y=copy.deepcopy(tm)
        for l,k in enumerate(sorted(y['plan'])): y['plan'][k][0].copy_(torch.as_tensor(w[32*l:32*l+32]).to(y['plan'][k][0].dtype))
        torch.save(y,R+f'E-0194/{n}.pt');print('PLAN',n,'damage %.2f E %+.2f (2-bit %+.2f) slow score %.2f bytes %d'%(dm[z].sum(),xa[z].sum(),x2[z].sum(),sl[z].sum(),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'differ from HX',int((w!=P['HX']).sum()),'DB7',int((w!=P['DB7']).sum()))
