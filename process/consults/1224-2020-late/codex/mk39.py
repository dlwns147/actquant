"""mk39.py (dry|go): step 40, plan F1. All 768 x 5 options: E = closing effect of the head's own write law at that width (uniform maps, as deployed; taps wu/wv = 3 4 6 8 bits, u2/v2 = 2 bits; texts weighted as in mk194t.py), damage = Eq. 8 (calib152.npz). Largest E, damage <= 1.5 x the least attainable, bytes <= the 7 MB cap 6,998,368 (GGA+PW's budget, not HX1017's). Nothing from HX1017. Also F1R = F1's widths permuted at random among heads (seed 0; control)"""
import numpy as np,torch,glob,json,sys,copy
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csr_matrix,lil_matrix
R='/SSD/actquant_rloop/';W=R+'work/rloop/experiments/';BW=[2,3,4,6,8];CAP=6998368;z=np.load(W+'E-0128/results/p52/calib152.npz');c=z['cost'].astype(float);co={int(w):i for i,w in enumerate(z['widths'])}
def ld(p):
    q=[np.load(f) for f in sorted(glob.glob(R+f'E-0194/{p}_q*.npz'))];return {n:np.concatenate([x['E'][i] for x in q]).astype(float) for i,n in enumerate(q[0]['laws'])},np.concatenate([x['H'] for x in q]),[str(r) for x in q for r in x['rid']]
sel={x['meta']['src'] for k in range(4) for x in json.load(open(R+f'E-0191/specs/q_{k}.json'))['rows']}
def comb(pu,pv,n):
    U,H2,X2=ld(pu);V,H1,X1=ld(pv);o=np.array([x not in sel for x in X2]);assert len(H1)==32 and len(H2)==48,(pu,len(H2),pv,len(H1));h=np.exp(np.concatenate([H1,H2[o]]));w=h*np.exp(-h)*np.concatenate([np.full(32,32/160/32),np.full(o.sum(),128/160/o.sum())])*100;x=np.concatenate([V[n],U[n][o]]);return np.tensordot(w,x,1).ravel(),(w[:,None,None]*x).reshape(len(w),-1)
E={w:comb(*(('u2','v2') if w==2 else ('wu','wv')),f'U{w}') for w in BW};old={n:comb('r9','t9',n)[0] for n in('HX1017','DB7','W5S')};PW=dict(HX1017='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',W5S='E-0190/plans/W5S.pt');B0={n:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']) for n,f in PW.items()}
for w in BW: print('width',w,'sum E %+.2f'%E[w][0].sum(),{n:'%d heads, own law %+.2f, uniform law %+.2f, r %.2f'%((B0[n]==w).sum(),old[n][B0[n]==w].sum(),E[w][0][B0[n]==w].sum(),np.corrcoef(old[n][B0[n]==w],E[w][0][B0[n]==w])[0,1]) for n in PW})
src=open(W+'E-0156/code/mkplans156.py').read();ns=dict(np=np);exec(src[src.index('D = 128'):src.index('cal, stepf')],ns);by=ns['by'];u=np.array([(by(np.full(768,b))-by(np.full(768,2)))/768 for b in BW]);b0=by(np.full(768,2))
e=np.stack([E[w][0] for w in BW],1);dm=np.stack([c[:,co[w]] for w in BW],1);N=768*5;M=lil_matrix((768,N))
for i in range(768): M[i,5*i:5*i+5]=1
M=M.tocsr();by_=np.tile(u,768)
def solve(obj,cap=None):
    L=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0)]+([LinearConstraint(csr_matrix(dm.reshape(1,-1)),0,cap)] if cap else []);s=milp(-obj.ravel(),constraints=L,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=25,mip_rel_gap=1e-4));assert s.x is not None,s.message;return s.x.reshape(768,5).argmax(1)
at=lambda A,j:A[np.arange(768),j].sum();g=solve(-dm);d0=at(dm,g);print('least damage %.3f with E %+.2f'%(d0,at(e,g)));P={'F1':solve(e,1.5*d0)};P['F1R']=np.random.default_rng(0).permutation(P['F1']);bw=np.array(BW)
for n,j in list(P.items())+[(n,np.searchsorted(bw,b)) for n,b in B0.items()]:
    w=bw[j];t=j==0;print('PLAN',n,'damage %.2f E %+.2f (2-bit %+.2f) bytes %d'%(at(dm,j),at(e,j),e[t,0].sum(),by(w)),dict(zip(*[q.tolist() for q in np.unique(w,return_counts=True)])),'heads that differ from',{m:int((w!=b).sum()) for m,b in B0.items()})
if sys.argv[1]=='go':
    tm=torch.load(R+PW['HX1017'],weights_only=False,map_location='cpu')
    for n,j in P.items():
        y=copy.deepcopy(tm);[y['plan'][k][0].copy_(torch.as_tensor(bw[j][32*l:32*l+32]).to(y['plan'][k][0].dtype)) for l,k in enumerate(sorted(y['plan']))];torch.save(y,R+f'E-0194/{n}.pt');print('saved',n)
