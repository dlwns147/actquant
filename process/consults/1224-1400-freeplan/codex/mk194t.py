"""mk194t.py (dry|go) [heads fixed at 2 bit]: step 9f (partner p7): pair C/D that differs in the E of 2-bit (forgetting) heads only; E of the other heads, noise per depth quarter and in the 84 matched, slow score of D >= C. From mk194r.py: Two unseen equal-byte plans from measured widths: A = largest summed effect on the closing chance on the RANDOM texts (r9_q*), B = the longest-lived heads lose old content most (rule of 2612.29580); same number of heads at every width as HX1017, residual matched; most disagreement at >= 95 % of each one's attainable gain over HX1017. Writes E-0194/A9.pt, B9.pt and a table; 'dry' = only prints"""
import sys,glob,copy,collections,numpy as np,torch
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import lil_matrix,vstack,csr_matrix
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';PF={'HX1017':R+'E-0183/plans/HX1017.pt','DB7':R+'E-0189/plans/DB7.pt','W5S':R+'E-0190/plans/W5S.pt','HG7':R+'E-0190/plans/HG7.pt'};PN=list(PF);TOL=.05
P={n:torch.load(f,weights_only=False) for n,f in PF.items()};KY=sorted(P['HX1017']['plan']);W={n:np.stack([np.asarray(P[n]['plan'][k][0]) for k in KY]).astype(int) for n in PN}
import json
def ld(pt): Z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/'+pt))];return np.concatenate([z['E'] for z in Z],1).astype(float),np.concatenate([z['H'] for z in Z]),[str(x) for z in Z for x in z['rid']],list(Z[0]['laws'])
E1,H1,X1,L1=ld('t9_q*.npz');E2,H2,X2,L2=ld('r9_q*.npz');sel={x['meta']['src'] for c in range(4) for x in json.load(open(R+f'E-0191/specs/q_{c}.json'))['rows']};o=np.array([x not in sel for x in X2]);LN=['HX1017','DB7','W5S'];PN=LN
# stratified over the 160 maths texts: the 32 of largest hazard are all computed, the other 128 are represented by the random draw
E=np.concatenate([E1[[L1.index(n) for n in LN]],E2[[L2.index(n) for n in LN]][:,o]],1);H=np.concatenate([H1,H2[o]]);sw=np.concatenate([np.full(len(H1),32/160/len(H1)),np.full(o.sum(),128/160/o.sum())]);h=np.exp(H);w=h*np.exp(-h)*sw*100;print('selected',len(H1),'others',int(o.sum()))
print('texts',len(H));e={n:np.tensordot(w,E[LN.index(n)],1) for n in PN};et={n:E[LN.index(n)]*w[:,None,None] for n in PN};BT=np.random.default_rng(0);n1=len(H1);J=np.concatenate([BT.integers(0,n1,(2000,n1)),BT.integers(n1,len(H),(2000,len(H)-n1))],1);a={};ns={}
g0=np.load(R+'work/rloop/experiments/E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=1/np.clip(-g0[...,0,1]/g0[...,0,0],1e-4,None);rk=np.argsort(np.argsort(mem.ravel())).reshape(24,32)/767
for n in PN:
    z=np.load(C+n+'_lin.npz');c=np.stack([z[x] for x in 'abc'],-1);a[n]=z['a'];G=np.load(R+f'E-0191/out/rep/vsp_{n}.jsonl.gain.npz')['gram'].astype(float).sum(0);v=np.concatenate([c,-np.ones((24,32,1))],-1);r=np.maximum(np.einsum('lhi,lhij,lhj->lh',v,G,v),0)/np.maximum(G[...,0,0],1e-300);ns[n]=r/(2*(1/mem+np.maximum(-z['a'],0)))   # standing share of noise in the head
ns={n:np.minimum(np.nan_to_num(x),1) for n,x in ns.items()};pr=lambda n:{k:round(float(v),2) for k,v in dict(E=e[n].sum(),slow=(rk*np.maximum(-a[n],0)).sum(),noise=ns[n].sum()).items()};[print('plan',n,pr(n),dict(sorted(collections.Counter(W[n].ravel().tolist()).items()))) for n in PN]
V=[]                                        # options (layer, head, width, source plan)
for l in range(24):
    for i in range(32):
        s={}
        for n in PN: s.setdefault(W[n][l,i],n)
        V+=[(l,i,b,n) for b,n in s.items()]
N=len(V);col=lambda D:np.array([D[n][l,i] for l,i,b,n in V]);xe,xn=col(e),col(ns);xs=np.array([rk[l,i]*max(-a[n][l,i],0) for l,i,b,n in V]);x0=np.array([float(n=='HX1017') for *_,n in V]);S84=(W['DB7']==2)&(W['HX1017']>2);LS=[]
def add(rows,lo,hi): LS.append(LinearConstraint(csr_matrix(np.atleast_2d(rows)),lo,hi))
m=lil_matrix((768,N))
for j,(l,i,b,n) in enumerate(V): m[l*32+i,j]=1
LS.append(LinearConstraint(m.tocsr(),1,1))
for b in(2,3,4,6,8): r=np.array([float(o[2]==b) for o in V]);add(r,r@x0,r@x0)
nt=xn@x0;r84=xn*np.array([float(S84[o[0],o[1]]) for o in V]);two=np.array([float(o[2]==2) for o in V]);x2,xh=xe*two,xe*(1-two);NQ=[xn*np.array([float(o[0]//6==t) for o in V]) for t in range(4)];Q=NQ+[r84]
[add(r,.95*(r@x0),1.05*(r@x0)) for r in Q]
FIX=[tuple(map(int,z.split('.'))) for z in sys.argv[2].split(',')] if len(sys.argv)>2 and sys.argv[2] else []
for f in FIX: r=np.array([float((o[0],o[1])==f and o[2]==2) for o in V]);add(r,1,1)
def pair(c,cons):
    """C and D together: variables [C, D]"""
    B2=lambda f,g:csr_matrix(np.concatenate([f,g])[None]);L=[]
    for q in LS:
        Aq=csr_matrix(q.A);O=csr_matrix(Aq.shape);from scipy.sparse import hstack;L+=[LinearConstraint(hstack([Aq,O]).tocsr(),q.lb,q.ub),LinearConstraint(hstack([O,Aq]).tocsr(),q.lb,q.ub)]
    L+=[LinearConstraint(B2(f,g),lo,hi) for f,g,lo,hi in cons];s=milp(-c,constraints=L,integrality=np.ones(2*N),bounds=Bounds(0,1),options=dict(time_limit=60,mip_rel_gap=.01));assert s.x is not None,s.message;x=np.round(s.x);return x[:N],x[N:]
same=np.where(two>0,0,1.)
def rep(n,x):
    o=[V[j] for j in np.where(x>.5)[0]];wd=np.zeros((24,32),int);sr=np.empty((24,32),object)
    for l,i,b,s in o: wd[l,i]=b;sr[l,i]=s
    d=wd!=W['HX1017'];t=np.array([sum(et[s][k,l,i] for l,i,b,s in o) for k in range(len(H))]);print(f'{n}: E {xe@x:+.2f} points of closing chance [%.2f, %.2f], slow score {xs@x:.2f}, noise {xn@x:.2f}, in the 84 {r84@x:.2f}, (10,12) {[(b,s) for l,i,b,s in o if (l,i)==(10,12)]}, bits {wd.sum()}, heads changed {d.sum()}, widths'%tuple(np.percentile(t[J].sum(1),[2.5,97.5])),dict(sorted(collections.Counter(wd.ravel().tolist()).items())));return wd,sr,t

cons=[(xh,-xh,-.15,.15),(xs,-xs,-np.inf,0)]+[(r,-r,-.03*(r@x0),.03*(r@x0)) for r in Q];A,B=pair(np.concatenate([x2,-x2]),cons)
for n,x in(('HX1017',x0),('C',A),('D',B)): print(n,'E of 2-bit heads %+.2f, of the others %+.2f, slow %.2f, noise by quarter'%(x2@x,xh@x,xs@x),[round(float(r@x),1) for r in NQ],'in the 84 %.2f'%(r84@x))
wa,sa,ta=rep('C',A);wb,sb,tb=rep('D',B);t=ta-tb;print('A - B: E %+.2f [%.2f, %.2f] points; text halves %+.2f %+.2f; heads that differ %d'%(t.sum(),*np.percentile(t[J].sum(1),[2.5,97.5]),2*t[::2].sum(),2*t[1::2].sum(),(wa!=wb).sum()))
D=[(abs(e[sa[l,i]][l,i]-e[sb[l,i]][l,i]),l,i) for l in range(24) for i in range(32) if wa[l,i]!=wb[l,i]]
for x,l,i in sorted(D,reverse=True)[:16]: print(f'  {l}.{i} memory {mem[l,i]:.0f} width A {wa[l,i]} B {wb[l,i]} HX {W["HX1017"][l,i]} E A {e[sa[l,i]][l,i]:+.2f} B {e[sb[l,i]][l,i]:+.2f} a A {a[sa[l,i]][l,i]:+.3f} B {a[sb[l,i]][l,i]:+.3f}')
if sys.argv[1]!='dry':
    for n,wd,sr in(('C9',wa,sa),('D9',wb,sb)):
        y=copy.deepcopy(P['HX1017'])
        for l,k in enumerate(KY):
            for i in range(32):
                q=P[sr[l,i]]['plan'][k]
                for u,v in zip(y['plan'][k],q): u[i]=v[i]
        assert all((np.asarray(y['plan'][k][0])==wd[l]).all() for l,k in enumerate(KY));torch.save(y,R+f'E-0194/{n}.pt');print('saved',n)
