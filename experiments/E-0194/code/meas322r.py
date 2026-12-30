"""meas322r.py (step 322 d on Qwen3.5-4B) = meas317.py + codec codes in g [P, 768]:
 3 the deployed fold codec in a basis rotated along the KEY axis by D H (random signs, Hadamard), undone after decoding = q, k rotated instead of the state (erase and write are covariant, the read is an inner product along that axis); the read weights wt of the row scale become their mean (R diag(w) R^T has a flat diagonal), the RSR basis U is rotated too
 4 the same without RSR and dither (nearest, flat weights) = the codec rcH of the Mamba-2 test | 5 not rotated, nearest, no RSR, no dither, weights kept | 6 as 5 with flat weights = rc of the Mamba-2 test
meas317.py OUT.npz PLANS.npz SPEC SET LO HI [CHUNK] (step 317, round i17) = meas299b.py with the write PERIOD a head: PLANS.npz q [P, 768] int: 0 = deployed write; P = n + 1 >= 1: FILL with n queue slots, the P-th write folds all and the matrix is rounded once (n = 0: rounded at every write, no queue, no FP8 noise, no write correction).
 g [P, 768]: rescale of each ROW of the matrix at a fold (the row scale is stored anyway): 0 none | 1 least squares <x,y>/<y,y> (Claude's gain-matched fold) | 2 norm kept <x,x>/<x,y> ; x = unrounded row, y = decoded row. selftest: python meas317.py cpu"""
import os,sys
A_=sys.argv[1:];CPU=A_[:1]==['cpu']
if CPU: os.environ['NOCOMPILE']='1'
sys.argv=[sys.argv[0],'x'] if not CPU else [sys.argv[0]]
import numpy as np,torch,price293 as P
B,C,Q,Qf=P.B,P.C,P.Q,P.Qf;PER=int(os.environ.get('PER','9'));C.rq=None;Old=P.Plan;SK=('q',)
def had(n):
    H=torch.ones(1,1)
    while len(H)<n: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)])
    return H/n**.5
R_=had(128)*(torch.randint(0,2,(128,),generator=torch.Generator().manual_seed(322))*2.-1)      # R x = H D x
def fold2(T,wt,psi,U,two,qm,u,t,g):
    if g in(0,1,2): return fold(T,wt,psi,U,two,qm,u,t)
    R=R_.to(T.device,T.dtype)
    if g in(3,4): T=R@T;U=R.to(U.dtype)@U
    if g!=5: wt=wt.mean(-1,keepdim=True).expand_as(wt)
    if g==3: Y=fold(T,wt,psi,U,two,qm,u,t)
    else: Y=P.encw(T,wt,torch.zeros_like(Qf.phase(t,psi)),torch.zeros_like(T),two,qm,u)[0]
    return R.T@Y if g in(3,4) else Y
def fold(T,wt,psi,U,two,qm,u,t):
    """one encode of T by the deployed codec without write correction -> what is stored"""
    out,alt,ok,X=P.encw(T,wt,Qf.phase(t,psi),torch.zeros_like(T),two,qm,u);e0=out-X;e1=alt-X;dd=e1*e1-e0*e0;dl=e1-e0;G=torch.where(ok,2*Q.LAM*dl,0.);Cc=torch.where(ok,dd.clamp_min(0)+Q.LAM*dd*(U*U).sum(-1,keepdim=True),1.)
    f=B.rsr(e0.contiguous(),dl.contiguous(),G.contiguous(),Cc.contiguous(),U.contiguous());return torch.where(f,alt,out)
class Plan(Old):
    def __init__(s,j,iw,S=None,kept=None):
        super().__init__(j,iw,S,kept);s.n=0;s.r=None
        if C.rq is not None:
            m=C.rq[:,j].reshape(-1);assert len(m)==len(iw) and kept is None;s.r=m.nonzero()[:,0]
            if not len(s.r): s.r=None
        if s.r is not None: w,psi,U,h,two,qm,u=s.a;i=s.r;t0=s.t0 if torch.is_tensor(s.t0) else torch.full((len(iw),),s.t0,device=iw.device);s.b=(w[i],psi[i],U[i],two[i],qm[i],u[i]);s.tb=t0[i];s.T=s.M[i].clone();pr=m[i];gg=C.gn[:,j].reshape(-1)[i][:,None,None];s.G=[(int(p),(pr==p).nonzero()[:,0]) for p in pr.unique().tolist()];s.gc=gg[:,0,0].long();gg=torch.where(gg>2,torch.zeros_like(gg),gg);s.g=gg if bool((gg>0).any()) else None
    def step(s,t,x):
        if s.r is None: return super().step(t,x)
        i=s.r;q,k,v,g,be=(y[i] for y in x);F=B.adv(s.T,k,v,g,be);oq=(q[:,None]@F)[:,0];S0=s.T;s.n+=1
        s.T=torch.baddbmm(F,(be[:,None]*k)[:,:,None],(Qf.fp8(v)-v)[:,None])
        for p,z in s.G:
            if s.n%p: continue
            X=F[z];Y=torch.empty_like(X);gz=s.gc[z]
            for c in gz.unique().tolist(): i_=(gz==c).nonzero()[:,0];Y[i_]=fold2(X[i_],*(y[z][i_] for y in s.b),s.tb[z][i_]+s.n//p-1,c)
            if s.g is not None: c=(X*Y).sum(-1,keepdim=True);a=c/(Y*Y).sum(-1,keepdim=True).clamp_min(1e-30);b=torch.where(c>0,(X*X).sum(-1,keepdim=True)/c.clamp_min(1e-30),1.).clamp(.5,2.);h=s.g[z];Y=Y*torch.where(h==1,a,torch.where(h==2,b,1.))
            s.T=s.T.index_copy(0,z,Y)
        S,S1,o=super().step(t,x);o=o.index_copy(0,i,oq.to(o.dtype));return S.index_copy(0,i,S0.to(S.dtype)),S1.index_copy(0,i,F.to(S1.dtype)),o
P.Plan=Plan;bits=P.bits
def rows(plans,R,copies):
    if plans[0][0] is None: C.rq=None;return bits(plans,R,copies)      # the teacher's row: nothing lowered, no write rule
    bits([(s,k) for s,k in plans],R,copies);C.rq=torch.tensor(np.stack([RQ[id(s)] for s,_ in plans]),device=C.first.device).view(-1,1,24,32).expand(-1,R,-1,-1).reshape(-1,24,32);C.gn=torch.tensor(np.stack([GN[id(s)] for s,_ in plans]),device=C.first.device).view(-1,1,24,32).expand(-1,R,-1,-1).reshape(-1,24,32);assert C.rq.shape==C.iw.shape==C.gn.shape
P.bits=rows;RQ={};GN={}
def main():
    B.chk();out,pl,sp,st,lo,hi=A_[:6];ch=int(A_[6]) if len(A_)>6 else 26;z=np.load(pl);s,k,rq=z['s'].astype(int),z['k'].astype(int),z['q'].astype(int);n=len(s);assert s.shape==rq.shape==(n,768) and k.shape==(n,64);assert not os.path.exists(out)
    X=B.rows(sp,st)[int(lo):int(hi)];w=int(list(B.SS)[0]);R=[];sl=[s[j] for j in range(n)];[(RQ.__setitem__(id(a),rq[j]),GN.__setitem__(id(a),z['g'][j].astype(int))) for j,a in enumerate(sl)];m=B.install();C.const=Q.Const();P.ours();B.SS[:]=[w]
    for x in X:
        r=np.full(n,np.nan)
        with torch.no_grad():
            assert P.base(m,[x]);th=P.teacher(m)
            for a in range(0,n,ch): P.setrows([(sl[j],k[j]) for j in range(a,min(n,a+ch))]);r[a:a+ch]=P.measure(m,th)
        R.append(r);print(x['rid'],(r/2.048).round(2).tolist(),f'{torch.cuda.max_memory_allocated()/2**30:.0f} GB',flush=True)
    np.savez(out,kl=np.array(R)[:,None],rids=[x['rid'] for x in X],s=s,k=k,q=rq,names=z['names'],win=[w]);print('ok')
if CPU:
    torch.manual_seed(0);n=32;T_=40;Rn=torch.randn;B.rsr=lambda e0,dl,G,Cc,U:torch.zeros_like(e0,dtype=torch.bool);C.const=Q.rand_const('cpu');C.tt=torch.tensor([300]);k=Rn(T_,n,128);k=k/k.norm(dim=-1,keepdim=True);X=[Rn(T_,n,128)/11,k,Rn(T_,n,128),.85+.15*torch.rand(T_,n),torch.rand(T_,n)];S=(Rn(n,128,6)@Rn(n,6,128))*.3+Rn(n,128,128)*.2;iw=torch.arange(n)%5
    def run(q,g=None):
        C.rq=q;C.gn=torch.zeros_like(q) if q is not None and g is None else g;p=Plan(5,iw,S);E=p.T.clone() if p.r is not None else None;o=[];e=[]
        for t in range(T_):
            x=[y[t] for y in X];o.append(p.step(t,x)[2])
            if E is not None: E=B.adv(E,*[y[p.r] for y in x[1:]]);e.append(((p.T-E).flatten(1).norm(dim=1)/E.flatten(1).norm(dim=1)))
        return torch.stack(o),e
    Z=lambda f:torch.tensor([f(h) for h in range(32)]).view(1,1,32).expand(1,24,32).clone();a,_=run(None);b,_=run(Z(lambda h:0));assert torch.equal(a,b)
    c9,e9=run(Z(lambda h:9));c3,e3=run(Z(lambda h:3));mx,em=run(Z(lambda h:9 if h<16 else 3));assert torch.equal(mx[:,:16],c9[:,:16]) and torch.equal(mx[:,16:],c3[:,16:]);hh,_=run(Z(lambda h:9 if h<16 else 0));assert torch.equal(hh[:,:16],c9[:,:16]) and torch.equal(hh[:,16:],a[:,16:])
    for w in range(5): f=[run(Z(lambda h:p))[1][-1][iw==w].mean() for p in(1,2,4,9,17)];print('width index',w,'distance from exact, period 1 2 4 9 17',[round(float(y),4) for y in f],'gain ls / norm at 9',[round(float(run(Z(lambda h:9),Z(lambda h:q))[1][-1][iw==w].mean()),4) for q in(1,2)])
    assert torch.allclose(R_@R_.T,torch.eye(128),atol=1e-5)
    for c in(3,4,5,6): print('code',c,'distance from exact by width index',[round(float(run(Z(lambda h:9),Z(lambda h:c))[1][-1][iw==w].mean()),4) for w in range(5)])
    y,_=run(Z(lambda h:9),Z(lambda h:3 if h<16 else 0));assert torch.equal(y[:,16:],c9[:,16:]) and not torch.equal(y[:,:16],c9[:,:16])
    print('CPU OK')
else: main()
