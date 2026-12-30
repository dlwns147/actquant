"""meas299c.py (= meas299b.py with the write correction off in the deployed rule, p149; = meas299.py, teacher row repaired) OUT.npz PLANS.npz SPEC SET LO HI [CHUNK] (step 299) = meas294.py with a WRITE RULE a head: PLANS.npz has q [P, 768]: 0 = the deployed write (the stored matrix rounded at every write behind the exact FP8 queue of 8), 1 = FILL (E-0187's Q9 / PACE's periodic encoding at the same bytes):
 the same 8 slots hold the last 0 to 8 writes (k BF16 once a key head, v FP8, the two gates: 264 B a slot a head); the 9th write folds all of them into the matrix, which is rounded once. Between folds nothing old is rounded: total = exact recurrence of (stored matrix + slots). No write correction under FILL (its constants belong to the other rule); same codec, scales, dither phase (one step a fold), RSR.
 selftest: python meas299.py cpu"""
import os,sys
A_=sys.argv[1:];CPU=A_[:1]==['cpu']
if CPU: os.environ['NOCOMPILE']='1'
sys.argv=[sys.argv[0],'x'] if not CPU else [sys.argv[0]]
import numpy as np,torch,price293 as P
B,C,Q,Qf=P.B,P.C,P.Q,P.Qf;PER=int(os.environ.get('PER','9'));C.rq=None;Old=P.Plan;SK=('q',)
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
        if s.r is not None: w,psi,U,h,two,qm,u=s.a;i=s.r;t0=s.t0 if torch.is_tensor(s.t0) else torch.full((len(iw),),s.t0,device=iw.device);s.b=(w[i],psi[i],U[i],two[i],qm[i],u[i]);s.tb=t0[i];s.T=s.M[i].clone()
    def step(s,t,x):
        if s.r is None: return super().step(t,x)
        i=s.r;q,k,v,g,be=(y[i] for y in x);F=B.adv(s.T,k,v,g,be);oq=(q[:,None]@F)[:,0];S0=s.T;s.n+=1
        if s.n%PER==0: s.T=fold(F,*s.b,s.tb+s.n//PER-1)
        else: s.T=torch.baddbmm(F,(be[:,None]*k)[:,:,None],(Qf.fp8(v)-v)[:,None])
        S,S1,o=super().step(t,x);o=o.index_copy(0,i,oq.to(o.dtype));return S.index_copy(0,i,S0.to(S.dtype)),S1.index_copy(0,i,F.to(S1.dtype)),o
P.Plan=Plan;bits=P.bits
def rows(plans,R,copies):
    if plans[0][0] is None: C.rq=None;return bits(plans,R,copies)      # the teacher's row: nothing lowered, no write rule
    bits([(s,k) for s,k in plans],R,copies);C.rq=torch.tensor(np.stack([RQ[id(s)] for s,_ in plans]),device=C.first.device).view(-1,1,24,32).expand(-1,R,-1,-1).reshape(-1,24,32);assert C.rq.shape==C.iw.shape
P.bits=rows;RQ={}
def main():
    B.chk();out,pl,sp,st,lo,hi=A_[:6];ch=int(A_[6]) if len(A_)>6 else 26;z=np.load(pl);s,k,rq=z['s'].astype(int),z['k'].astype(int),z['q'].astype(bool);n=len(s);assert s.shape==rq.shape==(n,768) and k.shape==(n,64);assert not os.path.exists(out)
    X=B.rows(sp,st)[int(lo):int(hi)];w=int(list(B.SS)[0]);R=[];sl=[s[j] for j in range(n)];[RQ.__setitem__(id(a),rq[j]) for j,a in enumerate(sl)];m=B.install();C.const=Q.Const();C.const.z['h'].zero_();print('NO WRITE CORRECTION: h set to 0',flush=True);P.ours();B.SS[:]=[w]
    for x in X:
        r=np.full(n,np.nan)
        with torch.no_grad():
            assert P.base(m,[x]);th=P.teacher(m)
            for a in range(0,n,ch): P.setrows([(sl[j],k[j]) for j in range(a,min(n,a+ch))]);r[a:a+ch]=P.measure(m,th)
        R.append(r);print(x['rid'],(r/2.048).round(2).tolist(),f'{torch.cuda.max_memory_allocated()/2**30:.0f} GB',flush=True)
    np.savez(out,kl=np.array(R)[:,None],rids=[x['rid'] for x in X],s=s,k=k,q=rq,names=z['names'],win=[w]);print('ok')
if CPU:
    torch.manual_seed(0);n=32;T_=40;Rn=torch.randn;B.rsr=lambda e0,dl,G,Cc,U:torch.zeros_like(e0,dtype=torch.bool);C.const=Q.rand_const('cpu');C.tt=torch.tensor([300]);k=Rn(T_,n,128);k=k/k.norm(dim=-1,keepdim=True);X=[Rn(T_,n,128)/11,k,Rn(T_,n,128),.85+.15*torch.rand(T_,n),torch.rand(T_,n)];S=(Rn(n,128,6)@Rn(n,6,128))*.3+Rn(n,128,128)*.2;iw=torch.arange(n)%5
    def run(rq,per):
        global PER
        PER=per;C.rq=rq;p=Plan(5,iw,S);E=p.T.clone() if p.r is not None else None;o=[];e=[]
        for t in range(T_):
            x=[y[t] for y in X];o.append(p.step(t,x)[2])
            if E is not None: E=B.adv(E,*[y[p.r] for y in x[1:]]);e.append(float((p.T-E[:]).norm()/E.norm()))
        return torch.stack(o),e
    a,_=run(None,9);z=torch.zeros(1,24,32,dtype=torch.bool);b,_=run(z,9);assert torch.equal(a,b);one=z.clone();one[0,5,:16]=True;c,e=run(one,9);assert torch.equal(a[:,16:],c[:,16:]) and not torch.equal(a[:,:16],c[:,:16])
    print('no fold: distance from the exact recurrence (FP8 of v only)',round(run(one,10**6)[1][-1],5),'| folds every 9:',[round(e[i],3) for i in(7,8,17,39)],'| every write',round(run(one,1)[1][-1],3));print('CPU OK')
else: main()
