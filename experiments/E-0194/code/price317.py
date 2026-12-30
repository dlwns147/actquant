"""price317.py (= price300.py with the write period from env PER: PER = slots + 1; 1 = no queue: every write is encoded, no FP8 noise) OUT.npz SPEC[,SPEC] SET LO HI [B] (step 300 a): X's state prices taken again under the FILL write rule (meas299b.py: 8 slots fill, the 9th write folds all, ONE rounding), reference as in price271f / price293 with PLAN=none: exact state, KV 4 bit; KV prices beside them (they do not depend on the state's write rule: a check against p179h_k1).
A write's error at a width = what is stored after it minus the exact write of what was stored before (closed loop, all five widths side by side on the reference run's k v g beta): FP8 of v between folds, + the encode at a fold. S1 = sum of <L, error>, I = sum of squares, as price293.price_state; sums over a head's matrix in float64
usage as price293.py; price300.py cpu = the error terms rebuild the closed loop's own drift (no model)"""
import os,sys
os.environ['PLAN']='none';import torch,price293 as P
B,C,Q,Qf,W=P.B,P.C,P.Q,P.Qf,P.W;F64=torch.float64;PER=int(os.environ['PER'])
def enc1(T,c,iw,phase):
    """meas299.fold at one width for all heads"""
    n=len(T);y=lambda *a:torch.full((n,1,1),float(a[iw]),device=T.device);U=c['U'].contiguous();two=torch.full((n,1,1),iw==0,device=T.device,dtype=torch.bool)
    out,alt,ok,X=P.encw(T,c['w'],Qf.phase(phase,c['psi']),torch.zeros_like(T),two,y(3,3,7,31,127),y(2,1,1,1,1));e0=out-X;e1=alt-X;dd=e1*e1-e0*e0;dl=e1-e0;G=torch.where(ok,2*Q.LAM*dl,0.);Cc=torch.where(ok,dd.clamp_min(0)+Q.LAM*dd*(U*U).sum(-1,keepdim=True),1.)
    f=B.rsr(e0.contiguous(),dl.contiguous(),G.contiguous(),Cc.contiguous(),U);return torch.where(f,alt,out)
def errors(c,t0,S,X,put):
    """put(t, width index, error) for the conversion (t = 0) and after every write t (index t + 1)"""
    M=list(B.narrow(S,c,t0-1))
    for i in range(5): put(0,i,M[i]-S)
    for t in range(len(X[0])):
        k,v,g,be=(y[t] for y in X);dv=(be[:,None]*k)[:,:,None]*(Qf.fp8(v)-v)[:,None]
        for i in range(5):
            F=B.adv(M[i],k,v,g,be);Y=enc1(F,c,i,t0+(t+1)//PER-1) if (t+1)%PER==0 else F+dv;put(t+1,i,Y-F);M[i]=Y
    return M
def price_state(j,X,S,do,Lw,kept):
    n=len(S);R=n//32;c,t0=P.consts(j,n);S1=torch.zeros(2,5,n,dtype=F64,device=S.device);I=S1.clone();h={}
    def put(t,i,e):
        if h.get('t')!=t: h.update(t=t,L=[Lw.get(u,t) for u in(0,1)])
        s=torch.stack([(L*e).sum((-1,-2),dtype=F64) for L in h['L']]);S1[:,i]+=s;I[:,i]+=s*s
    errors(c,t0,S,X[1:],put);y=lambda z:z.view(*z.shape[:-1],R,32).movedim(-3,-1);s=slice(32*j,32*j+32);C.o['st_S1'][:,:,s]=y(S1);C.o['st_I'][:,:,s]=y(I)
P.price_state=price_state
if __name__=='__main__':
    if P.CPU:
        torch.manual_seed(0);B.rsr=lambda e0,dl,G,Cc,U:torch.zeros_like(e0,dtype=torch.bool);C.const=Q.rand_const('cpu');C.tt=torch.tensor([300]);n,T=32,40;r=torch.randn;k=r(T,n,128);k=k/k.norm(dim=-1,keepdim=True);X=[k,r(T,n,128),.85+.15*torch.rand(T,n),torch.rand(T,n)];S=(r(n,128,6)@r(n,6,128))*.3+r(n,128,128)*.2;c,t0=P.consts(5,n);E=S.clone();D=[torch.zeros_like(S) for _ in range(5)];big={}
        def put(t,i,e):
            if t: k_,v,g,be=(y[t-1] for y in X);D[i]=B.adv(D[i],k_,0*v,g,be)
            D[i]=D[i]+e;big.setdefault(i,[]).append(float(e.norm()))
        M=errors(c,t0,S,X,put)
        for t in range(T): E=B.adv(E,*(y[t] for y in X))
        z=[float((M[i]-E-D[i]).norm()/(M[i]-E).norm()) for i in range(5)];print('drift rebuilt from the error terms, relative rest a width',[f'{a:.1e}' for a in z],'| size at a fold over between folds',[round(b[-1],2) for b in big.values()]);assert max(z)<1e-3;print('CPU OK')
    else: P.main()
