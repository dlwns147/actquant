"""price293.py (step 293): the prices of price271f.py taken at a bit plan the queue has really reached (env PLAN), not at the exact state with KV 4 bit.
PLAN = npz with s [768] widths 8 6 4 3 2 (32 * state layer + head) and k [64] widths 4 3 2 (32 * (0 K | 1 V) + 4 * attention layer + head); empty or 'none' = price271f's own reference (exact state, KV 4 bit)
REFERENCE RUN = the plan, one window [s, s + 2048), all windows of a text in one batch
  state  converted at s by narrow(), then the deployed write in closed loop at every head's own width, on this run's k, v, g, beta. Token t reads the exact write of what was stored after t - 1 (matrix + queue), as price_state's S1r
  KV     stored before s (K j < s, V j < s - 128): the chain 4 > 3 > 2. Stored from s on: coded fresh at the plan's width, as the engine does and as price271f prices it. Exact window unchanged
ADJOINT  straight through every rounding: the exact recurrence, linearised at the STORED states of the plan's run
TWO OBJECTIVES, one backward pass: every window lies twice in the batch, copy 0 ends in kl = sum over positions of KL(teacher || plan) (teacher = price271f's reference run on the same tokens, no sampling), copy 1 in dr = sum of log p(label), labels drawn from the plan's output (price103's seed rule).
  The codec runs once for both copies. Lw (adjoint after every write) lies in FP16 with a scale a write and head: two objectives in FP32 need 26 GB; the rounding is 3e-4 of a product, the codec's own path noise is 2 to 10 % (r3608)
PRICE of a unit at a width BELOW its plan width: error of a write = codec there minus codec at the plan's width, both in closed loop on the plan run's inputs, both converted at s. S1 = signed sum of <L, difference>, I = sum of its square a write (state: a head's matrix; KV: a token of a head). NaN at and above the plan's width
OUT.npz  kl, N (= dr's value) [text, s]; st_kl_S1 st_dr_S1 st_dr_I [text, s, 768, widths 2 3 4 6 8]; kv_kl_S1 kv_dr_S1 kv_dr_I [text, s, 64, (to 3, to 2)]; plan_s, plan_k (16 = exact), plan = both; rids, s. Raw float64. kl_S1 > 0 = the cut raises the KL
usage  price293.py OUT.npz SPEC[,SPEC] SET LO HI [B = 1]     goes on after the texts already in OUT.npz
       price293.py check OUT.npz SPEC SET LO [s = 4096]      GPU, checks A B C D on text LO; OUT.npz = the numbers of D
       price293.py cpu                                       CPU, no model"""
import os,sys,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);A_=sys.argv[1:];CPU=A_[:1]==['cpu']
for a,b in dict(KVC='KIVI179',KREF='4',KVSIGN='1',STATE='1',SEED='0',S='2048,4096,6144').items(): os.environ.setdefault(a,b)
if CPU: os.environ['NOCOMPILE']='1'
import zlib,numpy as np,torch,torch.utils.checkpoint as ck
import price271f as B      # imported, not exec'd: triton reads its kernel's source by file and line (r3666)
C,Q,Qf,G,W=B.C,B.Q,B.Qf,B.G,B.W;K=V=128;SG=B.SG;x2=Q.x2;SEED=int(os.environ['SEED']);KW=(3,2);F64=torch.float64
ATT0,MIX=B.AttW,B.AttW.mix
C.iw=C.kw=C.traj=C.buf=None;C.frozen=False;C.tap={};C.want=None;C.chk={};C.rec=None
assert W==(2,3,4,6,8) and B.KREF==4 and not B.WF
note=lambda n,x:C.chk.__setitem__(n,max(C.chk.get(n,0.),float(x)))
rel=lambda a,b:(a-b).norm(dim=(-1,-2))/b.norm(dim=(-1,-2)).clamp_min(1e-30)
# ---------------------------------------------------------------- the state codec with a width a head
def encw(x,w,d,corr,two,qm,u):
    """price102.enc with rows of different widths side by side: a run needs ONE width a head, not five. two [n, 1, 1] = 2 bit there; qm largest code; u step of a code"""
    hf,dv0,ip=Qf.hf,Q.dv0,Q.ip;wb=w[:,:,None];a=x.abs();fine=a.view(*x.shape[:2],-1,32).mean(-1).repeat_interleave(32,-1)
    r=hf((torch.where(two,fine,a.mean(-1,keepdim=True)).clamp_min(1e-20)/wb).sqrt());y0=dv0(x,r);c=hf((y0.abs()/qm).amax(1,keepdim=True));y1=dv0(y0,c)
    vv=r*torch.where(two,torch.where(y1>=0,1.,-1.)*torch.where(y1.abs()>=2,3.,1.),torch.round(y1).clamp(-qm,qm));ww=wb*wb;num=(ww*vv*x).sum(1,keepdim=True);den=(ww*vv.square()).sum(1,keepdim=True)
    c=hf(torch.where(den>0,num/den.clamp_min(1e-30),c));sp=r*c
    q=lambda y:torch.where(two,(2*torch.floor((torch.where(sp!=0,y/sp,0.)+2*d)*.5)+1).clamp(-3,3),torch.round(dv0(dv0(y,r),c)).clamp(-qm,qm))
    dec=lambda z:sp*torch.where(two,(z-2*d).clamp(-3,3),z)
    z=q(x);cap=u*Q.KAP*sp.abs();X=x+corr.maximum(-cap).minimum(cap);z1=torch.where(X==x,z,q(X));hit=x2(ip(dec(z1),x)>(1+Q.TAU)*ip(x,x));X=torch.where(hit,x,X);z=torch.where(hit,z,z1);out=dec(z)
    e=out-X;za=z+u*torch.where((e<0)==(sp>0),1.,-1.);return out,dec(za),(za.abs()<=qm)&(sp!=0)&(e!=0),X
def pstep(M,P,U,q,k,v,g,be,t,w,psi,Ur,h,two,qm,u):
    """price271f.pre at the plan's widths: -> stored total before the write, the read, and what the row walk needs"""
    S=M+P.transpose(1,2)@U;S1=B.adv(S,k,v,g,be);o=(q[:,None]@S1)[:,0]
    HP=x2(g)*(P-x2(be)*k[:,None]*(P@k[...,None]));HR=Qf.fp8(HP);A=x2(g)*(M-x2(be)*k[:,:,None]*(k[:,None]@M));T=A+HR[:,0,:,None]*U[:,0,None]
    out,alt,ok,X=encw(T,w,Qf.phase(t,psi),x2(h[:,0])*M+x2(h[:,1])*(A-M)+x2(h[:,2])*(T-A),two,qm,u)
    e0=out-X;e1=alt-X;dd=e1*e1-e0*e0;dl=e1-e0;Gg=torch.where(ok,2*Q.LAM*dl,0.);Cc=torch.where(ok,dd.clamp_min(0)+Q.LAM*dd*(Ur*Ur).sum(-1,keepdim=True),1.);ph,vh=Qf.fp8(be[:,None]*k),Qf.fp8(v)
    return S,S1,o,out,alt,e0.contiguous(),dl.contiguous(),Gg.contiguous(),Cc.contiguous(),torch.cat([HR[:,1:],ph[:,None]],1),torch.cat([U[:,1:],vh[:,None]],1)
def post2(o,alt,fl,AE,Qe,La,Lb):
    M=torch.where(fl,alt,o).view(AE.shape);e=M-AE+Qe;return M,torch.stack([(L*e).sum((-1,-2),dtype=F64) for L in(La,Lb)])
if not os.environ.get('NOCOMPILE'): pstep,post2=(torch.compile(f,dynamic=False) for f in(pstep,post2))
def consts(j,n): return Q.sel(C.const.rows(j,torch.arange(32,device=C.tt.device).repeat(n//32)),W),C.tt.repeat_interleave(32)[:n]
class Plan:
    """the heads of one layer (n = windows x 32), each at its own width iw [n] (index in W), in closed loop"""
    def __init__(s,j,iw,S=None,kept=None):
        n=len(iw);dev=iw.device;c,s.t0=consts(j,n);ar=torch.arange(n,device=dev);y=lambda *a:torch.tensor(a,device=dev,dtype=torch.float32)[iw][:,None,None]
        s.a=(c['w'],c['psi'],c['U'].contiguous(),c['h'][iw,ar],(iw==0)[:,None,None],y(3,3,7,31,127),y(2,1,1,1,1))
        s.M,s.P,s.U=(z.to(dev) for z in kept) if kept else (B.narrow(S,c,s.t0-1)[iw,ar],torch.zeros(n,8,K,device=dev),torch.zeros(n,8,V,device=dev))
    def step(s,t,x):
        """x = q, k, v, g, be of token t -> stored total it finds, exact write of that, read"""
        S,S1,o,out,alt,e0,dl,Gg,Cc,s.P,s.U=pstep(s.M,s.P,s.U,*x,s.t0+t,*s.a);s.M=torch.where(B.rsr(e0,dl,Gg,Cc,s.a[2]),alt,out);return S,S1,o
    def total(s): return s.M+s.P.transpose(1,2)@s.U
# ---------------------------------------------------------------- the scan: forward, adjoint, prices
def scan(j,X,S):
    """-> reads [T, n, V]; what is stored before every SG-th token (on the host: 24 layers of it do not fit on the card)"""
    T=len(X[0]);o=torch.empty_like(X[2]);kept=[];p=None if C.iw is None else Plan(j,C.iw[:,j].reshape(-1),S)
    for t in range(T):
        x=[y[t] for y in X]
        if t%SG==0 and C.traj is not None: kept.append(tuple(z.cpu() for z in((S,) if p is None else (p.M,p.P,p.U))))
        if p is None: S,o[t]=B.fstep(S,*x)
        else: o[t]=p.step(t,x)[2]
    return o,kept
def scan_frozen(j,X,S):
    """check C. Row 0 runs the codec; all rows, 0 too, follow the exact recurrence + row 0's rounding of each write (stored - exact write). So a put-in error is carried by the recurrence alone and no codec reacts to it: the function whose derivative the adjoint is"""
    n=len(S);RX,kept=C.rec[j];RX=[y.to(S.device) for y in RX];iw=C.iw[:1,j].reshape(-1);p=Plan(j,iw,kept=kept[0]);Z=p.total().repeat(n//32,1,1);o=torch.empty_like(X[2]);I=C.inj.get(('S',j)) or {}      # the roundings are those of the PRICING run (its inputs, its stored states), not of one more run that rounds its own way
    for t in range(len(o)):
        if t and t%SG==0: p=Plan(j,iw,kept=kept[t//SG])
        x=[y[t] for y in X];_,S1,_=p.step(t,[y[t] for y in RX]);Z,o[t]=B.fstep(Z,*x);Z=Z+(p.total()-S1).repeat(n//32,1,1)
        for r,h,e in I.get(t,()): Z[32*r+h]+=e
    return o
def replay(j,kept,X,a,b):
    """-> [(stored total before token t, kS, r, w, its exact write)], t = a .. b - 1, and the codec after b - 1"""
    st=[];p=Plan(j,C.iw[:,j].reshape(-1),kept=kept) if C.iw is not None else None;S=kept[0].to(X[0].device) if p is None else None
    for t in range(a,b):
        x=[y[t] for y in X]
        if p is not None: S=p.step(t,x)[0]
        kS,r,w,S1=B.sstep(S,*x[1:]);st.append((S,kS,r,w,S1));S=S1
    return st,S if p is None else p.M
class Lbuf:
    """adjoint after every write, [objective, T + 1, n, K, V], FP16 with one scale a matrix"""
    def __init__(s,T,n,dev): s.z=torch.empty(2,T+1,n,K,V,dtype=torch.float16,device=dev);s.m=torch.empty(2,T+1,n,1,1,device=dev)
    def put(s,u,t,L): m=(L.abs().amax((-1,-2),keepdim=True)/6e4).clamp_min(1e-30);s.m[u,t]=m;s.z[u,t]=L/m
    def get(s,u,t): return s.z[u,t].float()*s.m[u,t]
class ScanP(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,g,be,S,j):
        ctx.j=j;ctx.save_for_backward(q,k,v,g,be);n=len(S);X=[y[:,:n] for y in(q,k,v,g,be)]
        if C.frozen: return scan_frozen(j,X,S)
        if C.traj is not None and j in C.traj: o=C.traj[j][0].to(q.device)      # second pass of the checkpointed layer: the SAME trajectory, not one more that rounds its own way
        else:
            o,kept=scan(j,X,S)
            if C.traj is not None: C.traj[j]=(o.cpu(),kept)
        return o.repeat(1,q.shape[1]//n,1)
    @staticmethod
    def backward(ctx,do):
        X=ctx.saved_tensors;j=ctx.j;kept=C.traj.pop(j)[1];n=len(kept[0][0]);T=len(do);assert X[0].shape[1]==2*n;X=[y[:,:n] for y in X];q,k,v,g,be=X;D=(do[:,:n],do[:,n:]);gr=[[torch.empty_like(y) for y in X] for _ in D];L=[torch.zeros(n,K,V,device=do.device) for _ in D]
        if C.buf is None: C.buf=Lbuf(T,n,do.device)
        for i in range(len(kept)-1,-1,-1):
            a,b=i*SG,min(T,(i+1)*SG);st,end=replay(j,kept[i],X,a,b)
            if i+1<len(kept): note('state replayed for the adjoint against the forward run',rel(end,kept[i+1][0].to(end)).max())
            for t in range(b-1,a-1,-1):
                S,kS,r,w,S1=st.pop()
                for u in(0,1):
                    C.buf.put(u,t+1,L[u])
                    if C.want and u==0 and (j,t)==C.want[:2]: C.tap['L']=L[u][:32].clone()
                    *d,L[u]=B.bstep(L[u],S1,S,kS,r,w,q[t],k[t],g[t],be[t],D[u][t])
                    for z,y in zip(gr[u],d): z[t]=y
        for u in(0,1): C.buf.put(u,0,L[u])
        if C.rec is not None: C.rec[j]=([y[:,:32].cpu() for y in X],[tuple(z[:32] for z in y) for y in kept])
        if C.want and j==C.want[0]: C.tap.update(X=[y[:,:32].clone() for y in X],kept=[[z[:32] for z in y] for y in kept])
        price_state(j,X,C.pS[j],D[1],C.buf,kept);return (*(torch.cat(z,1) for z in zip(*gr)),None,None)
def price_state(j,X,S,do,Lw,kept):
    """all five widths in closed loop (price271f.pre). One write gives <L, codec there - exact write> a width; the plan's width is taken off BEFORE the square. S = exact state at s"""
    n=len(S);R=n//32;c,t0=consts(j,n);cc=(c['w'],c['psi'],c['U'],c['h'],c['a']);dev=S.device;ar=torch.arange(n,device=dev);iw=None if C.iw is None else C.iw[:,j].reshape(-1);S1=torch.zeros(2,len(W),n,dtype=F64,device=dev);I=S1.clone();rd=S1[1].clone()
    off=lambda s:s if iw is None else s-s[...,iw,ar][...,None,:]
    def add(s): s=off(s);S1.add_(s);I.add_(s*s)
    M=B.narrow(S,c,t0-1);add(torch.stack([(Lw.get(u,0)*(M-S)).sum((-1,-2),dtype=F64) for u in(0,1)]));P=torch.zeros(n,8,K,device=dev);U=torch.zeros(n,8,V,device=dev);E=S if iw is None else torch.zeros_like(S)      # E is taken off every width alike: it matters only where the reference is the exact state
    for t in range(len(do)):
        if t%SG==0 and iw is not None: note('plan width inside the five-width loop against the forward run',rel(M[iw,ar],kept[t//SG][0].to(dev)).max())
        x=[y[t] for y in X];r,o,alt,e0,dl,Gg,Cc,U5,AE,Qe,P,U=B.pre(M,P,U,E,*x,do[t],t0+t,*cc);rd+=off(r);M,z=post2(o,alt,B.rsr(e0,dl,Gg,Cc,U5),AE,Qe,Lw.get(0,t+1),Lw.get(1,t+1));add(z)
        if iw is None: E=B.adv(E,*x[1:])
    y=lambda z:z.view(*z.shape[:-1],R,32).movedim(-3,-1);s=slice(32*j,32*j+32);C.o['st_S1'][:,:,s]=y(S1);C.o['st_I'][:,:,s]=y(I);note('dr S1 of the state by write against by read, a layer',(S1[1]-rd).abs().max()/S1[1].abs().max().clamp_min(1e-30))
# ---------------------------------------------------------------- KV
def tables(x,role,P):
    """x [rows, 4 heads, N, D] exact -> {width: what is stored}: before the cut the engine's chain 4 > 3 > 2, after it fresh codes"""
    x=x.bfloat16();N=x.shape[2];old=(torch.arange(N,device=x.device)<P-(0 if role=='K' else 128))[:,None];c4=B.ourc9(x,role,16,4);c3=B.ourc9(c4,role,4,3);c2=B.ourc9(c3,role,3,2);return {4:c4,3:torch.where(old,c3,B.ourc9(x,role,16,3)),2:torch.where(old,c2,B.ourc9(x,role,16,2))}
def pick(Y,b): return torch.where((b==4)[:,:,None,None],Y[4],torch.where((b==3)[:,:,None,None],Y[3],Y[2]))
widths=lambda li,ro:C.kw[:,32*ro+4*li:32*ro+4*li+4]
def offsets(kv,li):
    """stored minus exact at the plan"""
    kp=B.keep(torch.arange(kv.shape[3],device=kv.device),C.first);return torch.stack([(pick(tables(kv[ro],role,C.Sx),widths(li,ro)).to(kv)-kv[ro].bfloat16().to(kv))*kp for ro,role in enumerate('KV')])
class AttP(torch.autograd.Function):
    """price179h's AttW with the plan's codes; reads split by write only, not by read time"""
    @staticmethod
    def forward(ctx,q,k,v,li,sc):
        p=C.past[li][0];kv=torch.cat([p.repeat(1,len(q)//p.shape[1],1,1,1),torch.stack([k,v])],3);of=offsets(kv,li)
        if C.frozen: of=C.rec['kv',li].to(of).expand_as(of)      # check C: the pricing run's rounding for all
        elif C.rec is not None: C.rec['kv',li]=of[:,:1].cpu()
        ctx.save_for_backward(q,kv,of);ctx.li,ctx.sc=li,sc;return torch.cat([B.satt9(q[:,:,a:b],*MIX(kv,of,li,a,b,t),sc) for a,b,t in B.chunks()],2)
    @staticmethod
    def backward(ctx,do):
        q,kv,of=ctx.saved_tensors;P=C.Sx;dq=torch.zeros_like(q);dx=torch.zeros_like(kv[:,:,:,P:]);m=P+B.HOR-128;gp=torch.zeros(*kv.shape[:3],m,kv.shape[-1],device=kv.device,dtype=kv.dtype)
        for a,b,t in B.chunks():
            *x,lo,M=MIX(kv,of,ctx.li,a,b,t)
            with torch.enable_grad(): z=[y.detach().requires_grad_() for y in(q[:,:,a:b],*x)];gr=torch.autograd.grad(B.satt9(*z,lo,M,ctx.sc),z,do[:,:,a:b])
            dq[:,:,a:b]=gr[0]
            for r in(0,1): dx[r,:,:,:b]+=gr[1+r][:,:,P:];e=(P+t,lo)[r];gp[r,:,:,:e]+=gr[1+r][:,:,:e]
            gp[1,:,:,lo:lo+gr[3].shape[2]]+=gr[3]
        price_kv(ctx.li,gp,kv[:,:,:,:m]);return dq,dx[0],dx[1],None,None
def price_kv(li,gp,kv):
    if C.want and li==C.want[2]: C.tap.update(gp=gp[:,0].clone(),kv=kv[:,0].clone())
    kp=B.keep(torch.arange(kv.shape[3],device=kv.device),C.first)
    for ro,role in enumerate('KV'):
        Y=tables(kv[ro],role,C.Sx);p=pick(Y,widths(li,ro)).to(kv);h=slice(32*ro+4*li,32*ro+4*li+4)
        for ic,w in enumerate(KW): s=(gp[ro]*(Y[w].to(kv)-p)*kp).sum(-1,dtype=F64);C.o['kv_S1'][:,h,ic]=s.sum(-1);C.o['kv_I'][:,h,ic]=(s*s).sum(-1)
def ours(on=True): B.ScanW,B.AttW=(ScanP,AttP) if on else (B.ScanF,ATT0)      # price103's fw and attn look these two up when they run
# ---------------------------------------------------------------- one text
def base(m,X):
    """price103.prefix = the exact run up to the last s; keeps its rows once, setrows() copies them"""
    B.prefix(m,X)
    if not C.rows: return False
    C.b=dict(rows=C.rows,first=C.first,tt=C.tt,pS=C.pS,ptail=C.ptail);C.past={l:[y[0]] for l,y in C.past.items()};C.I=torch.tensor([B.ids(C.X[i])[s:s+B.HOR+1] for i,s in C.rows],device=G.dev)
    C.u=[torch.tensor(np.random.default_rng([SEED,zlib.crc32(C.X[i]['rid'].encode()),1]).random(len(B.ids(C.X[i]))+1)[s:s+B.HOR]) for i,s in C.rows];return True
def setrows(plans,copies=1):
    """plans = [(s [768] or None, k [64])]: every window once a plan in the scans, and copies times that in everything else"""
    n=len(plans);b=C.b;R=len(b['rows']);C.rows=b['rows']*(n*copies);C.first=b['first'].repeat(n*copies);C.ptail={j:y.repeat(n*copies,1,1) for j,y in b['ptail'].items()};C.tt=b['tt'].repeat(n);C.pS={j:y.repeat(n,1,1) for j,y in b['pS'].items()};bits(plans,R,copies)
def bits(plans,R,copies):
    ex=[s is None for s,_ in plans];assert all(ex) or not any(ex);dev=C.first.device;C.iw=None if ex[0] else torch.tensor(np.stack([[W.index(int(x)) for x in s] for s,_ in plans]),device=dev).view(-1,1,24,32).expand(-1,R,-1,-1).reshape(-1,24,32)
    C.kw=torch.tensor(np.stack([np.asarray(k,int) for _,k in plans]),device=dev).repeat_interleave(R,0).repeat(copies,1)
def body(m,grad):
    C.mode='win';h=m.model.embed_tokens(C.I[:,:-1]).repeat(len(C.rows)//len(C.I),1,1)
    if grad: h.requires_grad_();m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False));m.train()
    else: m.eval()
    ps=torch.tensor([s for _,s in C.rows],device=G.dev)[:,None]+torch.arange(B.HOR,device=G.dev);return h,m.model(inputs_embeds=h,position_ids=ps,use_cache=False).last_hidden_state
def klpart(m,y,th):
    """KL(teacher || y) summed over positions, double: cuts are told apart by 1e-3 of a sum of 2,048 terms"""
    a,b=(torch.log_softmax(m.lm_head(z).double(),-1) for z in(th,y));return (a.exp()*(a-b)).sum((-1,-2))
def drpart(m,y,a):
    """price103.tail: labels drawn once from this run's own law, kept for the recomputed pass"""
    l=torch.log_softmax(m.lm_head(y).float(),-1)
    if a not in C.lab:
        z=torch.zeros(l.shape[:2],dtype=torch.long,device=l.device)
        with torch.no_grad():
            for r in range(len(l)):
                for b in range(0,l.shape[1],64): c=l[r,b:b+64].double().exp().cumsum(-1);z[r,b:b+64]=torch.searchsorted(c,(C.u[r][a+b:a+b+len(c)].to(c)*c[:,-1])[:,None])[:,0].clamp(max=l.shape[-1]-1)
        if B.LAB=='own': z=C.I[:,1+a:1+a+l.shape[1]].to(z).repeat(len(l)//len(C.I),1)      # LAB=own: the text's tokens, the same in every run (check A2: tells label flips from code)
        C.lab[a]=z
    return l.gather(-1,C.lab[a][...,None])[...,0].sum(1)
def teacher(m):
    C.traj=None;setrows([(None,[4]*64)])
    with torch.no_grad(): return body(m,False)[1]
@torch.no_grad()
def measure(m,th,prep=None):
    """KL a row of a run without gradient; rows as set by setrows()"""
    C.traj=None;prep and prep();y=body(m,False)[1];n=len(y);c=max(8,192//n);t=th.repeat(n//len(th),1,1);return sum(klpart(m,y[:,a:a+c],t[:,a:a+c]) for a in range(0,B.HOR,c)).cpu().numpy()
def price(m,th,plan):
    """-> dict of arrays [window, ..], NaN at and above the plan's width"""
    R=len(C.b['rows']);dev=G.dev;z=lambda *s:torch.zeros(*s,dtype=F64,device=dev);C.o=dict(st_S1=z(2,R,768,5),st_I=z(2,R,768,5),kv_S1=z(2*R,64,2),kv_I=z(2*R,64,2));C.lab={};C.traj={};setrows([plan],2);c,d=max(16,192//R),max(64,1024//R//64*64);f=lambda *a:ck.checkpoint(*a,use_reentrant=False)
    with torch.enable_grad():
        h,y=body(m,True);kl=sum(f(klpart,m,y[:R,a:a+c],th[:,a:a+c]) for a in range(0,B.HOR,c));N=sum(f(drpart,m,y[R:,a:a+d],a) for a in range(0,B.HOR,d));torch.autograd.grad(kl.sum()+N.double().sum(),h)
    C.traj=C.buf=None;return dict(finish(C.o,plan),kl=kl.detach().cpu().numpy(),N=N.detach().double().cpu().numpy())
def finish(o,plan):
    o={n:x.cpu().numpy() for n,x in o.items()};R=o['st_S1'].shape[1];s,k=plan;ks,ki=(o[n].reshape(2,R,64,2) for n in('kv_S1','kv_I'));ms=np.ones((768,5),bool) if s is None else np.array(W)[None]<np.asarray(s)[:,None];mk=np.array(KW)[None]<np.asarray(k)[:,None]
    return dict(st_kl_S1=np.where(ms,o['st_S1'][0],np.nan),st_dr_S1=np.where(ms,o['st_S1'][1],np.nan),st_dr_I=np.where(ms,o['st_I'][1],np.nan),kv_kl_S1=np.where(mk,ks[0],np.nan),kv_dr_S1=np.where(mk,ks[1],np.nan),kv_dr_I=np.where(mk,ki[1],np.nan))
def getplan():
    f=os.environ.get('PLAN') or 'none'
    if f=='none': return None,np.full(64,4)
    z=np.load(f);s,k=z['s'].astype(int),z['k'].astype(int);assert s.shape==(768,) and k.shape==(64,) and set(s)<=set(W) and set(k)<={4,3,2},f;return s,k
def main():
    B.chk();out,sp,st,lo,hi=A_[:5];n=int(A_[5]) if len(A_)>5 else 1;plan=getplan();A=B.rows(sp,st);X=A[int(lo):int(hi)];ps=np.full(768,16) if plan[0] is None else plan[0];SS=B.SS
    fix=dict(s=np.array(SS),plan_s=ps,plan_k=np.asarray(plan[1]),plan=np.concatenate([ps,plan[1]]),widths=np.array(W),kv_to=np.array(KW),hor=B.HOR,seed=SEED,spec=sp,set=st,kvsign=B.SIGN);o={};done=0
    if os.path.exists(out):
        z=np.load(out);assert all(np.array_equal(z[a],b) for a,b in fix.items()) and z['rids'].tolist()==[x['rid'] for x in X[:len(z['rids'])]],(out,'is another run');done=len(z['rids']);o={a:[z[a]] for a in z.files if a[:3] in('st_','kv_') and a!='kv_to' or a in('kl','N')}
    print('texts',len(A),'taken',len(X),'there',done,'| state',{w:int((ps==w).sum()) for w in sorted(set(ps.tolist()))},'KV',{w:int((fix['plan_k']==w).sum()) for w in(4,3,2)},flush=True)
    if done>=len(X): return print('ok')
    m=B.install();C.const=Q.Const();ours()
    for i in range(done,len(X),n):
        x=X[i:i+n];t0=time.time();C.chk={};torch.cuda.reset_peak_memory_stats();y={};sh=dict(kl=(),N=(),**{a+b:s for a,s in(('st_',(768,5)),('kv_',(64,2))) for b in('kl_S1','dr_S1','dr_I')});y={a:np.full((len(x),len(SS),*s),np.nan) for a,s in sh.items()}
        if base(m,x):
            r=price(m,teacher(m),plan)
            for w,(q,s) in enumerate(C.b['rows']):
                for a in y: y[a][q,SS.index(s)]=r[a][w]
            q=finish({a:torch.ones_like(b) for a,b in C.o.items()},plan);assert np.isfinite(r['kl']).all() and np.isfinite(r['N']).all() and all(np.array_equal(np.isfinite(r[a]),np.isfinite(q[a])) for a in q),'not finite'
        for a in y: o.setdefault(a,[]).append(y[a])
        np.savez(out+'.tmp.npz',**{a:np.concatenate(b) for a,b in o.items()},rids=[q['rid'] for q in X[:i+n]],groups=[q.get('group') or q['rid'] for q in X[:i+n]],plen=[len(q['prompt_ids']) for q in X[:i+n]],**fix);os.replace(out+'.tmp.npz',out)
        print(i,len(X),[q['rid'] for q in x],f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB KL',y['kl'].round(2).tolist(),'N',y['N'].round(1).tolist(),{a:f'{b:.1e}' for a,b in C.chk.items()},flush=True)
    print('ok')
# ---------------------------------------------------------------- checks on the model
far=lambda a,b:(float(np.abs(a-b).max()/np.abs(b).max()),float(np.median(np.abs(a-b)/np.maximum(np.abs(b),1e-30))))
units=lambda a:np.moveaxis(a,2,1).reshape(len(a),64,2)      # [row, attention layer, K V, head, ..] -> unit order of sched179.load
def orig(a):
    """price271f's C.st, C.kv -> this file's shapes (KV: 4 > 3, 4 > 2)"""
    y={n:x.cpu().numpy() for n,x in a.items()};s=lambda z:z.sum(-1)
    if y['I'].ndim==5: return tuple(s(y[n]).reshape(-1,768,5) for n in('S1w','I'))
    return tuple(units(s(y[n])[...,[1,2]]) for n in('S1w','I'))
def checkA(m,X):
    ours(False);B.prefix(m,X);t0=time.time();N=B.window(m,True,SEED);a=orig(C.st)+orig(C.kv);C.st=C.kv=None;ours();base(m,X);r=price(m,teacher(m),(None,np.full(64,4)));print(f'A  no plan, against price271f ({time.time()-t0:.0f} s): N {N} | {r["N"]}; KL {r["kl"]}');bad=0
    for n,y in zip(('st_dr_S1','st_dr_I','kv_dr_S1','kv_dr_I'),a): e,md=far(r[n],y);bad=max(bad,e);print(f'   {n:9s} largest difference over largest value {e:.1e}, median relative {md:.1e}')
    z=[float(np.abs(r[u+'kl_S1']).max()/np.abs(r[u+'dr_S1']).max()) for u in('st_','kv_')];print('   largest |S1| of kl over largest of dr (0 to rounding): state %.1e, KV %.1e'%tuple(z));ok=bad<1e-2 and max(z)<1e-3;print('CHECK A','PASS' if ok else 'FAIL (limit 1e-2; the codec does not repeat to rounding between batches: r3608)',flush=True)
def checkB(ps):
    """8 heads through price102.write, one width at a time. Beside the free run: started again from the run's stored state every 64 tokens; and the plain loop against itself with 1e-7 noise on its first state = what 'the same' can mean here"""
    j=C.w0[0];w8=ps.reshape(24,32)[j];hs=[];X,kept=C.tap['X'],C.tap['kept'];R=[]
    while len(hs)<8:
        for w in W: q=[h for h in np.flatnonzero(w8==w) if h not in hs];hs+=[int(h) for h in q[:1]] if len(hs)<8 else []
    for w in sorted({int(w8[h]) for h in hs}):
        g=[h for h in hs if w8[h]==w];n=len(g);dev=G.dev;ix=torch.tensor(g*3,device=dev);c=Q.sel(C.const.rows(j,ix),(w,));t0=C.b['tt'][:1].repeat(3*n);S=C.b['pS'][j][ix].clone();S[2*n:]*=1+1e-7*torch.randn_like(S[2*n:]);M=Q.enc(S,w,c['w'],Q.phase(t0-1,c['psi']))[0];P=torch.zeros(3*n,8,K,device=dev);U=torch.zeros(3*n,8,V,device=dev);D=[];tot=lambda M,P,U:M+P.transpose(1,2)@U
        for t in range(len(X[0])):
            if t%SG==0: k=[z[g].to(dev) for z in kept[t//SG]];a,b=tot(M,P,U),tot(*k);D.append(torch.stack([rel(a[:n],b),rel(a[n:2*n],b),rel(a[2*n:],a[:n])]).cpu());M[n:2*n],P[n:2*n],U[n:2*n]=k
            z=[y[t][ix].clone() for y in X[1:]];z[1][2*n:]*=1+1e-7*torch.randn_like(z[1][2*n:]);Y,P,U,*_=Q.write(M[None],P,U,*z,t0+t,(w,),c);M=Y[0]
        D=torch.stack(D)[1:].numpy()      # [boundary, kind, head]
        for i,h in enumerate(g): R.append(np.median(D[:,:,i],0));print(f'   layer {j} head {h} {w} bit: stored total against the plain loop, median | largest over the window: free',' | '.join(f'{f(D[:,0,i]):.1e}' for f in(np.median,np.max)),' restarted every 64',' | '.join(f'{f(D[:,1,i]):.1e}' for f in(np.median,np.max)),' plain loop with 1e-7 noise against itself',' | '.join(f'{f(D[:,2,i]):.1e}' for f in(np.median,np.max)),flush=True)
    R=np.array(R);print('CHECK B','PASS' if (R[:,1]<1e-3).all() and (R[:,0]<np.maximum(1e-3,3*R[:,2])).all() else 'FAIL','(restarted < 1e-3 and free < 1e-3 or 3 x the noise run, medians)',flush=True)
def checkC(m,th,plan):
    """error = half random, half along the adjoint (a purely random one hardly moves the KL and is lost in FP32)"""
    j,t,li=C.w0;dev=G.dev;g=torch.Generator(dev).manual_seed(0);rms=lambda x:x.square().mean().sqrt();mk=lambda L,x:rms(x)*(torch.randn(L.shape,device=dev,generator=g)+L/rms(L))/2**.5
    L=C.tap['L'];h=int(L.square().sum((-1,-2)).argmax());M,P,U=(z[h].to(dev) for z in C.tap['kept'][t//SG]);e1=mk(L[h],M+P.T@U);p1=float((L[h].double()*e1.double()).sum())
    gp=C.tap['gp'];ro,hk,tk=(int(x) for x in np.unravel_index(int(gp.square().sum(-1).argmax()),gp.shape[:3]));l=gp[ro,hk,tk];e2=mk(l,C.tap['kv'][ro,hk,tk]);p2=float((l.double()*e2.double()).sum());E1,E2=(.01,.03,.1),(.003,.01,.03);S={t:[]};KV={};r=1
    for eps in E1:
        for sg in(1,-1): S[t].append((r,h,sg*eps*e1));r+=1
    for eps in E2:
        for sg in(1,-1): z=torch.zeros(4,tk+1,256,device=dev);z[hk,tk]=sg*eps*e2;KV[ro,r]=z;r+=1
    setrows([plan]*r);C.inj={('S',j):S,('KV',li):KV};C.frozen=True
    try: k=measure(m,th)
    finally: C.inj={};C.frozen=False;C.rec=None
    ok=True
    for nm,p,E,a in((f'state layer {j} head {h} after token {t}',p1,E1,1),(f'KV layer {li} {"KV"[ro]} head {hk} token {tk}',p2,E2,7)): d=[(k[a+2*i]-k[a+2*i+1])/2/x for i,x in enumerate(E)];b=min(abs(y/p-1) for y in d);ok&=b<.05;print(f'   {nm}: adjoint {p:+.5e}, central differences of the KL at {E}:',[f'{y:+.5e}' for y in d],f'best relative error {b:.1e}')
    print(f'   KL of the frozen run {k[0]:.6f}');print('CHECK C','PASS' if ok else 'FAIL','(< 5 %)',flush=True)
def checkD(m,th,plan,r,out):
    s,k=plan;f=lambda n:r[n][0];st=[f('st_'+n) for n in('kl_S1','dr_I','dr_S1')];kv=[f('kv_'+n) for n in('kl_S1','dr_I','dr_S1')];half=lambda z:np.maximum(z[1],z[2]**2)/2;J=[];g=np.random.default_rng(293)
    for z,nm,wd,qs in((st,'s',W,(.02,.15,.3,.5,.7,.85,.95,1.)),(kv,'k',KW,(.1,.4,.7,1.))):
        i,c=np.nonzero(np.isfinite(z[1]));o=np.argsort(half(z)[i,c])
        for x in qs: a=o[int(round(x*(len(o)-1)))];J.append((f'{nm}{i[a]}',nm,[int(i[a])],[int(c[a])]))
    i=np.flatnonzero(s>2);c=np.array([W.index(int(x))-1 for x in s[i]]);o=np.argsort(half(st)[i,c])
    for nm,a in zip(('40 heads, cheapest third','40 heads, middle third','40 heads, dearest third'),np.array_split(o,3)): a=g.permutation(a)[:40];J.append((nm,'s',i[a].tolist(),c[a].tolist()))
    P=[(s,k)]*3
    for _,nm,u,c in J:
        a,b=s.copy(),k.copy()
        if nm=='s': a[u]=[W[x] for x in c]
        else: b[u]=[KW[x] for x in c]
        P.append((a,b))
    setrows(P);q=torch.Generator(G.dev).manual_seed(1)
    def jitter():      # rows 1, 2 = the plan again from a start 1e-6 away: what a measured change is worth
        for y in C.pS.values(): y[32:96]*=1+1e-6*torch.randn(y[32:96].shape,device=y.device,generator=q)
    kl=measure(m,th,jitter);T=[]
    print(f'D  KL of the plan {kl[0]:.4f} nats (pricing run {r["kl"][0]:.4f}); the same plan started 1e-6 away: {kl[1]-kl[0]:+.4f}, {kl[2]-kl[0]:+.4f} = noise of every measured change');print(f'   {"cut":28s} {"width":>7s} {"measured":>10s} {"kl_S1":>10s} {"dr_I/2":>10s} {"max(I,S2)/2":>11s} {"S1+max/2":>10s}')
    for n,(nm,a,u,c) in enumerate(J):
        z=st if a=='s' else kv;S1,I,S=(float(x[u,c].sum()) for x in z);mx=float(max(I,S*S)/2);add=float(half(z)[u,c].sum());d=float(kl[3+n]-kl[0]);T.append((d,S1,I/2,mx,S1+mx,add));wd=f'{(s if a=="s" else k)[u[0]]}>{(W if a=="s" else KW)[c[0]]}' if len(u)==1 else 'next'
        print(f'   {nm:28s} {wd:>7s} {d:+10.4f} {S1:+10.4f} {I/2:10.4f} {mx:11.4f} {S1+mx:+10.4f}'+(f'   S1 + sum of single max/2 {S1+add:+.4f}' if len(u)>1 else ''),flush=True)
    np.savez(out,names=[x[0] for x in J],table=np.array(T),columns=['measured','kl_S1','dr_I/2','max(dr_I,dr_S1^2)/2','kl_S1+max/2','sum of single max/2'],kl=kl,rows_s=np.stack([p[0] for p in P]),rows_k=np.stack([p[1] for p in P]),plan_s=s,plan_k=k,rid=C.X[0]['rid'],s=B.SS,**{a:b for a,b in r.items() if a[:3] in('st_','kv_')});print('CHECK D written',out)
def checkA2():
    """check A with the text's own tokens as labels (env LAB=own): no draw, so nothing but arithmetic can differ"""
    B.chk();sp,st,lo=A_[1:4];assert B.LAB=='own';B.SS[:]=[int(A_[4]) if len(A_)>4 else 4096];m=B.install();C.const=Q.Const();checkA(m,B.rows(sp,st)[int(lo):int(lo)+1])
def check():
    B.chk();out,sp,st,lo=A_[1:5];B.SS[:]=[int(A_[5]) if len(A_)>5 else 4096];plan=getplan();ps=plan[0];assert ps is not None,'PLAN is needed';X=B.rows(sp,st)[int(lo):int(lo)+1];assert B.valid(X[0],B.SS[0]);m=B.install();C.const=Q.Const();print('text',X[0]['rid'],'s',B.SS,flush=True);ours() if os.environ.get('NOA') else checkA(m,X)      # checkA ends with ours() on
    j=int(np.argmax([len(set(x)) for x in ps.reshape(24,32)]));C.want=(j,B.HOR//4,3);C.chk={};t0=time.time();torch.cuda.reset_peak_memory_stats();base(m,X);th=teacher(m);C.rec={};r=price(m,th,plan);rec,C.rec=C.rec,None;print(f'at the plan, 1 window: {time.time()-t0:.0f} s, peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB, KL {r["kl"]}',{a:f'{b:.1e}' for a,b in C.chk.items()},flush=True);C.w0,C.want=C.want,None      # no more taps; the checks read where they were taken
    with torch.no_grad():
        checkB(ps)
        C.rec=rec
        for f,a in((checkC,(m,th,plan)),(checkD,(m,th,plan,r,out))): t0=time.time();f(*a);print(f'   {time.time()-t0:.0f} s',flush=True)
    print('ok')
# ---------------------------------------------------------------- CPU
def walk(e0,dl,Gg,Cc,U):
    """the Triton kernel's row walk in plain torch"""
    fl=torch.zeros(e0.shape,dtype=torch.bool);z=torch.zeros(len(e0),V,8)
    for i in range(K): u=U[:,i][:,None];f=(z*u).sum(-1)*Gg[:,i]+Cc[:,i]<0;fl[:,i]=f;z+=(e0[:,i]+dl[:,i]*f)[...,None]*u
    return fl
def cpu():
    B.rsr=walk;G.dev='cpu';torch.manual_seed(0);R_=torch.randn;big=lambda a,b:float((a-b).abs().max()/b.abs().max());t00=time.time();C.inj={};C.cap=None
    # 1 one encode with mixed widths = price102.enc width by width
    n=40;x=R_(n,K,V)*R_(n,K,1).exp();w=.5+torch.rand(n,K);psi=Q.psi32(5,'cpu')[torch.arange(n)%32];d=Q.phase(torch.arange(n)*37+5,psi);co=R_(n,K,V)*.1;iw=torch.arange(n)%5;f=lambda *a:torch.tensor(a,dtype=torch.float32)[iw][:,None,None];y=encw(x,w,d,co,(iw==0)[:,None,None],f(3,3,7,31,127),f(2,1,1,1,1))
    for i,b in enumerate(W):
        r=iw==i;z=Q.enc(x[r],b,w[r],d[r],co[r]);assert all(big(p[r].float(),q.float())<1e-5 for p,q in((y[0],z[0]),(y[1],z[1]),(y[3],z[3]))) and float((y[2][r]!=z[2]).float().mean())<1e-5,b
    print('encode of mixed widths = price102.enc, 5 widths PASS')
    # 2 the scan: everything expected comes from price102.write and plain autograd
    T,n=80,32;C.const=Q.rand_const('cpu');C.tt=torch.tensor([300]);k=R_(T,n,K);k=k/k.norm(dim=-1,keepdim=True);X=[R_(T,n,K)/K**.5,k,R_(T,n,V),.85+.15*torch.rand(T,n),torch.rand(T,n)];S=(R_(n,K,6)@R_(n,6,V))*.3+R_(n,K,V)*.2;j=5;iw=torch.arange(n)%5;C.iw=torch.zeros(1,24,32,dtype=torch.long);C.iw[0,j]=iw;ar=torch.arange(n);u=R_(2,T,n,V);J=lambda o:(u*torch.tanh(o)).sum()
    c=Q.sel(C.const.rows(j,ar),W);t0=torch.full((n,),300);M=B.narrow(S,c,t0-1);P=torch.zeros(n,8,K);U=torch.zeros(n,8,V);e=[M-M[iw,ar]];fr=[];Z0=M[iw,ar]
    for t in range(T): M,P,U,eM,_,Qe=Q.write(M,P,U,*(q[t] for q in X[1:]),t0+t,W,c);E=eM+Qe;fr.append(E[iw,ar]);e.append(E-E[iw,ar])
    a=[q.clone().requires_grad_() for q in X];gs=[]
    for o_ in(0,1):
        lf=[torch.zeros(n,K,V,requires_grad=True) for _ in range(T+1)];Z=Z0+lf[0];o=[]
        for t in range(T): Z=B.adv(Z,*(q[t] for q in a[1:]));o.append((a[0][t][:,None]@Z)[:,0]);Z=Z+fr[t]+lf[t+1]
        o=torch.stack(o);gs.append(torch.autograd.grad((u[o_]*torch.tanh(o)).sum(),a+lf[:-1]))
    z=torch.stack([torch.stack([(gs[o_][5+t]*e[t]).sum((-1,-2),dtype=F64) for t in range(T)]) for o_ in(0,1)]);wS1,wI=z.sum(1),(z*z).sum(1)      # [objective, width, head]
    def ref(S_):
        M=B.narrow(S_,c,t0-1);P=torch.zeros(n,8,K);U=torch.zeros(n,8,V);e2=[M-M[iw,ar]]
        for t in range(T): M,P,U,eM,_,Qe=Q.write(M,P,U,*(q[t] for q in X[1:]),t0+t,W,c);E=eM+Qe;e2.append(E-E[iw,ar])
        z=torch.stack([torch.stack([(gs[o_][5+t]*e2[t]).sum((-1,-2),dtype=F64) for t in range(T)]) for o_ in(0,1)]);return z.sum(1),(z*z).sum(1)
    NZ=[]      # the codec repeats only so far: price102 against itself from a start 1e-7 away is the limit for S1 and I
    for sd in(1,2,3): y=ref(S*(1+1e-7*torch.randn_like(S)));NZ.append([big(y[0],wS1),big(y[1],wI)]);print('NOISE 1e-7: price102 against itself, S1, I',f'{big(y[0],wS1):.1e} {big(y[1],wI):.1e}')
    C.pS={j:S};C.traj={};C.want=None;C.chk={};zz=lambda *s:torch.zeros(*s,dtype=F64);C.o=dict(st_S1=zz(2,1,768,5),st_I=zz(2,1,768,5),kv_S1=zz(2,64,2),kv_I=zz(2,64,2));b=[torch.cat([q,q],1).requires_grad_() for q in X];y=ScanP.apply(*b,S,j);gr=torch.autograd.grad(J(torch.stack([y[:,:n],y[:,n:]])),b);C.buf=None
    er=[big(y[:,:n],o.detach())]+[big(g,torch.cat([p,q],1)) for g,p,q in zip(gr,*gs)]+[big(C.o['st_'+m][:,0,32*j:32*j+32],q.transpose(1,2)) for m,q in(('S1',wS1),('I',wI))];print('scan at mixed widths against price102.write + autograd: output, dq dk dv dg db, S1, I',[f'{v:.0e}' for v in er],{a_:f'{v:.0e}' for a_,v in C.chk.items()});assert max(er[:6])<1e-2 and er[6]<max(1e-2,max(q[0] for q in NZ)) and er[7]<max(1e-2,max(q[1] for q in NZ)) and not C.o['st_S1'][:,0,:32*j].any()
    q=C.o['st_I'][0,0,32*j:32*j+32];assert all(float(q[h,iw[h]])==0 for h in range(n)),'the plan width must cost exactly 0';print('difference first, then the square: the plan width costs exactly 0 PASS')
    # 3 KV: all at 4 bit = price179h's own function; a V unit's S1 = the measured change of a linear objective (the output is linear in V)
    B.HOR,B.PB=256,(0,64,128,256);D,N=256,384;li=1;C.Sx=N;C.first=torch.zeros(2,dtype=torch.long);C.frz=False;kv=R_(2,1,4,N,D)*R_(2,1,4,1,D).exp();q,k,v=R_(1,8,256,D),R_(1,4,256,D),R_(1,4,256,D);tw=lambda y:torch.cat([y,y]).requires_grad_();uu=R_(2,8,256,D);kv2=kv.repeat(1,2,1,1,1);z=lambda *s:zz(2,8,2,4,5,*s);C.kv=dict(G=z(2),I=z(2),IW=z(2),S1w=z(1+B.np_()),S1r=z(B.np_()));C.past={li:[kv2,B.offs(kv2,C.first)]}
    a=[tw(y) for y in(q,k,v)];o0=ATT0.apply(*a,li,D**-.5);g0=torch.autograd.grad((uu*o0).sum(),a);S0,I0=orig(C.kv);C.past={li:[kv]};C.kw=torch.full((2,64),4);a=[tw(y) for y in(q,k,v)];o1=AttP.apply(*a,li,D**-.5);g1=torch.autograd.grad((uu*o1).sum(),a);er=[big(o1,o0)]+[big(x,y) for x,y in zip(g1,g0)]+[far(C.o['kv_'+m].numpy(),y)[0] for m,y in(('S1',S0),('I',I0))];print('KV at 4 bit against price179h: output, dq dK dV, S1, I',[f'{v:.0e}' for v in er]);assert max(er)<1e-5
    pk=torch.tensor([4,3,2]*22)[:64];un=32+4*li+torch.tensor([1,3]);pk[un]=torch.tensor([4,3]);C.kw=pk.repeat(2,1);run=lambda:AttP.apply(*(y.detach() for y in a),li,D**-.5);y=[t.detach().requires_grad_() for t in a];o=AttP.apply(*y,li,D**-.5);torch.autograd.grad((uu*o).sum(),y);s1=C.o['kv_S1'].clone();dd=[]
    for h,w in((int(un[0]),3),(int(un[0]),2),(int(un[1]),2)): C.kw=pk.repeat(2,1);C.kw[:,h]=w;dv=((uu*(run()-o.detach())).sum((1,2,3)).double());dd.append(float((dv-s1[:,h,KW.index(w)]).abs().max()/dv.abs().max()))
    print('V units lowered in the plan, 4>3 4>2 3>2: change of a linear objective against S1',[f'{v:.0e}' for v in dd]);assert max(dd)<1e-3
    # 4 order, NaN pattern
    t=open(os.path.join(HERE,'sched179.py')).read();assert 'np.moveaxis(a[i][...,[1,0]],3,2).reshape(32,3,64,2)' in t,'sched179.load has changed';r=np.random.default_rng(0).random((32,3,8,2,4,2));assert np.array_equal(np.moveaxis(r[...,[1,0]],3,2).reshape(32,3,64,2)[:,0],units(r[:,0][...,[1,0]])) and units(r[:,0])[0,32*1+4*5+2,0]==r[0,0,5,1,2,0]
    s=np.resize([8,6,4,3,2],768);k=np.resize([4,3,2],64);f=finish({a_:torch.ones_like(b_) for a_,b_ in C.o.items()},(s,k));assert f['st_kl_S1'].shape==(1,768,5) and f['kv_dr_I'].shape==(1,64,2);assert np.isfinite(f['st_dr_I'][0,:5]).sum(1).tolist()==[4,3,2,1,0] and np.isfinite(f['st_dr_I'][0,1]).tolist()==[1,1,1,0,0] and np.isfinite(f['kv_kl_S1'][0,:3]).tolist()==[[1,1],[0,1],[0,0]];f=finish(C.o,(None,np.full(64,4)));assert np.isfinite(f['st_kl_S1']).all()
    C.first=torch.zeros(4);bits([(s,k),(s[::-1],k[::-1])],2,1);assert C.iw.shape==(4,24,32) and C.kw.shape==(4,64) and torch.equal(C.iw[0],C.iw[1]) and C.kw[2].tolist()==k[::-1].tolist() and W[int(C.iw[0,3,7])]==s[3*32+7]
    print(f'KV unit order = sched179.load, NaN pattern, plan rows PASS\nPRICE293 CPU PASS {time.time()-t00:.0f} s')
if __name__=='__main__': cpu() if CPU else check() if A_[0]=='check' else checkA2() if A_[0]=='A2' else main()
