"""price102.py = price75.py + env WIN: every write of ONE contiguous window of WIN writes (random place, STRIDE ignored; closed-loop states cross the 64-token segments); drawn labels no longer fail when texts of unequal length share a batch (padding keeps its own label).
price75.py: noise price of every state head and width. For a text (exact FP32 states, weights, KV: grad194.py's model and adjoint), at sampled writes t of the thinking:
  L_t = d N / d S_t, N = sum over the thinking of log p(label); LAB = draw (default): a label sampled at every position from the model's own full softmax there (seeded by SEED and the text's id; the input stays the text), so <L, R>^2 is a Fisher estimate; LAB = own: the text's own token. OBJ = W instead of N (LAB unused): J = sum over the thinking positions whose own token is 'Wait' (13784) or ' Wait' (13428) of log [p('Wait') + p(' Wait')]; signed <L, R>; writes after the last such place have L = 0, S_t = the state after write t, through the reads of the tokens t + 1 .. (the token's own read comes before the encode in the engine)
  one deployed write of width w near the exact trajectory's state: the matrix part (state minus its queue of 8 writes) is first put on the width's own grid (one encode), the queue in FP8, then write t; at 2 bit this is done WARM - 1 writes
  earlier and the codec runs in closed loop up to t (default WARM 8: `faith` shows that a 2-bit state needs it, wider ones not). A write: codec of A + E + compensation (U{w}u_cmp), refit scales, quad phase TT at 2 bit, RSR with 32, guard. WARM = 0: from the raw state (|R| 1.5 times too large).   e = coded state - exact write of the same state, matrix + queue;
  law part = a M0 + b (A - M0) + c E with the law measured with the compensation at uniform width w (U{w}u gain, mkcmp.fit clipped as in law39.py); R = e - law part. TT = pieces of the prefill (128) + writes since the prompt's end.
OUT.npz: d [text, layer, head, width, quantity] (float64 sums over the sampled writes, see NAMES), widths, names, rids, N (value of the objective), H, ntok, nwait.  _n: product of a write with the next sampled one of the same head (STRIDE writes later).
usage: price75.py OUT.npz SPEC[,SPEC] SET|- LO HI [B] | test SPEC SET (GPU: finite differences) | tiny (CPU: test on a small random model) | cpu | const (container: E-0191/out/coef/P75_const.npz) | faith REC.pt (CPU: one write against the closed loop)
env STRIDE 16 (a write in the first WARM - 1 of a 64-token segment moves up to the next possible one), WARM 8, CH 512 (heads x writes coded at once), TMAX, SEED, LAB, OBJ"""
import os,sys,json,time,zlib,types,numpy as np,torch
D='/SSD/actquant_rloop/';W=(2,3,4,6,8);K=V=128;M32=0xFFFFFFFF;PHI=0x9E3779B9;STRIDE,WARM,CH=(int(os.environ.get(a,b)) for a,b in(('STRIDE',16),('WARM',8),('CH',512)));KAP,TAU,LAM=.5,.05,32.
LAB=os.environ.get('LAB','draw');assert LAB in('own','draw');OBJ=os.environ.get('OBJ','N');assert OBJ in('N','W');WAIT=[13784,13428];NAMES=('n','LR','LR2','L2R2','Le','Le2','L2e2','Llaw','R2','e2','M2','S2','L2','LR_n','Le_n','n_n','R2M','LQ','R2L2','e2L2');CF=D+'E-0191/out/coef/P75_const.npz'
x2=lambda z:z[:,None,None];dv0=lambda a,b:torch.where(b!=0,a/b,0.);hf=lambda z:z.half().float();ip=lambda a,b:(a*b).sum((-1,-2))
def fp8(x):
    s=x.abs().amax(-1).float()/448;q=torch.where(s>0,s,torch.ones_like(s));return ((x.float()/q[...,None]).clamp(-448,448).to(torch.float8_e4m3fn).float()*s[...,None]).to(x.dtype)
def psi32(j,dev):
    """dithlib170 keys / psi32, [32, K, V]"""
    def H(x): x=x&M32;x=x^(x>>16);x=(x*0x7FEB352D)&M32;x=x^(x>>15);x=(x*0x846CA68B)&M32;return x^(x>>16)
    a=lambda n:torch.arange(n,device=dev);return H(H(((j*64+a(32)[:,None,None])*128+a(K)[None,:,None])*128+a(V))^0xA5170001)
def phase(t,psi): t=x2(t.long());return (((((t*t)&M32)*PHI&M32)+((t*psi)&M32)&M32)>>8).float()*2.**-24-.5
def enc(x,b,w,d,corr=None):
    """x [n, K, V] -> decoded nearest codes, the other level, may switch; statecodecs.fit_codes + cmp191.comp_ref + replay190.candidates at one width. d = phase (2 bit)"""
    x=x.float();wb=w[:,:,None];qm=3 if b==2 else 2**(b-1)-1;u=2. if b==2 else 1.
    r=hf(((x.view(*x.shape[:2],-1,32) if b==2 else x[:,:,None]).abs().mean(-1).clamp_min(1e-20)/wb).sqrt());r=r.repeat_interleave(32,-1) if b==2 else r;y0=dv0(x,r)   # dv0: an empty matrix (scale 0 in half precision) codes to 0, as in the kernel
    E=(lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.)) if b==2 else lambda y:torch.round(y).clamp(-qm,qm)
    c=hf((y0.abs()/qm).amax(1,keepdim=True));vv=r*E(dv0(y0,c));ww=wb*wb;num=(ww*vv*x).sum(1,keepdim=True);den=(ww*vv.square()).sum(1,keepdim=True);c=hf(torch.where(den>0,num/den.clamp_min(1e-30),c));sp=r*c
    if b==2: q=lambda y:(2*torch.floor((torch.where(sp!=0,y/sp,0.)+2*d)*.5)+1).clamp(-3,3);dec=lambda z:sp*(z-2*d).clamp(-3,3)
    else: q=lambda y:torch.round(dv0(dv0(y,r),c)).clamp(-qm,qm);dec=lambda z:sp*z
    X=x;z=q(x);out=dec(z) if b==2 else r*c*z
    if corr is not None:
        cap=u*KAP*sp.abs();X=x+corr.float().maximum(-cap).minimum(cap);z1=torch.where(X==x,z,q(X));hit=x2(ip(dec(z1),x)>(1+TAU)*ip(x,x));X=torch.where(hit,x,X);z=torch.where(hit,z,z1);out=dec(z)
    e=out-X;za=z+u*torch.where((e<0)==(sp>0),1.,-1.);return out,dec(za),(za.abs()<=qm)&(sp!=0)&(e!=0),X
def rsr(o,alt,ok,X,U):
    """replay190.rsr, all rows of the batch at once; U [n, K, 8]"""
    e0=o-X;e1=alt-X;d=e1*e1-e0*e0;dl=e1-e0;G=torch.where(ok,2*LAM*dl,0.).transpose(0,1).contiguous();C=torch.where(ok,d.clamp_min(0)+LAM*d*(U*U).sum(-1,keepdim=True),1.).transpose(0,1).contiguous()
    e0,dl,u=(y.transpose(0,1).contiguous() for y in(e0,dl,U));fl=torch.zeros_like(ok).transpose(0,1).contiguous();z=torch.zeros(e0.shape[1],V,U.shape[-1],device=o.device)
    for j in range(K): uj=u[j][:,None];f=(z*uj).sum(-1).mul_(G[j]).add_(C[j])<0;fl[j]=f;z.addcmul_((e0[j]+dl[j]*f)[...,None],uj)
    return torch.where(fl.transpose(0,1),alt,o)
def coded(xs,ws,w,t,psi,U,corr=None):
    """list over widths -> [widths, n, K, V] decoded"""
    d=phase(t,psi) if 2 in ws else None;L=[enc(x,b,w,d,None if corr is None else corr[i]) for i,(x,b) in enumerate(zip(xs,ws))];y=[torch.cat(q) for q in zip(*L)];return rsr(*y,U.repeat(len(ws),1,1)).view(len(ws),-1,K,V)
def write(Ms,P,Vq,k,v,g,be,t,ws,c):
    """one deployed write. Ms: matrix part per width; P, Vq [n, 8, .]; c: per head-row constants w, psi, U, h [widths, n, 3], a [widths, n, 3]. -> decoded matrix [widths, n, K, V], new queue, matrix error e_M, law part, queue error (shared)"""
    dt=P.dtype;er=lambda M:x2(g)*(M-x2(be)*k[:,:,None]*(k[:,None]@M));HP=x2(g)*(P-x2(be)*k[:,None]*(P@k[...,None]));HR=fp8(HP);T0=HR[:,0,:,None]*Vq[:,0,None];E=HP[:,0,:,None]*Vq[:,0,None];As=[er(M) for M in Ms]
    cr=[];lw=[]
    for i,(M,A) in enumerate(zip(Ms,As)): h,a=c['h'][i].to(dt),c['a'][i].to(dt);T=A+T0;cr.append(x2(h[:,0])*M+x2(h[:,1])*(A-M)+x2(h[:,2])*(T-A));lw.append(x2(a[:,0])*M+x2(a[:,1])*(A-M)+x2(a[:,2])*E)
    X=coded([A+T0 for A in As],ws,c['w'],t,c['psi'],c['U'],cr).to(dt);bk=be[:,None]*k;ph,vh=fp8(bk),fp8(v);Q=(HR[:,1:]-HP[:,1:]).transpose(1,2)@Vq[:,1:]+ph[:,:,None]*vh[:,None]-bk[:,:,None]*v[:,None]
    return X,torch.cat([HR[:,1:],ph[:,None]],1),torch.cat([Vq[:,1:],vh[:,None]],1),X-torch.stack(As)-E,torch.stack(lw),Q
def one(S,P,Vq,x,t,ws,c,warm):
    """residual of the last of warm = x[0].shape[1] deployed writes from total state S (queue P, Vq inside it), x = k, v, g, be [n, warm, ..], t = encode count of the LAST: (e with the queue's error, law part, Q, matrices before that write)"""
    M=S-P.transpose(1,2)@Vq;m=x[0].shape[1]
    if warm: Ms=coded([M]*len(ws),ws,c['w'],t-m,c['psi'],c['U']).to(S.dtype);P,Vq=fp8(P),fp8(Vq)
    else: Ms=M[None].expand(len(ws),-1,-1,-1)
    for i in range(m): M0=Ms;Ms,P,Vq,e,l,Q=write(M0,P,Vq,*(y[:,i] for y in x),t-m+1+i,ws,c)
    return e+Q,l,Q[None].expand_as(e),M0
def sel(c,ws): i=[W.index(b) for b in ws];return dict(c,h=c['h'][i],a=c['a'][i])
class Const:
    def __init__(s,f=None,dev='cuda'): z=np.load(f or CF);s.z={n:torch.tensor(z[n],dtype=torch.float32,device=dev) for n in('w','U','h','a')};s.mem=z['mem'];s.dev=dev;s.psi={}
    def rows(s,j,h):
        """h: head of every row"""
        if j not in s.psi: s.psi[j]=psi32(j,s.dev)
        z=s.z;return dict(w=z['w'][j][h],U=z['U'][j][h],psi=s.psi[j][h],h=z['h'][:,j][:,h],a=z['a'][:,j][:,h])
# ---------------------------------------------------------------- the scan with taps
S75=types.SimpleNamespace(pos=[],tt=[],acc=None,last={},C=None,log=None,cap=None,inj=None,u=None,lab={})   # u, lab: uniform numbers (None = own token) and drawn labels; inj: {layer: {t: [(row, matrix)]}}; pos: per text the set of sampled writes; tt(b, t): encode count; acc [B, 24, 32, widths, NAMES]
def price(j,tp):
    """tp: samples (text, token, L, S, P, Vq before the write, the same three before write t - WARM + 1, k, v, g, be of the last WARM writes), tensors [32, ..]; adds to acc"""
    b,t,*Y=zip(*tp);m=len(b);A=[torch.stack(y).flatten(0,1) for y in Y];h=torch.arange(32,device=A[0].device).repeat(m);tt=torch.tensor([S75.tt[q]+u for q,u in zip(b,t)],device=h.device).repeat_interleave(32);o=[]
    for i in range(0,m*32,CH):
        s=slice(i,i+CH);l,S,P,Vq,S2,P2,Vq2,*x=(y[s] for y in A);c=S75.C.rows(j,h[s]);x1=[y[:,-1:] for y in x]
        if WARM>1: e,lw,Q,Ms=(torch.cat(y) for y in zip(one(S2,P2,Vq2,x,tt[s],W[:1],sel(c,W[:1]),1),one(S,P,Vq,x1,tt[s],W[1:],sel(c,W[1:]),1)))
        else: e,lw,Q,Ms=one(S,P,Vq,x1,tt[s],W,c,WARM)
        R=e-lw;R0=R-Q;l2=l*l;z=lambda y:y[None].expand(len(W),-1).double();LR,Le=ip(l,R).double(),ip(l,e).double();n=torch.zeros_like(LR)
        o.append(torch.stack([n+1,LR,LR*LR,ip(l2,R*R).double(),Le,Le*Le,ip(l2,e*e).double(),ip(l,lw).double(),ip(R,R).double(),ip(e,e).double(),ip(Ms,Ms).double(),z(ip(S,S)),z(ip(l,l)),n,n,n,ip(R0,R0).double(),ip(l,Q).double(),(ip(R,R)*ip(l,l)[None]).double(),(ip(e,e)*ip(l,l)[None]).double()],-1))
        for (cj,cb,ct,ch,cw) in S75.cap or ():
            if cj==j:
                for q in range(m):
                    y=q*32+ch-i
                    if (b[q],t[q])==(cb,ct) and 0<=y<len(l): iw=W.index(cw);S75.cap[cj,cb,ct,ch,cw]=(R[iw,y].clone(),e[iw,y].clone(),float(LR[iw,y]),float(Le[iw,y]),l[y].clone())
    o=torch.cat(o,1).view(len(W),m,32,-1).permute(1,2,0,3)          # samples come with falling t
    for i in range(m):
        p=S75.last.get((j,b[i]));y=o[i]
        if p is not None: y[...,13]=y[...,1]*p[0];y[...,14]=y[...,4]*p[1];y[...,15]=1
        S75.last[j,b[i]]=(y[...,1].clone(),y[...,4].clone());S75.acc[b[i],j]+=y
        if S75.log is not None: S75.log.append((j,b[i],t[i],y.cpu()))
def zero(G,X,sv,do,j):
    """= grad194.zero (hand adjoint) + taps: L before the read of token t is added = dJ / dS after write t through later reads only"""
    SG=G.SG;q,k,v,g,be,_=X;T=len(do);dq,dk,dv=(torch.empty_like(z) for z in(q,k,v));dg,db=torch.empty_like(g),torch.empty_like(be);co=torch.zeros_like(X[5]);L=torch.zeros_like(sv[0][0]);e=lambda z:z[...,None];vm=lambda y,M:(y[:,None]@M)[:,0];mv=lambda M,y:(M@y[...,None])[...,0];tp=[];m=max(WARM,1)
    B=L.shape[0]//32;by=lambda y,b:y.view(B,32,*y.shape[1:])[b].clone()
    for i in range(len(sv[0])-1,-1,-1):
        a,b=i*SG,min(T,(i+1)*SG);S,P,Vq=(z[i] for z in sv);st=[];pr=[]
        if WIN and m>1 and i and any(a<=t<a+m-1 for p in S75.pos for t in p):   # the last m - 1 states of the segment before
            y=[z[i-1] for z in sv]
            for t in range(a-SG,a):
                if t>a-m: pr.append(tuple(y))
                *y,_=G.step(*y,q[t],k[t],v[t],g[t],be[t],*(X[5]))
        for t in range(a,b):
            kS=vm(k[t],S);r=v[t]-e(g[t])*kS;w=e(be[t])*r;st.append((S,P,Vq,kS,r,w));S=torch.baddbmm(e(e(g[t]))*S,e(k[t]),w[:,None]);kP=mv(P,k[t]);Ph=e(e(g[t]))*(P-(e(be[t])*kP)[...,None]*k[t][:,None]);P=torch.cat([Ph[:,1:],e(be[t])[...,None]*k[t][:,None]],1);Vq=torch.cat([Vq[:,1:],v[t][:,None]],1)
        for t in range(b-1,a-1,-1):
            S1,(S,P,Vq,kS,r,w)=S,st.pop();gt,bt=g[t],be[t]
            for n in range(B):
                if t in S75.pos[n]: d_=t-a-m+1;assert d_>=0 or len(pr)==m-1,'no states for the closed loop';u=(S,P,Vq) if m==1 else st[-m+1] if d_>=0 else pr[d_];tp.append((n,t,*(by(y,n) for y in(L,S,P,Vq,*u[:3])),*(y[t-m+1:t+1].view(m,B,32,*y.shape[2:])[:,n].transpose(0,1).clone() for y in(k,v,g,be))))
            dq[t]=mv(S1,do[t]);L=torch.baddbmm(L,e(q[t]),do[t][:,None]);c0=vm(k[t],L);c=-e(bt*gt)*c0;dk[t]=mv(L,w)+mv(S,c);dv[t]=e(bt)*c0;db[t]=(r*c0).sum(1);dg[t]=(L*S).sum((1,2))-bt*(kS*c0).sum(1);L=torch.baddbmm(e(e(gt))*L,e(k[t]),c[:,None])
        if tp and (len(tp)*32>=CH or i==0): price(j,tp);tp=[]
    return dq,dk,dv,dg,db,co
def install(G):
    class Scan(torch.autograd.Function):
        @staticmethod
        def forward(ctx,q,k,v,g,be,co,j):
            SG=G.SG;T,n,_=q.shape;ctx.j=j;S=torch.zeros(n,K,V,device=q.device,dtype=q.dtype);P=torch.zeros(n,8,K,device=q.device,dtype=q.dtype);Q=torch.zeros(n,8,V,device=q.device,dtype=q.dtype);o=torch.empty_like(v);m=-(-T//SG);sv=[torch.empty(m,*y.shape,device=q.device,dtype=q.dtype) for y in(S,P,Q)];I=(S75.inj or {}).get(j,{})
            for t in range(T):
                if t%SG==0:
                    for y,x in zip(sv,(S,P,Q)): y[t//SG]=x
                S,P,Q,o[t]=G.step(S,P,Q,q[t],k[t],v[t],g[t],be[t],*co)
                if t in I:
                    S=S.clone()
                    for y,x in I[t]: S[y]+=x.to(S.dtype)
            ctx.save_for_backward(q,k,v,g,be,co,*sv);return o
        @staticmethod
        def backward(ctx,do): X=ctx.saved_tensors;return (*zero(G,X[:6],X[6:],do,ctx.j),None)
    cur=[0];f0=G.fw
    def fw(self,j,x): cur[0]=j;return f0(self,j,x)
    G.fw=fw;G.tail=lambda m,h,y:tail(G,m,h,y);G.Scan=types.SimpleNamespace(apply=lambda *a:Scan.apply(*a,cur[0]));return Scan
def tail(G,m,h,y):
    """grad194.tail with drawn labels (inverse of the softmax's distribution function in float64); kept, so that a recomputed chunk and an injected run use the same ones"""
    l=torch.log_softmax(m.lm_head(h).float(),-1);i=y.storage_offset()-1
    if OBJ=='W': on=(y[...,None]==torch.tensor(WAIT,device=y.device)).any(-1);return l[...,G.CL].clone(),torch.where(on,l[...,WAIT].logsumexp(-1),0.)
    if any(u is not None for u in S75.u):
        if i not in S75.lab:
            z=y.clone()
            with torch.no_grad():
                for b,u in enumerate(S75.u):
                    if u is not None:
                        for a in range(0,y.shape[1],64):
                            n=min(64,y.shape[1]-a,len(u)-i-a)
                            if n<=0: break
                            c=l[b,a:a+n].double().exp().cumsum(-1);z[b,a:a+n]=torch.searchsorted(c,(u[i+a:i+a+n].to(c)*c[:,-1])[:,None])[:,0].clamp(max=l.shape[-1]-1)
            S75.lab[i]=z
        y=S75.lab[i]
    return l[...,G.CL].clone(),l.gather(-1,y[...,None])[...,0]
WIN=int(os.environ.get('WIN',0))
def snap(G,t): return t+max(0,WARM-1-t%G.SG)
def window(x,a,n,seed): hi=a+n-9;lo=min(a+int(np.random.default_rng([seed,zlib.crc32(x['rid'].encode()),2]).integers(max(1,n-9-WIN))),hi);return set(range(max(lo,WARM),min(lo+WIN,hi)))
def setup(G,X,seed,pos=None,seeds=None):
    """thinking = up to </think>; sampled writes: every STRIDE tokens from a random offset"""
    S75.pos,S75.tt,S75.last,S75.lab,S75.u,S75.nw=[],[],{},{},[],[]
    for x in X:
        if not x['meta'].get('think'): x['meta']['think']=x['hist'].index(G.CL)+1 if G.CL in x['hist'] else len(x['hist'])
        a=len(x['prompt_ids']);n=min(x['meta']['think'],G.TM or 10**9);S75.nw.append(sum(q in WAIT for q in x['hist'][:n]));o=int(np.random.default_rng([seed,zlib.crc32(x['rid'].encode())]).integers(STRIDE));sd=seeds[len(S75.u)] if seeds else seed if LAB=='draw' else None;S75.u.append(None if sd is None else torch.tensor(np.random.default_rng([sd,zlib.crc32(x['rid'].encode()),1]).random(a+len(x['hist'])+1)));S75.pos.append(set(pos) if pos is not None else window(x,a,n,seed) if WIN else {snap(G,y) for y in range(a+o,a+n-9,STRIDE)});S75.tt.append(-(-a//128)-a)
    S75.acc=torch.zeros(len(X),24,32,len(W),len(NAMES),dtype=torch.float64,device=G.dev)
# ---------------------------------------------------------------- constants, tests
def const():
    R=D;sys.path.insert(0,R+'work/rloop/experiments/E-0191/code');import mkcmp as Z;h,a=[],[]
    for w in W:
        q=np.load(R+f'E-0191/out/coef/U{w}u_cmp.npz');assert (float(q['kap']),float(q['tau']))==(KAP,TAU);h.append(np.stack([q[x] for x in('ah','bh','ch')],-1));l,ok=Z.fit(np.load(R+f'E-0194/law/U{w}u.jsonl.gain.npz')['gram'].astype(float).sum(0));c=np.clip(l,[-.5,-1,-1],[.02,.5,.5]);a.append(np.where(ok[...,None],c,0));print(w,'bit: mean a b c',c.mean((0,1)).round(4),'no fit',int((~ok).sum()),'clipped heads',int((c!=l).any(-1).sum()),'heads with a correction',int(h[-1].any(-1).sum()))
    P=torch.load(R+'E-0194/F1.pt',weights_only=False,map_location='cpu')['plan'];U=np.load(R+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0][...,:8];np.savez(CF,w=np.stack([np.asarray(P[j][1],dtype=np.float32) for j in sorted(P)]),U=U.astype(np.float32),h=np.stack(h).astype(np.float32),a=np.stack(a).astype(np.float32),widths=W,mem=np.load(R+'E-0191/out/coef/RES16.npz')['mem']);print(CF)
def rand_const(dev): r=torch.rand;return types.SimpleNamespace(rows=lambda j,h,C=dict(w=.5+r(32,K),U=torch.randn(32,K,8)*.1,h=(r(5,32,3)-.3)*torch.tensor([.02,1,1]),a=-r(5,32,3)*torch.tensor([.004,.5,.5])):dict(w=C['w'].float()[h],U=C['U'].float()[h],psi=psi32(j,dev)[h],h=C['h'].float()[:,h],a=C['a'].float()[:,h]))
def cpu():
    import grad194 as G;G.dev='cpu';torch.manual_seed(0);Sc=install(G);S75.C=rand_const('cpu')
    # 1 the write against mix70's reference
    f=os.path.dirname(os.path.abspath(__file__))+'/mix70.py';s=open(f).read();X=types.ModuleType('x');X.__file__=f;av=sys.argv;sys.argv=av[:1];exec(compile(s[:s.rindex('# ---------------------------------------------------------------- driver')],f,'exec'),X.__dict__);import calw190,replay190,replay187 as RP,replay187d as RD;cod=RD.CodecD(torch.device('cpu'));sys.argv=av
    n=32;R=torch.randn;k=R(n,K);k=k/k.norm(dim=1,keepdim=True);v,g,be=R(n,V),.85+.15*torch.rand(n),torch.rand(n);M=(R(n,K,6)@R(n,6,V))*.3+R(n,K,V)*.2;P,Q=fp8(R(n,8,K)*.05),fp8(R(n,8,V));t=torch.randint(1,4000,(n,));c=S75.C.rows(5,torch.arange(n));assert torch.equal(c['psi'],cod.psi([(5,h) for h in range(n)],torch.device('cpu')))
    Y,Pn,Vn,eM,lw,Qe=write(M[None].expand(5,-1,-1,-1),P,Q,k,v,g,be,t,W,c)
    for i,b in enumerate(W):
        a=X.ref_write(M,P,Q,k,v,g,be,torch.full((n,),b),c['w'],t,c['psi'],c['U'],c['h'][i],c['a'][i],torch.ones(n),KAP,TAU,cod);d=(Y[i]-a[0]).abs()/a[0].abs().amax((1,2),keepdim=True);rr=float((eM[i]-lw[i]-a[5]).abs().max()/a[5].abs().max());print(f'write against mix70.ref_write, {b} bit: elements off by more than 1e-5 {int((d>1e-5).sum())} of {d.numel()}, the rest within {float(d[d<=1e-5].max()):.1e}; residual within {rr:.1e}; |R|/|M| {float((ip(a[5],a[5])/ip(M,M)).sqrt().median()):.3f}');assert int((d>1e-5).sum())<=1e-5*d.numel() and torch.allclose(Pn,a[1]) and torch.allclose(Vn,a[2])
    # 2 <L, R> against finite differences, float64, two texts of 32 heads
    torch.set_default_dtype(torch.float64);T,B=150,2;n=32*B;k=R(T,n,K);k=k/k.norm(dim=-1,keepdim=True);x=[R(T,n,K)/K**.5,k,R(T,n,V),.85+.15*torch.rand(T,n),torch.rand(T,n),torch.zeros(3,n)];m=R(T,n,V);J=lambda o:(m*torch.tanh(o)).sum()
    S75.pos=[{7,40,63,71,100},{20,90,127,140}];S75.tt=[3,9];S75.u=[None]*B;S75.acc=torch.zeros(B,24,32,5,len(NAMES));S75.last={};S75.log=[];cs=[(5,0,63,3,2),(5,0,71,3,2),(5,1,127,30,3),(5,1,20,0,8),(5,0,7,11,4),(5,1,140,17,6)];S75.cap={q:None for q in cs};y=[u.clone().requires_grad_() for u in x];gr=torch.autograd.grad(J(Sc.apply(*y,5)),y);worst=0
    os.environ['SLOW']='';import importlib;G0=importlib.import_module('grad194');y2=[u.clone().requires_grad_() for u in x];go=torch.autograd.grad(J(OLD(G0).apply(*y2)),y2);print('gradients of the scan with taps against grad194',max(float((a-b).abs().max()/b.abs().max()) for a,b in zip(gr[:5],go[:5])))
    for q in cs:
        Rm,em,LR,Le,_=S75.cap[q];z=[]
        for w,l in((Rm,LR),(em,Le)):
            h=1e-5/float(w.norm());fd=[]
            for s in(1,-1): S75.inj={5:{q[2]:[(q[1]*32+q[3],s*h*w)]}};fd.append(float(J(Sc.apply(*x,5))))
            z.append(abs((fd[0]-fd[1])/2/h/l-1));worst=max(worst,z[-1])
        S75.inj=None;print(f'text {q[1]} write {q[2]} head {q[3]} {q[4]} bit: <L,R> {LR:+.6e} <L,e> {Le:+.6e}, finite difference relative error {z[0]:.1e} {z[1]:.1e}')
    a=S75.acc[:,5];i=NAMES.index;lg=S75.log;chk=max(float((torch.stack([(y[...,1] if p==1 else y[...,1]**2) for _,b,_,y in lg if b==bb]).sum(0)-a[bb,...,i(nm)]).abs().max()/a[bb,...,i(nm)].abs().max()) for bb in range(B) for nm,p in(('LR',1),('LR2',2)))
    nb=max(float((sum(u*w for u,w in zip(Y_[:-1],Y_[1:]))-a[bb,...,i('LR_n')]).abs().max()/a[bb,...,i('LR_n')].abs().max()) for bb in range(B) for Y_ in [[y[...,1] for _,b,_,y in lg if b==bb]]);print('sums against the single writes',chk,'neighbour products',nb,'samples',a[:,0,0,0].tolist(),'pairs',a[:,0,0,i('n_n')].tolist(),'<L,e> - <L,R> - <L,law>',float((a[...,i('Le')]-a[...,1]-a[...,i('Llaw')]).abs().max()/a[...,i('Le')].abs().max()))
    assert worst<1e-5 and chk<1e-12 and nb<1e-12 and a[:,0,0,0].tolist()==[5,4];print('ALL PASS')
def OLD(G):
    class S0(torch.autograd.Function):
        @staticmethod
        def forward(ctx,*x): return G0S.forward(ctx,*x)
        @staticmethod
        def backward(ctx,do): X=ctx.saved_tensors;return G.zero(X[:6],X[6:],do)
    G0S=types.SimpleNamespace(forward=FWD);return S0
def faith(f):
    """recorded inputs of one text (E-0187 rec), layers 8-15, every 4th head, every width: |R| of the closed loop (the codec's own state, uniform width, its constants) against one write from the exact state, WARM 0 / 1 / 2 / 4 / 8 (closed-loop writes after the placement)"""
    torch.set_grad_enabled(False);Rc=torch.load(f,map_location='cpu',weights_only=False,mmap=True);hs=[(j,h) for j in range(8,16) for h in range(j%4,32,4)];n=len(hs);I=Rc['inputs'];jj,hh=(torch.tensor(y) for y in zip(*hs));REP=Rc['H']//Rc['Hk'];l2=lambda y:y/(y.square().sum(-1,keepdim=True)+1e-6).sqrt();k=l2(I['k'][:,jj,hh//REP].float());q=l2(I['q'][:,jj,hh//REP].float());v=I['v'][:,jj,hh].float();g=I['g'][:,jj,hh].float().exp();be=I['b'][:,jj,hh].float()
    C=Const(dev='cpu');cs=[C.rows(j,torch.tensor([h])) for j,h in hs];c={x:torch.cat([y[x] for y in cs],1 if x in 'ha' else 0) for x in cs[0]};f8=lambda a,s:a.view(torch.float8_e4m3fn).float()*s[...,None];I0=Rc['init'];M=torch.stack([I0[j]['O0'][h] for j,h in hs]).float();P=torch.stack([f8(I0[j]['qp'][:,h],I0[j]['qps'][:,h]) for j,h in hs]);Q=torch.stack([f8(I0[j]['qv'][:,h],I0[j]['qvs'][:,h]) for j,h in hs]);TT=I0[0]['TT0']
    S=M+P.transpose(1,2)@Q;EP,EQ=P.clone(),Q.clone();tt=lambda i:torch.full((n,),TT+i);Ms=coded([M]*5,W,c['w'],tt(-1),c['psi'],c['U']);past=[];o=[];T=min(256,Rc['T'])
    for i in range(T):
        x=(k[i],v[i],g[i],be[i]);past=(past+[(S,EP,EQ)])[-8:];M0=Ms;Ms,P,Q,e,lw,Qe=write(Ms,P,Q,*x,tt(i),W,c);z=lambda R,M,nq:torch.stack([ip(R,R),ip(M,M),(nq[None,:,None]@R)[:,:,0].square().sum(-1)],-1)
        if i>=64 and i%16==0:
            nq=q[i+1];r=[z(e-lw,M0,nq)]
            for m in(0,1,2,4,8):
                Se,Pe,Qq=past[-max(m,1)];a=i-max(m,1)+1;B_=Se-Pe.transpose(1,2)@Qq
                if m: Y=coded([B_]*5,W,c['w'],tt(a-1),c['psi'],c['U']);Pe,Qq=fp8(Pe),fp8(Qq)
                else: Y=B_[None].expand(5,-1,-1,-1)
                for b in range(a,i+1): Y0=Y;Y,Pe,Qq,e_,l_,_=write(Y,Pe,Qq,k[b],v[b],g[b],be[b],tt(b),W,c)
                r.append(z(e_-l_,Y0,nq))
            o.append(torch.stack(r))
        S,EP=x2(g[i])*(S-x2(be[i])*k[i][:,:,None]*(k[i][:,None]@S))+x2(be[i])*k[i][:,:,None]*v[i][:,None],torch.cat([(x2(g[i])*(EP-x2(be[i])*k[i][:,None]*(EP@k[i][...,None])))[:,1:],(be[i][:,None]*k[i])[:,None]],1);EQ=torch.cat([EQ[:,1:],v[i][:,None]],1)
    o=torch.stack(o).mean(0);out=D+'E-0194/out/faith75_'+os.path.basename(f)[:-3]+'.npz';np.savez(out,o=o.numpy(),heads=np.array(hs),arms=['loop','0','1','2','4','8'],what=['R2','M2','qR2']);r=(o[...,0]/o[...,1]).sqrt();print(os.path.basename(f),n,'heads; |R| / |M| by width',W,'medians over heads')
    for a,m in enumerate(('closed loop','one write, raw state','placed, 1 write','placed, 2 writes','placed, 4 writes','placed, 8 writes')):
        cc=lambda u:[round(float(np.corrcoef(*(torch.log(u[y][w]).numpy() for y in(0,a)))[0,1]),3) for w in range(5)];md=lambda u:[round(float((u[a][w]/u[0][w]).sqrt().median()),3) for w in range(5)];print(f'  {m:22s} {[round(float(y),4) for y in r[a].median(-1).values]}  per head / closed loop: |R| {md(o[...,0])} corr of logs {cc(o[...,0])} | read of the next token {md(o[...,2])} corr {cc(o[...,2])}')
FWD=None
def fdtest(G,m,X,seed,gb=lambda:0.):
    z0=np.zeros((3,24,32),np.float32);setup(G,X,seed);S75.log=[];t0=time.time();H,N,_=G.run(m,X,z0,True,'N');print('objective',OBJ,'labels',LAB,'J',N,'places of Wait',S75.nw,f'{time.time()-t0:.0f} s, peak {gb():.1f} GB, samples',S75.acc[:,0,0,0,0].tolist());y=sorted(((abs(float(o[h,w,1])),j,b,t,h,W[w]) for j,b,t,o in S75.log for h,w in zip(*(u.tolist() for u in torch.unravel_index(o[...,1].abs().flatten().topk(3).indices,o.shape[:2])))),reverse=True);cs=[];E=[]
    for _,*q in y:
        if all(q[0]!=p[0] and q[4]!=p[4] for p in cs) and len(cs)<3: cs.append(tuple(q))
    setup(G,X,seed);S75.log=None;S75.cap={q:None for q in cs};G.run(m,X,z0,True,'N');cap,S75.cap=S75.cap,None
    for q in cs:
        Rm,em,LR,Le,_=cap[q]
        for n,w,l in(('R',Rm,LR),('e',em,Le)):
            f=[]
            for s in(.03,.1,.3,1.):
                r=[]
                for u in(1,-1): S75.inj={q[0]:{q[2]:[(q[1]*32+q[3],u*s*w)]}};r.append(G.run(m,X,z0,False)[1][q[1]])
                f.append((s,round((r[0]-r[1])/2/s,5)))
            S75.inj=None;E.append(min(abs(y/l-1) for _,y in f));print(f'layer {q[0]} text {q[1]} write {q[2]} head {q[3]} {q[4]} bit: <L,{n}> {l:+.5f}; central differences at eps {f}',flush=True)
    return E
def tiny():
    """whole path on a random 32-layer model of width 48, CPU"""
    import grad194 as G;from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as Q,Qwen3_5TextConfig as Cf;torch.manual_seed(1);G.dev='cpu';G.CL=299;c=Cf(vocab_size=300,hidden_size=48,intermediate_size=64,num_hidden_layers=32,num_attention_heads=2,num_key_value_heads=1,head_dim=32);c._attn_implementation='sdpa';md=Q(c).float()
    with torch.no_grad(): md.lm_head.weight.mul_(8)
    G.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:md);install(G);m=G.load();S75.C=Const(dev='cpu');rn=np.random.default_rng(0);X=[dict(rid=f'r{i}',prompt_ids=rn.integers(0,298,12+i).tolist(),hist=rn.integers(0,298,40).tolist(),meta=dict(think=None)) for i in range(2)];G.TM=40
    S=[l.linear_attn for l in m.model.layers if getattr(l,'linear_attn',None) is not None and hasattr(l.linear_attn,'_o')];z0=np.zeros((3,24,32),np.float32);setup(G,X,0);S75.u=[None]*2;a=G.run(m,X,z0,False)[1];f=[q.forward for q in S]
    for q in S: q.forward=q._o
    b=G.run(m,X,z0,False)[1]
    for q,g in zip(S,f): q.forward=g
    print('own-token N, tapped scan and stock model',a,b);assert np.allclose(a,b,rtol=1e-4)
    # drawn labels: E log p(label) = - entropy
    setup(G,X,0);n0=G.run(m,X,z0,False)[1];l0=dict(S75.lab);setup(G,X,0);assert np.allclose(G.run(m,X,z0,False)[1],n0) and all(torch.equal(l0[q],S75.lab[q]) for q in l0);setup(G,X,1);G.run(m,X,z0,False);print('drawn labels: repeatable, seed 1 changes',float(np.mean([(l0[q]!=S75.lab[q]).float().mean() for q in l0])));lg=torch.log_softmax(torch.randn(1,1,300)*2,-1).expand(1,40000,300);G2=types.SimpleNamespace(CL=299);S75.u=[torch.rand(40001,dtype=torch.float64)];S75.lab={};y=torch.zeros(1,40001,dtype=torch.long);tail(G2,types.SimpleNamespace(lm_head=lambda h:h),lg,y[:,1:]);p=lg[0,0].exp();q=torch.bincount(S75.lab[0][0],minlength=300)/40000;ch=float(((q-p)**2/p*40000).sum());print(f'label frequencies against the softmax: chi2 {ch:.0f} at 299 degrees of freedom');assert ch<400
    E=fdtest(G,m,X,0);print('best relative error of each finite difference',[f'{y:.1e}' for y in E]);assert max(E)<.02
    global OBJ,WAIT;OBJ='W';WAIT=[5,7]
    for x in X: x['hist'][20],x['hist'][33],x['hist'][36]=5,7,5
    E=fdtest(G,m,X,0);n=S75.nw;print('OBJ = W: places',n,'best relative error',[f'{y:.1e}' for y in E]);assert max(E)<.02 and n==[sum(t in WAIT for t in x['hist'][:G.TM]) for x in X];print('ALL PASS')
def main():
    global FWD
    a=sys.argv[1:]
    if a[0]=='const': return const()
    if a[0]=='faith': return faith(a[1])
    import grad194 as G;FWD=G.Scan.forward
    if a[0]=='tiny': return tiny()
    if a[0]=='cpu': return cpu()
    install(G);m=G.load();S75.C=Const();z0=np.zeros((3,24,32),np.float32);seed=int(os.environ.get('SEED',0));gb=lambda:torch.cuda.max_memory_allocated()/2**30
    if a[0]=='test': G.TM=G.TM or 500;return fdtest(G,m,[x for x in G.rows(*a[1:3]) if OBJ=='N' or any(q in WAIT for q in x['hist'][60:G.TM])][:2],seed,gb)
    out,sp,st,lo,hi=a[:5];B=int(a[5]) if len(a)>5 else 2;X=G.rows(sp,st)[int(lo):int(hi)];o=[]
    for i in range(0,len(X),B):
        x=X[i:i+B];t0=time.time();setup(G,x,seed);H,N,_=G.run(m,x,z0,True,'N');o.append((S75.acc.cpu().numpy(),H,N,[q['meta']['think'] for q in x],S75.nw));y=o[-1][0].sum((0,1,2));assert np.isfinite(o[-1][0]).all(),'not finite';print(i,len(X),'tokens',len(x[-1]['prompt_ids'])+o[-1][3][-1],f'{time.time()-t0:.0f} s peak {gb():.0f} GB J',N.round(2).tolist(),'places of Wait',S75.nw,'samples',o[-1][0][:,0,0,0,0].tolist(),'sum <L,R>^2 by width',y[:,2].round(3).tolist(),flush=True)
        np.savez(out+'.tmp.npz',d=np.concatenate([q[0] for q in o]),H=np.concatenate([q[1] for q in o]),N=np.concatenate([q[2] for q in o]),ntok=sum((q[3] for q in o),[]),nwait=sum((q[4] for q in o),[]),obj=OBJ,rids=[q['rid'] for q in X[:i+B]],names=NAMES,widths=W,stride=STRIDE,warm=WARM,seed=seed,spec=sp,label=LAB);os.replace(out+'.tmp.npz',out)
    print('ok')
if __name__=='__main__': main()
