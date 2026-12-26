"""price127.py = price103.py + last index 2 of st_G and st_I: SNAPSHOTS, the plain coding error (narrow: no compensation, no RSR, no history) of the exact state after every SNth write (env SN, default 64) with the adjoint of that place: the published kind of error (GGA Eq. 8) at the same places as the deployed writes. Sum over [..., :2] = price103.
price103.py = price102.py's adjoint + taps on the KV cache: the damage of narrowing ONE unit at token s, in one unit of account for both memories (state head = layer x head; KV unit = attention layer x K or V).
Objective of a row (text, s): N = sum over output positions p = s .. s + HOR - 1 of log p(label_p), nothing before s. Labels: LAB = draw (default, as price102: from the model's own softmax there, seed SEED + text id), LAB = own (the text's token),
  or WEIGHTS = npz rid -> array of len(hist): N = sum_p w[p + 1 - len(prompt)] log p(own token p + 1) (w[i] belongs to hist[i]); signed, for value weights.
An error put in at or after s acts only on tokens >= s, so: one exact forward without gradient to the last s (keeps the state before token s, 3 convolution inputs, all K and V), then the windows [s, s + HOR) of all s of B texts run as the rows
  of ONE batch with ONE backward pass. Token s (counted from 0) is the first one read under the new width = E-0194 replay104 and brk193's until = s.
Reference run (where the gradient is taken): fp32 model, exact state, KV stored at KREF bits (default 3 = the base of step 104, 4 with KVC = KVARN; 16 = exact) with the engine's window: query p reads K, V at j < 128 (p // 128 - 1) stored, the rest exact; prompt
  queries as in the chunked prefill. The gradient goes straight through the rounding of the reference (stored = exact + fixed offset). Rotated basis of the engine (x H) for K, V, their gradients and errors.
STATE, widths W = 2 3 4 6 8 from the EXACT state: conversion at s = the engine's narrow(): whole state coded once at count TT - 1, no compensation, no RSR, queue emptied; then the deployed write (price102.write: compensation, refit, quad phase, RSR 32, FP8 queue
  of 8) in CLOSED LOOP over the window on the exact run's keys, values, gates. e_t = stored total after write t - exact write of the stored total before it, L_t = dN / dS after write t through later reads.
KV, changes CHG a>b = 3>2 4>3 4>2 3>3 4>4. Errors are INCREMENTAL to a cache that stays at a, taken before any square: entries stored before s (j < s - 256): e = conv(Q_a(x), a, b) - Q_a(x); entries stored from s on (groups written at n = s, s + 128, ..): e = Q_b(x) - Q_a(x)
  (x = exact window value). a>a gives exactly 0 (checked in every run). a = KREF (kv_at_ref) is the change of the reference run itself; the others use the gradient of the KREF run. L = dN / d stored entry, summed over the reads p >= s that see it stored.
KVC = KIVI: min / max groups of 128 (K: tokens per channel, V: channels per token), conversion with the gain of E-0193 step 6 (brk193s.conv 'gain', here for any a > b). KVC = KVARN: E-0573's: first 128 tokens exact, 4 and 3 bit = min / max as KIVI, 2 bit = KVarN; 4>3
  neighbouring levels merged to their middle, 3>2 KVarN of the stored values with slope one, 4>2 = the chain of both.
OUT.npz (NaN = text too short for this s). st_* [text, s, 24 layers, 32 heads, width], kv_* [text, s, 8 attention layers, (K, V), change]; last axis below where given:
  G [2]  sum over writes and coordinates of (L * e)^2; [conversion at s, writes after]     I [2]  sum of <L, e>^2, one inner product per write: state = one head's matrix, KV = one token's vector of one KV head
  IW [2] KV only: the same with one inner product per WRITE EVENT = group of 128 tokens, all 4 KV heads (state: IW = I)     S1 = sum of all <L, e>, signed; S = S1^2
  S1w [1 + 4] S1 split by WRITE time: conversion, then the parts of the horizon (parts: tokens after s 0-64, 64-256, 256-1,024, 1,024-2,048; a KV group belongs to the part of its write n)      S1r [4] S1 split by READ time: the part of the read through which the error enters (both sum to S1)
  st_bytes [width], kv_bytes, kv_bytes_end [s, K / V, change]: bytes freed at s and at s + HOR (stored tokens x width with side data; state 32,768 B - codes - scales - queue)
usage: price103.py OUT.npz SPEC[,SPEC] SET|- LO HI [B texts] | cpu | tiny.  SET = meta 'set' or 'arm'; one row per group, longest last.  env HOR 2048, PARTS 0,64,256,1024,2048 (= step 104's windows), S 2048,4096,6144, KREF 3, KVC KIVI, LAB, WEIGHTS, SEED"""
import os,sys,json,time,zlib,types,numpy as np,torch,torch.nn.functional as F,torch.utils.checkpoint as ck
import price102 as Q,grad194 as G
E=os.environ.get;KVC=E('KVC','KIVI');HOR=int(E('HOR',2048));PB=tuple(int(x) for x in E('PARTS').split(',')) if E('PARTS') else tuple(x for x in(0,64,256,1024) if x<HOR)+(HOR,);SS=[int(x) for x in E('S','2048,4096,6144').split(',')];KREF=int(E('KREF') or(4 if KVC=='KVARN' else 3));LAB=E('LAB','draw');WF=E('WEIGHTS');W=Q.W;CHG=((3,2),(4,3),(4,2),(3,3),(4,4));K=V=128;SG=64;SN=int(E('SN',64))
C=types.SimpleNamespace(mode=None,cap=None,inj={},off={},frz=False,lab=None,only=None)      # only: state layers priced (tests)
def chk(): assert KVC in('KIVI','KVARN') and LAB in('draw','own') and HOR%128==0 and PB[0]==0 and PB[-1]==HOR and list(PB)==sorted(set(PB)) and all(s%128==0 and s>=256 for s in SS) and KREF in(3,4,16)
# ---------------------------------------------------------------- KV codecs: x [N, n, D], n a multiple of 128
def mm(x,role,b):
    """e61.fq_asym (= score98._fqK / _fqV at group 128 = quant_pack arithmetic of the engine)"""
    from e61 import fq_asym
    return fq_asym(x,b,128,-2 if role=='K' else -1)
def gain(x,role,a,b):
    """E-0193/code/brk193s.py conv, R = 'gain', with 7 -> 2^a - 1 and 3 -> 2^b - 1: the codes of a plain re-rounding, their spread about the group's middle divided by the slope of new on old"""
    A,B=2**a-1,2**b-1;ax=-2 if role=='K' else -1;y=x.float().movedim(ax,-1);s=y.shape;y=y.reshape(*s[:-1],-1,128);lo,hi=y.amin(-1,keepdim=True),y.amax(-1,keepdim=True);d=(hi-lo)/A;ok=d>0;d=torch.where(ok,d,torch.ones_like(d))
    r=((y-lo)/d).round();g2=(r*B/A).round()*A/B;m=r.mean(-1,keepdim=True);q=r-m;sl=(q*g2).sum(-1,keepdim=True)/(q*q).sum(-1,keepdim=True).clamp_min(1e-9);z=m+(g2-g2.mean(-1,keepdim=True))/sl.clamp_min(.5);z=torch.where(ok,z,r);return (z*d+lo).reshape(s).movedim(-1,ax).to(x.dtype)
# the next five are copies of qtopics E-0572/code/kvarn.py (imb, varn, codec) and drv.py (merge3, slope1), 12-26; kvarn.py follows huawei-csl/KVarN (Apache-2.0)
def imb(t): c,r=t.std(-2),t.std(-1);return c.amax(-1)/c.amin(-1).clamp_min(1e-8)+r.amax(-1)/r.amin(-1).clamp_min(1e-8)
def varn(m,rounds=16):
    N,R,C_=m.shape;lc,lr=m.new_zeros(N,1,C_),m.new_zeros(N,R,1);cur=m;best=imb(cur);sc,sr=lc.exp(),lr.exp()
    for _ in range(rounds):
        lc=(lc+cur.std(1,keepdim=True).clamp(1e-3,1e3).log()).clip(-.3,10.);cur=m/lc.exp()/lr.exp();lr=(lr+cur.std(2,keepdim=True).clamp(1e-3,1e3).log()).clip(-.3,10.);cur=m/lc.exp()/lr.exp()
        i=imb(cur);b=i<=best;k=b.view(N,1,1);sc=torch.where(k,lc.exp(),sc);sr=torch.where(k,lr.exp(),sr);best=torch.where(b,i,best)
    return m/sc/sr,sc,sr
def kvarn(X,role,bits=2):
    h,n,D=X.shape;t=X.float().reshape(-1,128,D);t=t.transpose(1,2) if role=='K' else t;b,sc,sr=varn(t);lo,hi=b.amin(2,keepdim=True),b.amax(2,keepdim=True);s=((hi-lo)/(2**bits-1)).clamp_min(1e-10);q=((b-lo)/s).round().clamp(0,2**bits-1);f=lambda z:z.half().float();y=(q*f(sr*s)+f(sr*lo))*f(sc)
    return (y.transpose(1,2) if role=='K' else y).reshape(h,n,D).to(X.dtype)
def merge3(x,role):
    t=(x.transpose(1,2) if role=='K' else x).float();g=t.reshape(*t.shape[:-1],-1,128);lo,hi=g.amin(-1,keepdim=True),g.amax(-1,keepdim=True);s=((hi-lo)/15).clamp_min(1e-10)
    y=(((g-lo)/s).round().clamp(0,15).div(2,rounding_mode='floor')*2+.5)*s+lo;y=y.reshape(t.shape);return (y.transpose(1,2) if role=='K' else y).contiguous().to(x.dtype)
def slope1(x,role):
    y=kvarn(x,role).float();u=x.float();d=1 if role=='K' else 2;um,ym=u.mean(d,keepdim=True),y.mean(d,keepdim=True);a,b=u-um,y-ym;ab=(a*b).sum(d,keepdim=True);aa=(a*a).sum(d,keepdim=True);return (ym+b*torch.where(ab>0,aa/ab.clamp_min(1e-12),torch.ones_like(ab)).clamp(.5,2.)).to(x.dtype)
def kvc(x,role,a,b,kind=None):
    """stored values, old width (16 = exact), new width -> values now stored"""
    k=kind or KVC
    if a==b or b>=16: return x
    if a>=16: return kvarn(x,role) if k=='KVARN' and b==2 else mm(x,role,b)
    if k=='KIVI': return mm(gain(x,role,a,b),role,b)
    return mm(merge3(x,role),role,3) if (a,b)==(4,3) else slope1(x,role) if (a,b)==(3,2) else slope1(kvc(x,role,4,3,k),role)
def bits_el(role,b):
    """stored bits per element with side data at head size 256"""
    return 2+((2*256+128) if role=='K' else (2*128+256))*16/32768 if KVC=='KVARN' and b==2 else b+32/128
def on4(f,x,*a): s=x.shape;return f(x.reshape(-1,*s[-2:]),*a).reshape(s)   # [rows, KV heads, n, D]
def had(n,like):
    h=torch.ones(1,1)
    while len(h)<n: h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    return (h/n**.5).to(like)
# ---------------------------------------------------------------- attention
def satt(q,Kx,Vx,M,sc): r=q.shape[1]//Kx.shape[1];f=lambda x:x.repeat_interleave(r,1);return torch.softmax((q@f(Kx).transpose(2,3)*sc).masked_fill(~M,-torch.inf),-1)@f(Vx)
def offs(x,first):
    """stored minus exact of the reference run, whole groups; first [rows]: index of the text's token 0 (KVarN keeps its first 128 tokens)"""
    n=x.shape[3]//128*128;j=torch.arange(n,device=x.device);o=[]
    for y,r in zip(x.split(1),'KV'): z=y[0][:,:,:n].bfloat16();o.append(((on4(kvc,z,r,16,KREF).to(y)-z.to(y))*keep(j,first))[None])
    return torch.cat(o)
def keep(j,first): return ((j>=first[:,None]+(128 if KVC=='KVARN' else 0))[:,None,:,None])
def attn(mod,q,k,v,mask,dropout=0.,scaling=None,**kw):
    H=had(q.shape[-1],q);q,k,v=q@H,k@H,v@H;li=C.ia[mod.layer_idx]
    if C.mode=='full':
        B,_,T,D=q.shape;o=torch.empty_like(q);first=torch.zeros(B,device=q.device,dtype=torch.long);kv=torch.stack([k,v]);of=torch.zeros_like(kv)
        if KREF<16: z=offs(kv,first);of[:,:,:,:z.shape[3]]=z
        for b in range(B):
            L=C.plen[b];cut=sorted({*range(0,T,128),min(L,T),T})
            for a,e in zip(cut,cut[1:]): t=128*max(0,a//128-(2 if a<L else 1));x=kv[:,b:b+1,:,:e].clone();x[:,:,:,:t]+=of[:,b:b+1,:,:t];M=torch.ones(e-a,e,dtype=torch.bool,device=q.device).tril(a);o[b:b+1,:,a:e]=satt(q[b:b+1,:,a:e],x[0],x[1],M,scaling)
        C.KV[li]=(kv,of)
    else: o=AttW.apply(q,k,v,li,scaling)
    return (o@H.T).transpose(1,2).contiguous(),None
def np_(): return len(PB)-1
def part(t): return sum(t>=b for b in PB[1:-1])
def chunks(): c=sorted({*range(0,HOR+1,128),*PB});return [(a,b,a//128*128-128) for a,b in zip(c,c[1:])]      # window queries a .. b - 1 read stored entries up to (end of the past) + tg
class AttW(torch.autograd.Function):
    @staticmethod
    def mix(kv,of,li,a,b,tg):
        P=C.Sx;x=kv[:,:,:,:P+b].clone();x[:,:,:,:P+tg]+=of[:,:,:,:P+tg]
        for (ro,r),e in (C.inj.get(('KV',li)) or {}).items(): n=min(P+tg,e.shape[1]);x[ro,r,:,:n]+=e[:,:n].to(x)
        j=torch.arange(P+b,device=kv.device);p=P+torch.arange(a,b,device=kv.device);return x,((j[None]<=p[:,None])[None]&(j>=C.first[:,None])[:,None])[:,None]
    @staticmethod
    def forward(ctx,q,k,v,li,sc):
        kv=torch.cat([C.past[li][0],torch.stack([k,v])],3)
        if KREF>=16: of=torch.zeros_like(kv)
        elif C.frz and li in C.off: of=C.off[li]
        else: of=torch.cat([C.past[li][1],offs(torch.stack([k,v]),C.first*0-999)],3)       # window tokens are never the text's first 128
        if C.frz: C.off[li]=of
        ctx.save_for_backward(q,kv,of);ctx.li,ctx.sc=li,sc;return torch.cat([satt(q[:,:,a:b],*AttW.mix(kv,of,li,a,b,t)[0].unbind(0),AttW.mix(kv,of,li,a,b,t)[1],sc) for a,b,t in chunks()],2)
    @staticmethod
    def backward(ctx,do):
        q,kv,of=ctx.saved_tensors;P=C.Sx;dq=torch.zeros_like(q);dx=torch.zeros_like(kv[:,:,:,P:]);m=P+HOR-256;gp=torch.zeros(np_(),*kv.shape[:3],m,kv.shape[-1],device=kv.device,dtype=kv.dtype)
        for a,b,t in chunks():
            x,M=AttW.mix(kv,of,ctx.li,a,b,t)
            with torch.enable_grad(): z=[y.detach().requires_grad_() for y in(q[:,:,a:b],x[0],x[1])];o=satt(*z,M,ctx.sc);gr=torch.autograd.grad(o,z,do[:,:,a:b])
            dq[:,:,a:b]=gr[0]
            for r in(0,1): dx[r,:,:,:b]+=gr[1+r][:,:,P:];gp[part(a),r,:,:,:P+t]+=gr[1+r][:,:,:P+t]
        price_kv(ctx.li,gp,kv[:,:,:,:m]);return dq,dx[0],dx[1],None,None
def price_kv(li,gp,kv):
    P,R=C.Sx,kv.shape[1];n=kv.shape[3];dev=kv.device;j=torch.arange(n,device=dev);old=(j<P-256);kp=keep(j,C.first);sm=lambda z,d:z.sum(d,dtype=torch.float64);grp=lambda z:z.view(*z.shape[:-1],-1,128).sum(-1);q=torch.tensor([part(i*128-P+256) for i in range(n//128)],device=dev)
    for ro,role in enumerate('KV'):
        x=kv[ro].bfloat16();f=lambda *a:on4(kvc,a[0],role,*a[1:]).to(kv);Y={16:x}
        for a in(2,3,4): Y[a]=on4(kvc,x,role,16,a)
        for ic,(a,b) in enumerate(CHG):
            e=torch.where(old[:,None],f(Y[a],a,b)-Y[a].to(kv),Y[b].to(kv)-Y[a].to(kv))*kp;p=gp[:,ro]*e;s=sm(p,-1);T=C.kv
            T['S1r'][:,li,ro,ic]+=sm(s,(2,3)).T;s=s.sum(0);g=sm(p.sum(0).square(),(1,3));w=grp(s.sum(1));og=grp(old.double())>0
            for k,u in((0,old),(1,~old)): T['G'][:,li,ro,ic,k]+=(g*u).sum(-1);T['I'][:,li,ro,ic,k]+=(s.square()*u).sum((1,2));T['IW'][:,li,ro,ic,k]+=(w.square()*(og if k==0 else ~og)).sum(-1)
            T['S1w'][:,li,ro,ic,0]+=(w*og).sum(-1)
            for k in range(np_()): T['S1w'][:,li,ro,ic,1+k]+=(w*(~og&(q==k))).sum(-1)
            if C.cap is not None:
                for r in range(R):
                    if ('KV',li,ro,r,ic) in C.cap: C.cap['KV',li,ro,r,ic]=(gp[:,ro,r].clone(),e[r].clone())
# ---------------------------------------------------------------- gated delta net
def fw(self,j,x):
    """= grad194.fw; full: exact state before every s, last 3 inputs of the convolution; win: start from them"""
    B,T,_=x.shape;m=self.in_proj_qkv(x).transpose(1,2);z=self.in_proj_z(x);be=self.in_proj_b(x).float().sigmoid();g=(-self.A_log.float().exp()*F.softplus(self.in_proj_a(x).float()+self.dt_bias)).exp();kz=self.conv1d.kernel_size[0]-1;full=C.mode=='full'
    if full: C.tail[j]={s:m[:,:,s-kz:s].clone() for s in SS if s<=T};m1=F.pad(m,(kz,0))
    else: m1=torch.cat([C.ptail[j],m],2)
    m=F.silu(F.conv1d(m1,self.conv1d.weight,None,groups=self.conv_dim)).transpose(1,2);q,k,v=torch.split(m,[self.key_dim,self.key_dim,self.value_dim],-1);rp=self.num_v_heads//self.num_k_heads
    n2=lambda y:G.MQ.l2norm(y.reshape(B,T,-1,self.head_k_dim).float(),dim=-1,eps=1e-6).repeat_interleave(rp,2);f=lambda y:y.transpose(0,1).reshape(T,B*32,*y.shape[3:]).contiguous();a=(f(n2(q)/self.head_k_dim**.5),f(n2(k)),f(v.reshape(B,T,32,-1).float()),f(g),f(be))
    if full:
        q,k,v,g,be=a;S=torch.zeros(B*32,K,V,device=x.device,dtype=v.dtype);o=torch.empty_like(v);C.S[j]={}
        for t in range(T):
            if t in SS: C.S[j][t]=S.view(B,32,K,V).clone()
            S=adv(S,k[t],v[t],g[t],be[t]);o[t]=(q[t][:,None]@S)[:,0]
        if T in SS: C.S[j][T]=S.view(B,32,K,V).clone()
    else: o=ScanW.apply(*a,C.pS[j],j)
    o=o.reshape(T,B,32,-1).transpose(0,1);return self.out_proj(self.norm(o.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim)).reshape(B,T,-1))
def adv(S,k,v,g,be): return torch.baddbmm(g[:,None,None]*S,k[:,:,None],(be[:,None]*(v-g[:,None]*(k[:,None]@S)[:,0]))[:,None])
class ScanW(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,g,be,S,j):
        T=len(q);ctx.j=j;o=torch.empty_like(v);sv=torch.empty(-(-T//SG),*S.shape,device=S.device,dtype=S.dtype);I=C.inj.get(('S',j)) or {}
        def put(S,t):
            if t in I:
                S=S.clone()
                for r,e in I[t]: S[r]+=e.to(S)
            return S
        S=put(S,-1)
        for t in range(T):
            if t%SG==0: sv[t//SG]=S
            S=adv(S,k[t],v[t],g[t],be[t]);o[t]=(q[t][:,None]@S)[:,0];S=put(S,t)
        ctx.save_for_backward(q,k,v,g,be,sv);return o
    @staticmethod
    def backward(ctx,do):
        """price102.zero without queue and law gradients; Lw[t + 1] = dN / dS after write t through later reads, Lw[0] = before token s"""
        q,k,v,g,be,sv=ctx.saved_tensors;T=len(q);dq,dk,dv,dg,db=(torch.empty_like(z) for z in(q,k,v,g,be));L=torch.zeros_like(sv[0]);Lw=torch.empty(T+1,*L.shape,device=L.device,dtype=L.dtype);e=lambda z:z[...,None];vm=lambda y,M:(y[:,None]@M)[:,0];mv=lambda M,y:(M@y[...,None])[...,0]
        for i in range(len(sv)-1,-1,-1):
            a,b=i*SG,min(T,(i+1)*SG);S=sv[i];st=[]
            for t in range(a,b): kS=vm(k[t],S);r=v[t]-e(g[t])*kS;w=e(be[t])*r;st.append((S,kS,r,w));S=torch.baddbmm(e(e(g[t]))*S,e(k[t]),w[:,None])
            for t in range(b-1,a-1,-1):
                S1,(S,kS,r,w)=S,st.pop();gt,bt=g[t],be[t];Lw[t+1]=L;dq[t]=mv(S1,do[t]);L=torch.baddbmm(L,e(q[t]),do[t][:,None]);c0=vm(k[t],L);c=-e(bt*gt)*c0;dk[t]=mv(L,w)+mv(S,c);dv[t]=e(bt)*c0;db[t]=(r*c0).sum(1);dg[t]=(L*S).sum((1,2))-bt*(kS*c0).sum(1);L=torch.baddbmm(e(e(gt))*L,e(k[t]),c[:,None])
        Lw[0]=L;price_state(ctx.j,q,k,v,g,be,sv[0],do,Lw);return dq,dk,dv,dg,db,None,None
def narrow(S,c,t):
    """replay104.narrow = the prefill's fit at count t, per width: statecodecs.fit_codes with the quad phase at 2 bit, no compensation, no RSR"""
    d=Q.phase(t,c['psi']);return torch.stack([Q.enc(S,b,c['w'],d)[0].to(S.dtype) for b in W])
def price_state(j,q,k,v,g,be,S,do,Lw):
    if C.only and j not in C.only: return
    n=len(S);R=n//32;h=torch.arange(32,device=S.device).repeat(R);c=Q.sel(C.const.rows(j,h),W);t0=C.tt.repeat_interleave(32);x2=Q.x2;T=C.st;V_=lambda z:z.view(len(W),R,32).permute(1,2,0)
    cp=[(z,z[2]*32+z[3],W.index(z[4])) for z in C.cap or () if z[0]=='S' and z[1]==j]
    def add(e,L,k_,p):
        z=L*e;s=V_(z.sum((-1,-2),dtype=torch.float64));T['G'][:,j,...,k_]+=V_(z.square().sum((-1,-2),dtype=torch.float64));T['I'][:,j,...,k_]+=s*s;T['S1w'][:,j,...,p]+=s
        for z,r,w in cp: C.cap[z].append((L[r].clone(),e[w,r].clone()))
    def snap(e,L):
        z=L*e;s=V_(z.sum((-1,-2),dtype=torch.float64));T['G'][:,j,...,2]+=V_(z.square().sum((-1,-2),dtype=torch.float64));T['I'][:,j,...,2]+=s*s
    M=narrow(S,c,t0-1);add(M-S,Lw[0],0,0);P=torch.zeros(n,8,K,device=S.device,dtype=S.dtype);U=torch.zeros(n,8,V,device=S.device,dtype=S.dtype)
    for t in range(len(q)):
        p=part(t);d=M+P.transpose(1,2)@U-S;y=x2(g[t])*((q[t][:,None]@d)-((q[t]*k[t]).sum(1)*be[t])[:,None,None]*(k[t][:,None]@d));T['S1r'][:,j,...,p]+=V_((y[:,:,0]*do[t]).sum(-1,dtype=torch.float64))
        M,P,U,e,_,qe=Q.write(M,P,U,k[t],v[t],g[t],be[t],t0+t,W,c);S=adv(S,k[t],v[t],g[t],be[t]);add(e+qe,Lw[t+1],1,1+p)
        if (t+1)%SN==0: snap(narrow(S,c,t0+t)-S,Lw[t+1])
# ---------------------------------------------------------------- one batch of texts
def install():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    G.fw=fw;m=G.load();AF['sdpa']=attn;C.ia={i:n for n,i in enumerate(i for i,t in enumerate(m.model.config.layer_types) if t!='linear_attention')};return m
def ids(x): return x['prompt_ids']+x['hist']
def valid(x,s): return len(ids(x))>s+HOR and len(x['prompt_ids'])<=s-256
@torch.no_grad()
def prefix(m,X):
    """exact forward to the last s any text needs; rows = [(text, s)]"""
    C.rows=[(i,s) for i,x in enumerate(X) for s in SS if valid(x,s)];C.X=X;C.off={};C.lab=None;C.inj={};C.tail,C.S,C.KV={},{},{}
    if not C.rows: return
    T=max(s for _,s in C.rows);I=torch.zeros(len(X),T,dtype=torch.long)
    for i,x in enumerate(X): y=ids(x)[:T];I[i,:len(y)]=torch.tensor(y)
    C.mode='full';C.plen=[len(x['prompt_ids']) for x in X];m.eval();h=m.model(inputs_embeds=m.model.embed_tokens(I.to(G.dev)),use_cache=False).last_hidden_state;C.full=h if C.cap is not None else None
    P=C.Sx=T;R=len(C.rows);C.first=torch.tensor([P-s for _,s in C.rows],device=G.dev);C.tt=torch.tensor([-(-C.plen[i]//128)-C.plen[i]+s for i,s in C.rows],device=G.dev)      # encode count of the write of token s
    C.pS={j:torch.cat([C.S[j][s][i] for i,s in C.rows]) for j in C.S};C.ptail={j:torch.stack([C.tail[j][s][i] for i,s in C.rows]) for j in C.tail};C.past={}
    for l,z in C.KV.items():
        o=[]
        for y in z:
            u=torch.zeros(2,R,y.shape[2],P,y.shape[-1],device=y.device,dtype=y.dtype)
            for r,(i,s) in enumerate(C.rows): u[:,r,:,P-s:]=y[:,i,:,:s]
            o.append(u)
        C.past[l]=o
    C.S=C.tail=C.KV=None
def tail(m,h,a,y,w):
    l=torch.log_softmax(m.lm_head(h).float(),-1);n=h.shape[1]
    if C.lab is None or a not in C.lab:
        z=y.clone()
        if LAB=='draw' and not WF:
            with torch.no_grad():
                for r,(i,s) in enumerate(C.rows):
                    for b in range(0,n,64): c=l[r,b:b+64].double().exp().cumsum(-1);z[r,b:b+64]=torch.searchsorted(c,(C.u[r][a+b:a+b+len(c)].to(c)*c[:,-1])[:,None])[:,0].clamp(max=l.shape[-1]-1)
        C.lab=C.lab or {};C.lab[a]=z
    return (l.gather(-1,C.lab[a][...,None])[...,0]*w).sum(1)
def window(m,grad=True,seed=0):
    """-> N per row; grad: fills C.st, C.kv (per row)"""
    R=len(C.rows);I=torch.tensor([ids(C.X[i])[s:s+HOR+1] for i,s in C.rows],device=G.dev);w=torch.ones(R,HOR,device=G.dev)
    if WF:
        z=np.load(WF)
        for r,(i,s) in enumerate(C.rows): x=C.X[i];a=np.asarray(z[x['rid']]);assert len(a)==len(x['hist']),('weights',x['rid'],len(a),len(x['hist']));w[r]=torch.tensor(a[s+1-C.plen[i]:s+1-C.plen[i]+HOR]).to(w)
    C.u=[torch.tensor(np.random.default_rng([seed,zlib.crc32(C.X[i]['rid'].encode()),1]).random(len(ids(C.X[i]))+1)[s:s+HOR]) for i,s in C.rows]
    nl,na=24,len(C.ia);z=lambda *s:torch.zeros(R,*s,dtype=torch.float64,device=G.dev)
    if grad: C.st=dict(G=z(nl,32,len(W),3),I=z(nl,32,len(W),3),S1w=z(nl,32,len(W),1+np_()),S1r=z(nl,32,len(W),np_()));C.kv=dict(G=z(na,2,len(CHG),2),I=z(na,2,len(CHG),2),IW=z(na,2,len(CHG),2),S1w=z(na,2,len(CHG),1+np_()),S1r=z(na,2,len(CHG),np_()))
    C.mode='win'
    with torch.set_grad_enabled(grad):
        h=m.model.embed_tokens(I[:,:-1])
        if grad: h.requires_grad_();m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False));m.train()
        else: m.eval()
        ps=torch.tensor([s for _,s in C.rows],device=G.dev)[:,None]+torch.arange(HOR,device=G.dev);y=m.model(inputs_embeds=h,position_ids=ps,use_cache=False).last_hidden_state;C.win=y.detach() if C.cap is not None else None;c=max(16,min(HOR,2048//R)//64*64)
        N=sum(ck.checkpoint(tail,m,y[:,a:a+c],a,I[:,1+a:1+a+c],w[:,a:a+c],use_reentrant=False) if grad else tail(m,y[:,a:a+c],a,I[:,1+a:1+a+c],w[:,a:a+c]) for a in range(0,HOR,c))
        if grad: torch.autograd.grad(N.sum(),h)
    return N.detach().double().cpu().numpy()
def nbytes():
    """state: E-0187 bytes187.hb + queue 8 (128 + 128 + 8) against FP16; KV: tokens stored at n are 128 (n / 128 - 1), KVarN's first 128 are exact"""
    sb=[32768-(b*2048+256+(1024 if b==2 else 256))-2112 for b in W];f=lambda n:[[(128*(n//128-1)-(128 if KVC=='KVARN' else 0))*1024*(bits_el(r,a)-bits_el(r,b))/8 for a,b in CHG] for r in 'KV'];return np.array(sb,float),np.array([f(s) for s in SS]),np.array([f(s+HOR) for s in SS])
def rows(sp,st):
    o={}
    for s in sp.split(','):
        for x in json.load(open(G.D+f'E-0191/specs/{s}.json'))['rows']:
            if st=='-' or st in(x['meta'].get('set'),x['meta'].get('arm')): o.setdefault(x.get('group') or x['rid'],x)
    return sorted(o.values(),key=lambda x:(len(ids(x)),x['rid']))
def batch(m,X,seed):
    """-> dict name -> [text, s, ..] with NaN where the text is too short, N [text, s]"""
    prefix(m,X);o={}
    if C.rows: N=window(m,True,seed)
    na=len(C.ia);sh={'st':(24,32,len(W)),'kv':(na,2,len(CHG))}
    for p,q in(('st',dict(G=3,I=3,S1w=1+np_(),S1r=np_())),('kv',dict(G=2,I=2,IW=2,S1w=1+np_(),S1r=np_()))):
        for n,d in q.items():
            z=np.full((len(X),len(SS),*sh[p],d),np.nan)
            for r,(i,s) in enumerate(C.rows): z[i,SS.index(s)]=getattr(C,p)[n][r].cpu().numpy()
            o[f'{p}_{n}']=z
        o[p+'_S1']=o[p+'_S1w'].sum(-1)
    for k in o:
        if k[:2]=='kv': assert (np.nan_to_num(o[k][:,:,:,:,[a==b for a,b in CHG]])==0).all(),(k,'a change that changes nothing is not free')
    o['N']=np.full((len(X),len(SS)),np.nan)
    for r,(i,s) in enumerate(C.rows): o['N'][i,SS.index(s)]=N[r]
    return o
# ---------------------------------------------------------------- tests
def fp64():
    """the tests run in double: .float() keeps doubles, so that finite differences resolve one entry"""
    f=torch.Tensor.float;torch.Tensor.float=lambda z,*a,**k:z.double();torch.set_default_dtype(torch.float64);import inspect,textwrap
    for c in [c for c in vars(G.MQ).values() if isinstance(c,type) and 'forward' in vars(c) and 'hidden_states.to(torch.float32)' in inspect.getsource(c)]: u=textwrap.dedent(inspect.getsource(c.forward)).replace('torch.float32','torch.float64');exec(u[u.index('def forward'):],vars(G.MQ),d:={});c.forward=d['forward'];print('double precision in',c.__name__)
    return f
def tcodec():
    torch.manual_seed(0);R=torch.randn;x=((R(4,1024,256)+.4*R(4,1,256))*(R(4,1024,1)*.3).exp()*(R(4,1,256)*.4).exp()).bfloat16();g=lambda z,r:(z.transpose(1,2) if r=='K' else z).float().reshape(-1,128)
    def sl(y,z,r): a,b=g(y,r),g(z,r);a=a-a.mean(1,keepdim=True);return float((a*b).sum()/(a*a).sum())
    f=os.path.dirname(os.path.abspath(__file__))+'/../../E-0193/code/brk193s.py';s=open(f).read();n=dict(torch=torch,R='gain',N=dict(n=0,sl0=0.,sl1=0.,er0=0.,er1=0.,off=0.,bad=0));exec(s[s.index('def conv('):s.index('k0, v0 =')],n)
    s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py').read();a,b=s.index('def ext():'),s.index('class PackedLinear');c,d=s.index('def _sh('),s.index('class Page:');ns=dict(torch=torch,os=os,G=128,_EXT=None,__name__='p80',__file__='packed80.py');exec(s[a:b]+s[c:d],ns)
    f3=os.path.dirname(os.path.abspath(__file__))+'/../../E-0093/code/engine93hq.py';s=open(f3).read();n3=dict(torch=torch,G=128);exec(s[s.index('def pack3('):s.index('def qpack(')],n3)
    for r in 'KV':
        ax=-2 if r=='K' else -1;t=lambda z:z.transpose(1,2).contiguous() if r=='K' else z.contiguous();y3=mm(x,r,3);z=kvc(y3,r,3,2,'KIVI');w=n['conv'](y3,ax);e=float((z.float()-w.float()).abs().max()/w.float().abs().max());assert torch.equal(gain(y3,r,3,2),w) and e<.01
        for b in(2,3,4): u=t(n3['unpack3'](*n3['quant_pack3'](t(x))) if b==3 else ns['unpack'](*ns['quant_pack'](t(x),b),b));assert torch.equal(u,mm(x,r,b)),(r,b,'min / max codec is not the packed one')
        pl=lambda a,b:sl(mm(x,r,a),mm(mm(x,r,a),r,b),r);o={f'{k} {a}>{b}':round(sl(mm(x,r,a),kvc(mm(x,r,a),r,a,b,k),r),4) for k in('KIVI','KVARN') for a,b in((4,3),(3,2),(4,2))};er=lambda y,z:round(float((z.float()-y.float()).square().sum()/y.float().square().sum()),4)
        print(r,'min / max = the engine\'s packed codec at 2, 3, 4 bit; 3>2 gain = brk193s.conv, re-packing moves it by at most',f'{e:.1e}','| slope of new on stored: plain',{f'{a}>{b}':round(pl(a,b),4) for a,b in((4,3),(3,2),(4,2))},'here',o,'| fresh 2 bit KVarN',round(sl(x,kvarn(x,r),r),4),'| error 3>2 plain, KIVI gain, KVarN',er(y3,mm(y3,r,2)),er(y3,z),er(y3,kvc(y3,r,3,2,'KVARN')))
        assert all(abs(v-1)<.02 for q,v in o.items() if q not in('KVARN 4>2',)) and abs(pl(4,3)-1.065)<.02
def cpu():
    chk();tcodec();torch.manual_seed(0)
    # conversion of the state against the plain torch codec of the engine tests
    C.const=Q.rand_const('cpu');c=C.const.rows(5,torch.arange(32));S=(torch.randn(32,K,6)@torch.randn(32,6,V))*.3+torch.randn(32,K,V)*.2;t=torch.randint(1,4000,(32,));Y=narrow(S,c,t)
    print('conversion: relative squared error by width',[round(float(((y-S)**2).sum()/(S**2).sum()),5) for y in Y])
    sys.path.append(os.path.dirname(os.path.abspath(__file__))+'/../../E-0127/code');import statecodecs as SC,d170
    for i,b in enumerate(W):
        for h in range(0,32,7):
            r=d170.fit_dither(S[None],torch.full((32,),b),c['w'],5,int(t[h]),0,SC.fit_codes)[0][0,h];d=(Y[i][h]-r).abs()/r.abs().max();assert (d>1e-5).float().mean()<1e-4,(b,h,float(d.max()))
    print('conversion = statecodecs.fit_codes (d170 phase at 2 bit), 5 widths x 5 heads')
    fp64();tatt();scan();print('ALL PASS')
def scan():
    """state part alone: gradients against autograd, S1 of whole units against finite differences, by write = by read, sums against single writes"""
    global HOR,PB;h0,HOR,PB=(HOR,PB),64,(0,8,16,40,64);torch.manual_seed(0);R=2;n=32*R;T=HOR;r=torch.randn;k=r(T,n,K);k=k/k.norm(dim=-1,keepdim=True);x=[r(T,n,K)/K**.5,k,r(T,n,V),.85+.15*torch.rand(T,n),torch.rand(T,n)];S=r(n,K,6)@r(n,6,V)*.3+.2*r(n,K,V);u=r(T,n,V);J=lambda o:(u*torch.tanh(o)).sum()
    z=lambda *s:torch.zeros(R,24,32,5,*s);C.st=dict(G=z(2),I=z(2),S1w=z(5),S1r=z(4));C.tt=torch.tensor([300,411]);C.inj={};us=[(0,3,2),(1,30,2),(1,8,3),(0,17,6)];C.cap={('S',5,*q):[] for q in us};y=[a.clone().requires_grad_() for a in x];gr=torch.autograd.grad(J(ScanW.apply(*y,S,5)),y)
    y2=[a.clone().requires_grad_() for a in x];A=S;o=[]
    for t in range(T): A=adv(A,*(a[t] for a in y2[1:]));o.append((y2[0][t][:,None]@A)[:,0])
    g2=torch.autograd.grad(J(torch.stack(o)),y2);e=max(float((a-b).abs().max()/b.abs().max()) for a,b in zip(gr,g2));print('window scan: gradients against autograd',f'{e:.1e}');assert e<1e-9
    a,b=C.st['S1w'].sum(-1)[:,5],C.st['S1r'].sum(-1)[:,5];e=float((a-b).abs().max()/a.abs().max());print('S1 by write time = by read time, all heads and widths',f'{e:.1e}');assert e<1e-9;bad=0
    for r_,h,w in us: bad=max(bad,fds(('S',5,r_,h,w),lambda:float(J(ScanW.apply(*x,S,5)))))
    assert bad<1e-5;C.cap=None;HOR,PB=h0
def tatt():
    """attention part alone: against plain autograd through the same mixture of stored and exact entries"""
    global HOR,KREF,PB;h0,k0,HOR,KREF,PB=(HOR,PB),KREF,256,3,(0,32,64,128,256);torch.manual_seed(0);r=torch.randn;R,P,D=2,384,128;q,k,v=(r(R,h,HOR,D).requires_grad_() for h in(4,2,2));C.Sx,C.first,C.inj,C.frz=P,torch.tensor([0,128]),{},False;pk=r(2,R,2,P,D);pk[:,1,:,:128]=0;C.past={0:(pk,offs(pk,C.first))};z=lambda *s:torch.zeros(R,8,2,len(CHG),*s);C.kv=dict(G=z(2),I=z(2),IW=z(2),S1w=z(5),S1r=z(4));C.cap={('KV',0,ro,a,ic):None for ro in(0,1) for a in(0,1) for ic in(0,)}
    o=AttW.apply(q,k,v,0,.3);u=r(o.shape);g=torch.autograd.grad((u*torch.tanh(o)).sum(),(q,k,v));of=torch.cat([C.past[0][1],offs(torch.stack([k,v]).detach(),C.first*0-999)],3);st=torch.zeros(2,R,2,P+HOR,D,requires_grad=True);x=torch.cat([pk,torch.stack([k,v])],3)+0;p=[]
    for t in range(HOR):
        n=P+t//128*128-128;y=torch.cat([x[:,:,:,:n]+of[:,:,:,:n]+st[:,:,:,:n],x[:,:,:,n:P+t+1]],3);f=lambda a:a.repeat_interleave(2,1);w=(q[:,:,t:t+1]@f(y[0]).transpose(2,3)*.3).masked_fill((torch.arange(P+t+1)<C.first[:,None])[:,None,None],-torch.inf);p.append(torch.softmax(w,-1)@f(y[1]))
    p=torch.cat(p,2);g2=torch.autograd.grad((u*torch.tanh(p)).sum(),(q,k,v,st));e=[float((o-p).abs().max())]+[float((a-b).abs().max()/b.abs().max()) for a,b in zip(g,g2)]+[max(float((C.cap['KV',0,ro,a,0][0].sum(0)-g2[3][ro,a,:,:P]).abs().max()/g2[3].abs().max()) for ro in(0,1) for a in(0,1))];print('window attention against plain autograd: output, dq, dk, dv, gradient of the stored entries',[f'{y:.1e}' for y in e]);assert max(e)<1e-9;C.cap=None;(HOR,PB),KREF=h0,k0
def fds(q,f):
    """all errors of one state unit put in at once: central difference against its S1; G, I, S1 against the single writes"""
    _,j,r,h,w=q;z=C.cap[q];iw=W.index(w);v=[];T={a:b[r,j,h,iw].clone() for a,b in C.st.items()}
    for s in(.1,-.1,.01,-.01,.001,-.001): C.inj={('S',j):{t-1:[(r*32+h,s*e)] for t,(_,e) in enumerate(z)}};v.append(f())
    C.inj={};d=[(v[0]-v[1])/.2,(v[2]-v[3])/.02,(v[4]-v[5])/.002];p=[(l*e) for l,e in z];g=torch.stack([sum((y*y).sum() for y in p[1:]),sum(y.sum()**2 for y in p[1:]),p[0].square().sum(),p[0].sum()**2,sum(y.sum() for y in p)]);t=torch.stack([T['G'][1],T['I'][1],T['G'][0],T['I'][0],T['S1w'].sum()]).cpu();e=float(((g.cpu()-t)/t).abs().max());S=float(T['S1w'].sum());D_=[abs(y/S-1) for y in d];r_=min(D_);print(f'state layer {j} row {r} head {h} {w} bit, {len(z)} errors at once: S1 {S:+.6e}, finite difference relative error at .1, .01, .001 of the error {D_[0]:.1e} {D_[1]:.1e} {D_[2]:.1e}; G, I, S1 against single writes {e:.1e}',flush=True);assert e<1e-6;return r_
def fdk(q,f):
    _,li,ro,r,ic=q;gp,e=C.cap[q];T={a:b[r,li,ro,ic] for a,b in C.kv.items()};v=[]
    for s in(.1,-.1,.01,-.01,.001,-.001): C.inj={('KV',li):{(ro,r):s*e}};v.append(f())
    C.inj={};d=[(v[0]-v[1])/.2,(v[2]-v[3])/.02,(v[4]-v[5])/.002];p=gp.sum(0)*e;P=C.Sx;o=P-256;s1=float(T['S1w'].sum());y=[p[:,:o],p[:,o:]];g=[];t=[]
    for k in(0,1): g+=[sum(float((y[k][:,a]**2).sum()) for a in range(y[k].shape[1])),sum(float(y[k][h,a].sum())**2 for h in range(len(p)) for a in range(y[k].shape[1])),sum(float(y[k][:,a:a+128].sum())**2 for a in range(0,y[k].shape[1],128))];t+=[float(T[a][k]) for a in('G','I','IW')]
    g+=[float(p.sum()),float(T['S1r'].sum())];t+=[s1,s1];x=max(abs(a/b-1) if b else abs(a) for a,b in zip(g,t));D_=[abs(y/s1-1) for y in d];r_=min(D_);print(f'KV layer {li} {"KV"[ro]} row {r} {CHG[ic]}: S1 {s1:+.6e} (conversion {float(T["S1w"][0]):+.3e}), finite difference relative error at .1, .01, .001 of the error {D_[0]:.1e} {D_[1]:.1e} {D_[2]:.1e}; G, I, IW, S1 against single entries {x:.1e}',flush=True);assert x<1e-6;return r_
def tiny():
    """whole path on a random 32-layer model of width 48 in double. tiny [0|1|2|3]: only this part (KV exact | 3 bit KIVI | 3 bit KVARN | batches, skipping, weights); about 20 min each on 8 cores"""
    global HOR,SS,KREF,KVC,WF,LAB,W,PB;PB=(0,32,64,128,256);W=(2,3);from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as M,Qwen3_5TextConfig as Cf
    fp64();torch.manual_seed(1);G.dev='cpu';G.CL=299;c=Cf(vocab_size=300,hidden_size=48,intermediate_size=64,num_hidden_layers=32,num_attention_heads=2,num_key_value_heads=1,head_dim=128);c._attn_implementation='sdpa';md=M(c).double()
    with torch.no_grad(): md.lm_head.weight.mul_(8)
    G.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:md);m=install();C.const=Q.Const(dev='cpu');C.const.z={a:b.double() for a,b in C.const.z.items()};HOR=256;SS=[384,512];chk();rn=np.random.default_rng(0);X=[dict(rid=f'r{i}',prompt_ids=rn.integers(0,298,(37,61,20)[i]).tolist(),hist=rn.integers(0,298,(760,640,300)[i]).tolist(),meta={}) for i in range(3)]
    assert [(i,s) for i,x in enumerate(X) for s in SS if valid(x,s)]==[(0,384),(0,512),(1,384)];lay=[l.linear_attn for l in m.model.layers if hasattr(getattr(l,'linear_attn',None),'_o')]
    worst=0;part=sys.argv[2] if len(sys.argv)>2 else '0123'
    for ip,(kv,cd) in enumerate(((16,'KIVI'),(3,'KIVI'),(3,'KVARN'))):
        if str(ip) not in part: continue
        KREF,KVC=kv,cd;C.only={2,20} if kv==16 else {9};C.cap={('S',2,2,30,2):[],('S',20,1,11,2):[]} if kv==16 else {('S',9,0,5,2):[]};C.cap.update({('KV',a,b,r,i):None for a,b,r,i in((0,0,0,0),(0,1,1,0),(3,0,2,2),(6,1,0,1),(5,0,1,2))});C.frz=False;t0=time.time();prefix(m,X);C.frz=True;N=window(m);a,b=C.st['S1w'].sum(-1),C.st['S1r'].sum(-1);e=float((a-b).abs().max()/a.abs().max());print(f'KREF {kv} {cd}: rows {C.rows} N {N.round(4)} {time.time()-t0:.0f} s; state S1 by write = by read {e:.1e}',flush=True);assert e<1e-8
        f=lambda r:window(m,False)[r]
        for q in list(C.cap):
            worst=max(worst,fds(q,lambda:f(q[2])) if q[0]=='S' else fdk(q,lambda:f(q[3])))
        if kv==16:      # the window continues the exact forward; and is the stock model
            w=C.win.clone();s0=SS;SS,HOR=[640],128;h=X[0];prefix(m,[h]);k=C.full[0];SS,HOR=s0,256;e=float((k[384:640]-w[0]).abs().max()/k.abs().max())
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
            AF['sdpa']=lambda mod,q,k,v,mask,dropout=0.,scaling=None,**kw:(F.scaled_dot_product_attention(q,k.repeat_interleave(q.shape[1]//k.shape[1],1),v.repeat_interleave(q.shape[1]//v.shape[1],1),is_causal=True,scale=scaling).transpose(1,2).contiguous(),None);fs=[l.forward for l in lay]
            for l in lay: l.forward=l._o
            m.eval()
            with torch.no_grad(): st=m.model(input_ids=torch.tensor([ids(h)[:640]]),use_cache=False).last_hidden_state[0]
            for l,g in zip(lay,fs): l.forward=g
            AF['sdpa']=attn;e2=float((st-k).abs().max()/st.abs().max());print('window hidden states against one long exact forward',f'{e:.1e}','; that against the stock model',f'{e2:.1e}');assert e<1e-9 and e2<1e-5
        else:
            w=C.win.clone();s0=SS;SS,HOR=[640],128;prefix(m,[X[0]]);e=float((C.full[0][384:640]-w[0]).abs().max()/C.full.abs().max());SS,HOR=s0,256;print('stored KV: window against one long forward',f'{e:.1e}');assert e<1e-9
    print('worst finite difference',f'{worst:.1e}');assert worst<1e-4
    if '3' not in part: return print('PART PASS')
    C.only={9}
    KREF,KVC=3,'KIVI';C.cap=None;C.frz=False;o=batch(m,X,0);z=[abs(o['kv_'+k][0,0][:,:,3:]).max() for k in('G','I','IW','S1','S1w','S1r')];print('3>3 and 4>4: largest |G|, |I|, |IW|, |S1|, parts',z,'; 3>2 S1',o['kv_S1'][0,0][:2,:,0].round(5).tolist());g=o['kv_G'][0,0][:,:,:3];print('smallest G of a real change',g.min(),np.argwhere(~(g>0))[:4].tolist());assert max(z)==0;assert (g>0).all();na=lambda i,s:bool(np.isnan(o['kv_S1'][i,s]).all() and np.isnan(o['st_S1'][i,s]).all() and np.isnan(o['N'][i,s]));fi=lambda i,s:bool(np.isfinite(o['kv_S1'][i,s]).all() and np.isfinite(o['st_G'][i,s]).all());print('priced',[[(fi(i,k),na(i,k)) for k in(0,1)] for i in range(3)]);assert fi(0,0) and fi(0,1) and fi(1,0) and na(1,1) and na(2,0) and na(2,1);o1=batch(m,X[1:2],0);e=max(float(np.nanmax(np.abs(o1[k][0]-o[k][1]))/np.nanmax(np.abs(o[k][1]))) for k in o);print('texts too short for an s are skipped (NaN); a text alone = in a batch of unequal texts',f'{e:.1e}');assert e<1e-8
    o2=batch(m,X[2:],0);assert not C.rows and np.isnan(o2['kv_S1']).all()
    import tempfile;f=tempfile.mkdtemp()+'/w.npz';np.savez(f,**{x['rid']:np.ones(len(x['hist'])) for x in X});LAB='own';a=batch(m,X[1:2],0);WF=f;b=batch(m,X[1:2],0);np.savez(f,**{x['rid']:-2*np.ones(len(x['hist'])) for x in X});d=batch(m,X[1:2],0);r=lambda u,v:float(np.nanmax(np.abs(u-v))/np.nanmax(np.abs(v)));e=max(r(b['kv_S1'],a['kv_S1']),r(d['st_S1'],-2*a['st_S1']),r(d['kv_S1'],-2*a['kv_S1']),r(d['kv_G'],4*a['kv_G']));print('weights 1 = own tokens, weights -2 = -2 x S1, 4 x G',f'{e:.1e}');assert e<1e-9;print('ALL PASS')
def main():
    a=sys.argv[1:]
    if a[0] in('cpu','tiny'): return globals()[a[0]]()
    chk();out,sp,st,lo,hi=a[:5];B=int(a[5]) if len(a)>5 else 2;seed=int(E('SEED',0));A=rows(sp,st);X=A[int(lo):int(hi)];print('texts',len(A),'long enough per s',{s:sum(valid(x,s) for x in A) for s in SS},'taken',len(X),flush=True);m=install();C.const=Q.Const();o=[];gb=lambda:torch.cuda.max_memory_allocated()/2**30;sb,kb,ke=nbytes()
    for i in range(0,len(X),B):
        x=X[i:i+B];t0=time.time();r=batch(m,x,seed);o.append(r);assert all(np.isfinite(r[k][n,SS.index(s)]).all() for k in r for n,s in C.rows),'not finite';a,b=(r['st_'+k].sum(-1) for k in('S1w','S1r'));ch=float(np.nanmax(np.abs(a-b))/np.nanmax(np.abs(a))) if C.rows else 0.
        print(i,len(X),'rows',len(C.rows),f'{time.time()-t0:.0f} s peak {gb():.0f} GB N',r['N'].round(1).tolist(),f'state S1 by write against by read {ch:.1e}','| mean S by width',np.nanmean(r['st_S1']**2,(0,1,2,3)).round(6).tolist(),'| KV',CHG,'K, V',np.nanmean(r['kv_S1']**2,(0,1,2)).round(4).tolist(),flush=True)
        np.savez(out+'.tmp.npz',**{k:np.concatenate([q[k] for q in o]) for k in o[0]},rids=[q['rid'] for q in X[:i+B]],plen=[len(q['prompt_ids']) for q in X[:i+B]],s=SS,hor=HOR,parts=PB,widths=W,changes=CHG,kv_at_ref=[a==KREF for a,_ in CHG],roles=['K','V'],att_layers=list(C.ia),st_bytes=sb,kv_bytes=kb,kv_bytes_end=ke,kref=KREF,kvc=KVC,label='weights '+WF if WF else LAB,seed=seed,spec=sp,set=st);os.replace(out+'.tmp.npz',out)
    print('ok')
if __name__=='__main__': main()
