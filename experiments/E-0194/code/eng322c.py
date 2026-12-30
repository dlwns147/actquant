"""eng322c.py SPEC (container aqrl_e187): batched free generation for Nemotron-3-Nano-4B (Mamba-2 + attention) with the state and the KV stored packed at a width a head, lowered during generation by a plan (sol322c.plan).
Numerics = hy322c.py's replay path (codec, FP8 queue of 8, one fold in 9 writes, KIVI groups of 128, signs + Hadamard, exact windows). Prompt: transformers forward, exact, one text at a time. Every later token: step() below.
SPEC E-0191/specs/NAME.json {model, stop: [ids], samp: {temperature, top_p}, slots, rows: [{id, group, prompt_ids, seed, max, cap, plan: {state, kv, ev, reach}}]}
     plan = what sol322c.plan(g, O, P, max, cap) returned for this row (every state head and KV unit listed; ev [token, 's', layer, head, width] | [token, 'k', att layer, role, head, width]); group = name of the KV signs (hy322c: rid)
OUT  E-0194/b/NAME.jsonl, one line a finished text, flushed: id, seed, prompt, n, ended, reason (eos | full = nothing left to lower and memory full | max), tokens, text, events [[token, state cuts, KV cuts]], bytes (largest ledger), cap. Ids on file are skipped. LAST LINE of the log '[eng322] DONE'
STORE one pool a width with a fixed place for every (layer, row, head) or KV block: codes really packed (8 6 4 3 2 bit), scales FP16. Ledger of a row = bytes of the places its widths point to = sol322c's count (asserted at start). The pools themselves are allocated once for the worst case (every head at any width), so torch's peak does not fall when a head goes down
KV scales are FP16 (min, step), 4 B a group as the ledger charges; hy322c.py keeps them in FP32: a decoded value (BF16) then differs in its last bit now and then
FUNCTIONS torch.compile (inductor) on the six hot functions, not hand-written Triton: the same text runs plain on a CPU, so the CPU test covers what the card runs; a list of heads is cut in pieces of ONE size (filled up with its last entry, which only repeats a result), so nothing is compiled twice"""
import json,math,os,sys,time,types,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import sol322;sol322.H=''                                      # geo() then takes a full path
from hyb322c import dv
from hy322c import had,sign
A_='/SSD/actquant_rloop/';SW=(8,6,4,3,2);KW=(4,3,2);SEG=128;CH={8:(8,),6:(4,2),4:(4,),3:(2,1),2:(2,)};F8=torch.float8_e4m3fn;U8=torch.uint8
# ---------------------------------------------------------------- codes
# rounding to FP16 / BF16 and back, written with the bits of the FP32 number: the compiler (inductor) drops x.half().float() as useless and would fit the scales to unrounded values (seen in eng322ct.py comp). Equal to the plain conversions for every value (eng322ct.py cpu, 1)
def _r(x,k): i=x.view(torch.int32);return ((i+(2**(k-1)-1)+((i>>k)&1))&-2**k).view(torch.float32)
def hf(x): x=x.clamp(-65504,65504);return torch.where(x.abs()<2**-14,torch.round(x*2.**24)*2.**-24,_r(x,13))
def bf(x): return _r(x,16)
def pack(c,w):
    """c [.., n] uint8 -> [.., n w / 8]; a width is cut in fields of 8, 4, 2, 1 bit"""
    o=[];s=0
    for k in CH[w]:
        v=((c>>s)&(2**k-1)).unflatten(-1,(8//k,-1));a=v[...,0,:]
        for i in range(1,8//k): a=a|(v[...,i,:]<<(k*i))
        o.append(a);s+=k
    return torch.cat(o,-1)
def unpack(b,w):
    n=b.shape[-1]*8//w;o=0;s=0;a=0
    for k in CH[w]:
        m=n*k//8;v=b[...,a:a+m]
        if k<8: v=((v[...,None,:]>>(torch.arange(8//k,device=b.device,dtype=U8)*k)[:,None])&(2**k-1)).flatten(-2)
        o=o+(v.float() if s==0 else v.float()*2**s);s+=k;a+=m
    return o
def enc8(x): s=x.abs().amax(-1,keepdim=True).float()/448;return dv(x.float(),s).clamp(-448,448).to(F8).view(U8),s[...,0]
def dec8(c,s): return c.view(F8).float()*s[...,None]
def level(c,w): return c*2-3 if w==2 else c-(2**(w-1)-1)
def encode(x,w):
    """hyb322c.codec for [m, N, V], kept as codes, row scales [m, N, groups], column scales [m, V]"""
    two=w==2;V=x.shape[-1];gr=round(V/32) if two else 1;qm=3. if two else float(2**(w-1)-1);r0=hf(x.unflatten(-1,(gr,-1)).abs().mean(-1).clamp_min(1e-20).sqrt());r=r0.repeat_interleave(V//gr,-1) if two else r0;y0=dv(x,r)
    en=(lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.)) if two else (lambda y:torch.round(y).clamp(-qm,qm))
    c=hf(y0.abs().amax(-2,keepdim=True)/qm);v=r*en(dv(y0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*x).sum(-2,keepdim=True)/den.clamp_min(1e-30),c));q=en(dv(y0,c));return pack(((q+3)/2 if two else q+qm).to(U8),w),r0.half(),c[:,0].half()
def decode(b,r,c,w):
    V=c.shape[-1];r=r.float();r=r.repeat_interleave(V//r.shape[-1],-1) if r.shape[-1]>1 else r;return r*c.float()[:,None]*level(unpack(b,w),w)
def fold(pb,pr,pc,i,U,B,d,w):
    """stored matrix, then its nine writes in the order and the arithmetic of hy322c.step_scan (the codes come out the same)"""
    S=decode(pb[i],pr[i],pc[i],w)
    for j in range(9): S=S*d[:,j,None,None]+B[:,j,:,None]*U[:,j,None,:]
    return S
def read(pb,pr,pc,i,a,w):
    """a [m, N] (C x decay) -> sum over the rows of a x M, not written out"""
    V=pc.shape[-1];r=pr[i].float()*a[...,None];r=r.repeat_interleave(V//r.shape[-1],-1) if r.shape[-1]>1 else r;return pc[i].float()*(r*level(unpack(pb[i],w),w)).sum(1)
def kcode(t,w,ax):
    """hy322c.mm as (codes, (min, step) FP16)"""
    L=2**w-1;lo,hi=t.amin(ax,keepdim=True),t.amax(ax,keepdim=True);d=((hi-lo)/L).clamp_min(1e-10);return pack(((t-lo)/d).round().clamp(0,L).to(U8),w),torch.stack([lo,d],-1).half()
def kval(b,s,w): return bf(unpack(b,w)*s[...,1].float()+s[...,0].float())
def middle(t,w,ax):
    """first half of hy322c.shift: neighbouring levels of w + 1 bit to their middle"""
    n=2**(w+1)-1;lo,hi=t.amin(ax,keepdim=True),t.amax(ax,keepdim=True);d=((hi-lo)/n).clamp_min(1e-10);c=((t-lo)/d).round().clamp(0,n);return bf((torch.div(c,2,rounding_mode='floor')*2+.5)*d+lo)
def score(pb,ps,p,q,w): return (q[:,:,None]*kval(pb[p],ps[p],w)[:,None]).sum(-1)                     # q [m, queries, D] -> [m, queries, 128]
def mix(pb,ps,p,a,w): return (a[...,None]*kval(pb[p],ps[p],w)[:,None]).sum(-2)                        # a [m, queries, 128] -> [m, queries, D]
def pieces(i,n): return np.concatenate([i,np.repeat(i[-1:],-len(i)%n)]).reshape(-1,n) if len(i) else np.zeros((0,n),np.int64)
def own(f,w):
    """f at width w as a function with a code object of its own: torch.compile keeps and checks its results by code object"""
    h=lambda *a:f(*a,w);return types.FunctionType(h.__code__.replace(co_name=f'{f.__name__}{w}'),h.__globals__,f'{f.__name__}{w}',None,h.__closure__)
# ---------------------------------------------------------------- engine
class Engine:
    def __init__(s,model,cfgdir,R,tokens,comp,sizes=(1024,512,1024)):
        """R rows, at most `tokens` cached tokens a row; sizes = heads a read piece, heads a fold piece, blocks a KV piece"""
        s.g=g=sol322.geo(cfgdir);s.R,s.m=R,model.model;s.head=model.lm_head;s.dev=dev=s.head.weight.device;s.dt=dt=s.head.weight.dtype;L,H,N,V,Gr,A,Hk,D=(g[k] for k in('L','H','N','V','Gr','A','Hk','D'));s.L,s.H,s.N,s.V,s.Gr,s.A,s.Hk,s.D=L,H,N,V,Gr,A,Hk,D;s.NB=NB=tokens//SEG+1;s.z=sizes
        s.M=[b.mixer for b in s.m.layers if b.block_type=='linear_attention'];s.T=[b.mixer for b in s.m.layers if b.block_type=='full_attention'];assert len(s.M)==L and len(s.T)==A and all(m.time_step_limit[0]==0 and math.isinf(m.time_step_limit[1]) for m in s.M);s.rep=s.T[0].num_key_value_groups
        z=lambda *a,t=U8:torch.zeros(a,dtype=t,device=dev);h16,f32=torch.float16,torch.float32;n=L*R*H;k=A*R*Hk*NB;gr=lambda w:round(V/32) if w==2 else 1
        s.sb={w:z(n,N,V*w//8) for w in SW};s.sr={w:z(n,N,gr(w),t=h16) for w in SW};s.sc=z(n,V,t=h16);s.qu,s.qus,s.qd=z(n,8,V),z(n,8,t=f32),z(n,8,t=f32);s.qb,s.qbs=z(L*R*Gr,8,N),z(L*R*Gr,8,t=f32)
        s.nu,s.nus,s.nd,s.nb,s.nbs=z(n,V),z(n,t=f32),z(n,t=f32),z(L*R*Gr,N),z(L*R*Gr,t=f32)                                                          # the write in hand, scratch of one step
        s.kb=[{w:z(k,SEG,D*w//8) for w in KW} for _ in 'KV'];s.ks=[z(k,1,D,2,t=h16),z(k,SEG,1,2,t=h16)];s.ring=[z(A*R*Hk,SEG,D,t=dt) for _ in 'KV'];s.nv=z(A,R,Hk,D,t=dt);s.conv=[z(R,m.conv_dim,m.conv_kernel_size-1,t=dt) for m in s.M];s.sg=torch.ones(A,2,R,D,device=dev);s.Had=had(D).to(dev)
        s.n=np.zeros(R,np.int64);s.pend=np.zeros(R,np.int64);s.on=np.zeros(R,bool);s.sw=np.full((L,R,H),8);s.tw=s.sw.copy();s.kw=np.full((A,2,R,Hk),4)
        by=lambda *t:sum(x[0].numel()*x.element_size() for x in t);s.bs={w:by(s.sb[w],s.sr[w],s.sc,s.qu,s.qus,s.qd)+by(s.qb,s.qbs)*Gr/H for w in SW};s.bk={w:tuple(by(s.kb[r][w],s.ks[r]) for r in(0,1)) for w in KW};s.win=2*A*Hk*SEG*D*2
        assert all(abs(s.bs[w]-g['sb'][w])<1e-6 for w in SW) and s.bk==g['kb'] and s.win==g['win'],('ledger',s.bs,g['sb'],s.bk,g['kb'])
        if comp: torch._dynamo.config.automatic_dynamic_shapes=False;torch._dynamo.config.suppress_errors=True      # a function that does not compile runs plain (a warning in the log): slower, not wrong
        w_=lambda f,W:{w:torch.compile(own(f,w)) if comp else own(f,w) for w in W};s.fold_,s.enc_,s.read_=w_(fold,SW),w_(encode,SW),w_(read,SW);s.score_,s.mix_=w_(score,KW),w_(mix,KW);s.lists(True,True)
    def up(s,a): return torch.from_numpy(np.ascontiguousarray(a)).to(s.dev,non_blocking=True)
    def lists(s,st,kv):
        """places of the heads by width, uploaded once, until a width, a row or a number of blocks changes"""
        R,H,Hk,NB=s.R,s.H,s.Hk,s.NB
        if st:
            X=[];k=[]
            for l in range(s.L):
                for w in SW: p=pieces(np.flatnonzero((s.sw[l]==w)&s.on[:,None]),s.z[0]);X.append(p);k+=[(l,w)]*len(p)
            t=s.up(np.concatenate(X));s.rl=[[] for _ in range(s.L)]
            for (l,w),i in zip(k,t): s.rl[l].append((w,i,i+l*R*H))
        if kv:
            nb=(s.n//SEG)*s.on;s.top=int(nb.max())+1;X=[];k=[];s.vq={}
            for a in range(s.A):
                for r in(0,1):
                    for w in KW:
                        u=np.flatnonzero(s.kw[a,r]==w);c=nb[u//Hk];e=np.repeat(u,c);b=np.arange(len(e))-np.repeat(np.cumsum(c)-c,c);p=pieces(e*NB+b,s.z[2]);X.append(p);k+=[(a,r,w)]*len(p)
            t=s.up(np.concatenate(X));s.kl=[([],[]) for _ in range(s.A)]
            for (a,r,w),i in zip(k,t): s.kl[a][r].append((w,i//NB,i%NB,i+a*R*Hk*NB))
            for w in KW: s.vq[w]=s.up(np.flatnonzero((s.kw[:,1]==w)&(nb>0)[:,None]))
    def ledger(s,r): return sum(int((s.sw[:,r]==w).sum())*s.bs[w] for w in SW)+s.win+int(s.n[r])//SEG*sum(int((s.kw[:,q,r]==w).sum())*s.bk[w][q] for w in KW for q in(0,1))
    def rot(s,x,r,q): return (x.float()*s.sg[:,r].reshape(-1,1,s.D)[q//s.Hk])@s.Had                   # x [units, t, D], q = unit numbers (att layer, row, head)
    # ------------------------------------------------ a row comes, a row goes
    def admit(s,r,prompt,group,plan):
        """-> logits after the prompt"""
        g=s.g;P=len(prompt);assert not s.on[r] and P//SEG<s.NB and len(plan['state'])==s.L*s.H and len(plan['kv'])==2*s.A*s.Hk;o=s.m(input_ids=torch.tensor([prompt],device=s.dev),use_cache=True);c=o.cache;lg=s.head(o.last_hidden_state[:,-1])[0].float()
        for l,h,w in plan['state']: s.sw[l,r,h]=w
        s.tw[:,r]=s.sw[:,r];s.n[r]=P;s.pend[r]=0;s.on[r]=True;X=torch.stack([c.get_recurrent_state(m.layer_idx,state_idx=0)[0].float().transpose(-1,-2) for m in s.M]).flatten(0,1)
        for l,m in enumerate(s.M): s.conv[l][r]=c.get_conv_state(m.layer_idx,state_idx=0)[0][:,-(m.conv_kernel_size-1):]
        for w in SW:
            for j in pieces(np.flatnonzero(s.sw[:,r]==w),s.z[1]): s.put(w,s.up((j//s.H*s.R+r)*s.H+j%s.H),X[s.up(j)])
        s.kw[:,:,r]=4
        for a,m in enumerate(s.T):
            y=c.layers[m.layer_idx];q=s.up((a*s.R+r)*s.Hk+np.arange(s.Hk));nb=P//SEG
            for k,x in enumerate((y.keys[0],y.values[0])):
                s.sg[a,k,r]=sign(group,a,'KV'[k],s.D).to(s.dev);j=torch.arange(max(0,P-(P%SEG if k==0 else SEG)),P,device=s.dev);s.ring[k][q[:,None],j%SEG]=x[:,j]
                if nb: t=s.rot(x[:,:nb*SEG],k,q).unflatten(1,(nb,SEG)).flatten(0,1);p=(q[:,None]*s.NB+torch.arange(nb,device=s.dev)).flatten();s.kb[k][4][p],s.ks[k][p]=kcode(t,4,k-2)
        s.lower([(a,k,r,h,w) for a,k,h,w in plan['kv']]);s.lists(True,True);return lg
    def leave(s,r): s.on[r]=False;s.n[r]=0;s.pend[r]=0;s.lists(True,True)
    def put(s,w,i,X): b,rs,cs=s.enc_[w](X);s.sb[w][i]=b;s.sr[w][i]=rs;s.sc[i]=cs
    def lower(s,U):
        """KV units (att layer, role, row, head, width) down, level by level, from what is stored"""
        t=s.kw.copy()
        for a,k,r,h,w in U: assert w<=t[a,k,r,h];t[a,k,r,h]=w
        for w in(3,2):
            for k in(0,1):
                q=np.flatnonzero((s.kw[:,k]==w+1)&(t[:,k]<=w));c=s.n[q//s.Hk%s.R]//SEG;e=np.repeat(q,c);p=e*s.NB+np.arange(len(e))-np.repeat(np.cumsum(c)-c,c)
                for i in range(0,len(p),2048): j=s.up(p[i:i+2048]);s.kb[k][w][j],s.ks[k][j]=kcode(middle(kval(s.kb[k][w+1][j],s.ks[k][j],w+1),w,k-2),w,k-2)
            s.kw[(s.kw==w+1)&(t<=w)]=w
    def events(s,E):
        """E [(row, 's' | 'k', .., width)] before a token is read: a KV unit at once, a state head at its next fold"""
        k=[]
        for r,c,*u in E:
            if c=='s': s.tw[u[0],r,u[1]]=u[2]
            else: k.append((u[0],u[1],r,u[2],u[3]))
        if k: s.lower(k);s.lists(False,True)
    # ------------------------------------------------ one token for all rows
    def scan(s,l,m,x,B,C,dt):
        R,H,N,V,Gr=s.R,s.H,s.N,s.V,s.Gr;e=H//Gr;x=x.view(R,H,V).float();B,C=B.view(R,Gr,N).float(),C.view(R,Gr,N).float();d=torch.nn.functional.softplus(dt.float()+m.dt_bias.float());la=-d*torch.exp(m.A_log.float());u=d[...,None]*x
        i,j=slice(l*R*H,(l+1)*R*H),slice(l*R*Gr,(l+1)*R*Gr);k=s.mask;ld=s.qd[i].view(R,H,8)*k;t=ld.sum(-1);a=(C.repeat_interleave(e,1)*(t+la).exp()[...,None]).view(R*H,N);y=torch.zeros(R*H,V,device=s.dev)
        for w,q,p in s.rl[l]: y[q]=s.read_[w](s.sb[w],s.sr[w],s.sc,p,a[q])                             # the stored matrix
        cb=(dec8(s.qb[j],s.qbs[j]).view(R,Gr,8,N)@C[...,None])[...,0].repeat_interleave(e,1);f=(t[...,None]-ld.cumsum(-1)+la[...,None]).exp()*k*cb
        y=y.view(R,H,V)+(f[:,:,None]@dec8(s.qu[i],s.qus[i]).view(R,H,8,V))[:,:,0]+(C*B).sum(-1).repeat_interleave(e,1)[...,None]*u          # writes that wait, the present one exact
        s.nu[i],s.nus[i]=enc8(u.reshape(R*H,V));s.nb[j],s.nbs[j]=enc8(B.reshape(R*Gr,N));s.nd[i]=la.reshape(-1);return (y+x*m.D.float()[:,None]).to(dt.dtype).view(R,-1)
    def queue(s):
        """after the last layer: the write goes into its slot, or, as the ninth, the row's heads fold and take their new widths"""
        w=np.flatnonzero(s.on&(s.pend<8));f=np.flatnonzero(s.on&(s.pend==8));L,R,H,Gr=s.L,s.R,s.H,s.Gr
        if len(w):
            i,j=s.up(w),s.up(s.pend[w])
            for a,b,h in((s.qu,s.nu,H),(s.qus,s.nus,H),(s.qd,s.nd,H),(s.qb,s.nb,Gr),(s.qbs,s.nbs,Gr)): b=b.view(L,R,h,*b.shape[1:]);a.view(L,R,h,8,*b.shape[3:]).transpose(0,1).transpose(2,3)[i,:,j]=b[:,i].transpose(0,1)
        if len(f):
            o,t=s.sw[:,f],s.tw[:,f]
            for a in SW:
                for b in SW:
                    l,r,h=np.nonzero((o==a)&(t==b))
                    for q in pieces((l*R+f[r])*H+h,s.z[1]):
                        q=s.up(q);v=q//(H//Gr);c=lambda x,y,i:torch.cat([x[i],y[i][:,None]],1);X=s.fold_[a](s.sb[a],s.sr[a],s.sc,q,dec8(c(s.qu,s.nu,q),c(s.qus,s.nus,q)),dec8(c(s.qb,s.nb,v),c(s.qbs,s.nbs,v)),c(s.qd,s.nd,q).exp());s.put(b,q,X)
            s.sw[:,f]=t
        s.pend[w]+=1;s.pend[f]=0;return len(f)>0 and bool((o!=t).any())
    def attend(s,a,m,x):
        R,Hk,D,e=s.R,s.Hk,s.D,s.rep;q=m.q_proj(x).view(R,Hk,e,D).float();k,v=m.k_proj(x).view(R,Hk,D),m.v_proj(x).view(R,Hk,D);n=s.nt;ar=s.ar;K,V=(z.view(s.A,R,Hk,SEG,D)[a] for z in s.ring);K[ar,:,n%SEG]=k;s.nv[a]=v;pos=torch.arange(SEG,device=s.dev);sg=s.sg[a]
        qk=((q*sg[0][:,None,None])@s.Had).view(R*Hk,e,D);S=torch.full((R*Hk,s.top,e,SEG),-torch.inf,device=s.dev)
        for w,u,b,p in s.kl[a][0]: S[u,b]=s.score_[w](s.kb[0][w],s.ks[0],p,qk[u])*m.scaling
        S.view(R,Hk,s.top,e,SEG)[ar,:,n//SEG]=(q@K.float().transpose(-1,-2)*m.scaling).masked_fill(pos>(n%SEG)[:,None,None,None],-torch.inf)
        W=S.transpose(1,2).reshape(R*Hk,e,-1).softmax(-1).view(R,Hk,e,-1);Wc=(W*(torch.arange(s.top*SEG,device=s.dev)<(n-SEG)[:,None])[:,None,None]).view(R*Hk,e,s.top,SEG).transpose(1,2);O=torch.zeros(R*Hk,s.top,e,D,device=s.dev)
        for w,u,b,p in s.kl[a][1]: O[u,b]=s.mix_[w](s.kb[1][w],s.ks[1],p,Wc[u,b])
        o=(O.sum(1)@s.Had.T).view(R,Hk,e,D)*sg[1][:,None,None];p=n[:,None]-1-(n[:,None]-1-pos)%SEG;f=lambda p:W.gather(-1,p.clamp_min(0)[:,None,None].expand(-1,Hk,e,-1))
        return m.o_proj((o+(f(p)*(p>=0)[:,None,None])@V.float()+f(n[:,None])*v.float()[:,:,None]).to(x.dtype).view(R,-1))
    def cache(s):
        """after the last layer: the V that leaves the window is coded, a full window of K is coded, the new V goes in"""
        NB,Hk=s.NB,s.Hk
        for w,q in s.vq.items():
            if len(q): n=s.nt[q//Hk%s.R];p=q*NB+(n-SEG)//SEG;b,c=kcode(s.rot(s.ring[1][q,n%SEG][:,None],1,q),w,-1);s.kb[1][w][p,n%SEG]=b[:,0];s.ks[1][p,n%SEG]=c[:,0]
        s.ring[1].view(s.A,s.R,Hk,SEG,s.D).permute(1,3,0,2,4)[s.ar,s.nt%SEG]=s.nv.transpose(0,1);f=s.on&((s.n+1)%SEG==0)
        if f.any():
            for w in KW:
                q=np.flatnonzero((s.kw[:,0]==w)&f[:,None])
                if len(q): p=s.up(q*NB+s.n[q//Hk%s.R]//SEG);q=s.up(q);s.kb[0][w][p],s.ks[0][p]=kcode(s.rot(s.ring[0][q],0,q),w,-2)
        s.n[s.on]+=1;return bool(f.any())
    @torch.no_grad()
    def step(s,tok):
        """tok: list of R ids (0 for an empty row) -> logits [R, vocabulary] FP32"""
        R=s.R;s.nt=s.up(s.n);s.ar=torch.arange(R,device=s.dev);s.mask=torch.arange(8,device=s.dev)<s.up(s.pend)[:,None,None];x=s.m.embeddings(torch.tensor(tok,device=s.dev));l=a=0
        for b in s.m.layers:
            h=b.norm(x);m=b.mixer
            if b.block_type=='linear_attention':
                gate,c,dt=m.in_proj(h).split([m.intermediate_size,m.conv_dim,m.num_heads],-1);c=torch.cat([s.conv[l],c[...,None]],-1);s.conv[l]=c[...,1:];c=m.act(((c.float()*m.conv1d.weight[:,0].float()).sum(-1)+m.conv1d.bias.float()).to(h.dtype));y=s.scan(l,m,*c.split([m.intermediate_size,s.Gr*s.N,s.Gr*s.N],-1),dt);y=m.out_proj(m.norm(y,gate).to(h.dtype));l+=1
            elif b.block_type=='full_attention': y=s.attend(a,m,h);a+=1
            else: y=m(h)
            x=x+y
        x=s.head(s.m.norm_f(x)).float();c=s.queue();k=s.cache()
        if c or k: s.lists(c,k)
        return x
def draw(lg,u,samp):
    """one token a row by inverse CDF inside the top-p set, u [R] in [0, 1): a row's draw depends on its own logits and its own seed only"""
    p,i=(lg/samp['temperature']).softmax(-1).sort(-1,descending=True);c=p.double().cumsum(-1);k=((c-p)<samp.get('top_p',1.)).sum(-1).clamp_min(1);z=c.gather(-1,k[:,None]-1);j=torch.minimum((c<=u[:,None]*z).sum(-1),k-1);return i.gather(-1,j[:,None])[:,0].tolist()
@torch.no_grad()
def serve(eng,J,out,text,every=30.):
    assert set(J['samp'])<={'temperature','top_p'},J['samp'];done=set()
    if os.path.exists(out):
        b=open(out,'rb').read()
        for q in b.split(b'\n'):
            try: done.add(json.loads(q)['id'])
            except ValueError: pass
        if b and b[-1:]!=b'\n': open(out,'ab').write(b'\n')      # a line cut by a stop: its text runs again
    wait=[x for x in J['rows'] if x['id'] not in done];print(f'[eng322] {len(done)} texts on file, {len(wait)} to run in {eng.R} rows',flush=True);S=[None]*eng.R;F=open(out,'a');t0=t1=time.time();n=n1=st=0
    def look(r,q): q['bytes']=max(q['bytes'],eng.ledger(r));assert q['bytes']<=q['x'].get('cap',1e30)+1,(q['x']['id'],'memory above the cap',q['bytes'])
    def line(x,g,w,b,e): F.write(json.dumps(dict(id=x['id'],seed=x['seed'],prompt=len(x['prompt_ids']),n=len(g),ended=w=='eos',reason=w,bytes=b,cap=x.get('cap'),events=e,tokens=g,text=text(g)))+'\n');F.flush()
    def end(r):
        """reason to stop after the newest token, or None"""
        q=S[r];g=q['gen'];w='eos' if g[-1] in J['stop'] else 'max' if len(g)>=q['x']['max'] else 'full' if len(g)>=q['x']['plan']['reach'] else None
        if w: line(q['x'],g,w,q['bytes'],q['log']);eng.leave(r);S[r]=None
        return w
    while True:
        for r in range(eng.R):
            while S[r] is None and wait:
                x=wait.pop(0)
                if x['plan']['reach']<1: line(x,[],'full',0,[]);continue      # the prompt alone does not fit at the lowest widths
                lg=eng.admit(r,x['prompt_ids'],x.get('group',x['id']),x['plan']);ev={}
                for e in x['plan']['ev']: ev.setdefault(e[0],[]).append((r,*e[1:]))
                q=S[r]=dict(x=x,ev=ev,log=[],bytes=0,u=torch.rand(x['max'],generator=torch.Generator().manual_seed(int(x['seed'])),dtype=torch.float64).to(eng.dev));q['gen']=draw(lg[None],q['u'][:1],J['samp']);n+=1;look(r,q);end(r)
        L=[r for r in range(eng.R) if S[r]]
        if not L: break
        E=[]
        for r in L:
            q=S[r];t=len(q['gen'])-1;e=q['ev'].get(t)
            if e: E+=e;k=sum(y[1]=='k' for y in e);q['log'].append([t,len(e)-k,k])
        if E: eng.events(E)
        for r in L:
            if (eng.n[r])%SEG==0 or S[r]['ev'].get(len(S[r]['gen'])-1): look(r,S[r])
        lg=eng.step([S[r]['gen'][-1] if S[r] else 0 for r in range(eng.R)]);u=torch.stack([S[r]['u'][len(S[r]['gen'])] if S[r] else lg.new_zeros((),dtype=torch.float64) for r in range(eng.R)]);k=draw(lg,u,J['samp']);st+=1
        for r in L: S[r]['gen'].append(k[r]);n+=1;end(r)
        t=time.time()
        if t-t1>=every or not any(S) and not wait: g=torch.cuda.max_memory_allocated()/2**30 if eng.dev.type=='cuda' else 0;print(f'[eng322] {t-t0:.0f} s, step {st}, {n} tokens, {(n-n1)/(t-t1):.0f} tok/s now, {n/(t-t0):.0f} mean, rows {len(L)}, waiting {len(wait)}, cached tokens a row {eng.n[L].mean():.0f}, ledger MB a row {np.mean([eng.ledger(r) for r in L])/1e6:.1f}, torch peak GB {g:.1f}',flush=True);t1,n1=t,n
    F.close();return n/(time.time()-t0)
def load(path,dev='cuda',dt=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path,dtype=dt,device_map=dev,use_kernels=False,attn_implementation='eager').eval().requires_grad_(False)
def room(rows): return max(len(x['prompt_ids'])+min(x['max'],x['plan']['reach']) for x in rows)
if __name__=='__main__':
    n=sys.argv[1];J=json.load(open(A_+f'E-0191/specs/{n}.json'));from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(J['model']);model=load(J['model']);serve(Engine(model,J['model'],min(J['slots'],len(J['rows'])),room(J['rows']),True),J,A_+f'E-0194/b/{n}.jsonl',lambda g:tk.decode(g,skip_special_tokens=True));print('[eng322] DONE',flush=True)
