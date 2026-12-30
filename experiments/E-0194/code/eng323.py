"""eng323.py SPEC (container aqrl_e187 or kjobhyb.sh) = eng322d.py for Falcon-H1 (model_type falcon_h1: Falcon-H1R-7B, Falcon-H1-Tiny-R): every layer holds a Mamba-2 mixer and an attention on the same normed input, then an MLP. SPEC, plan, events, output file, ledger as in eng322c.py's docstring; codec, queue, fold, KV code are eng322c / eng322d's own functions
MODEL   = transformers' step path with hy322n.py's scan and attention. K is stored after key_multiplier and RoPE (position = tokens before it), V as projected; signs + Hadamard on top. mup vector, ssm / attention / mlp / embedding / lm_head multipliers from the modules; gated norm before or after the gate, or none (Tiny-R); conv bias or none; other biases refused. Every BF16 rounding of the reference is made with bits (E.bf), since inductor drops it
STEP    a layer = compiled lay_a (norm, in_proj, conv, gates, q k v, RoPE) | Triton read | Triton score | att_mid | Triton mix | compiled lay_b (rest of the scan, gated norm, attention output, sum, MLP) | Triton put
        q, k, v and the two MLP inputs are each ONE product: their weights are joined in one tensor of which the modules keep views (no second copy)
STORE   ONE slot a head and ONE a KV block, as large as the widest code (8 / 4 bit); a narrower code stands packed at its head (eng322d: a full pool a width, 2.9 x the state, 2.25 x the KV). sb[w], sr[w], kb[k][w] are strided views of the slots, so eng322c's code runs on them as it is; a head is read whole before its slot is written.
        The slots are allocated once for prompt + reach tokens: torch's memory a row is that of 8 bit state + 4 bit KV, about 2 x the ledger of cap .5. A paged pool would be needed to have the ledger itself as the limit
        fold pieces are smaller than eng322d's (a head holds 3.2 x the values)
PROMPT  transformers forward with SDPA (the same function as eager; eager holds a [heads, P, P] FP32 table, 2.7 GB at 7,476 tokens)
Kernels have plain torch twins (eng322d.read_ref, score_ref, mix_ref, put_ref on the views). Tests: eng323t.py. LAST LINE '[eng323] DONE'"""
import json,math,os,sys,types,numpy as np,torch
from torch.nn.functional import linear,silu
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E,eng322d as D
from eng322c import A_,SW,KW,SEG,U8,F8,sign,had,room
from eng322d import rnd,pre,post,dec8
if D.triton is not None:
    import triton,triton.language as tl
    from eng322d import _codes,_val
    @triton.jit
    def _acc(B,SR,p,a,rows,v,N:tl.constexpr,V:tl.constexpr,WD:tl.constexpr,G:tl.constexpr,GM:tl.constexpr):
        c=_codes(B,(p*(N*V)+rows*(V*WD//8))[:,None],v,V,WD)
        if WD==2: c=c*2-3
        else: c=c-((1<<(WD-1))-1)
        r=tl.load(SR+(p*(N*GM)+rows*G)[:,None]+(v//(V//G))[None,:]).to(tl.float32)
        return tl.sum(r*a[:,None]*c.to(tl.float32),axis=0)
    @triton.jit
    def _read(W,A,SB,SR,SC,Y,base,N:tl.constexpr,V:tl.constexpr,G2:tl.constexpr):
        """eng322d._read on slots of N V bytes and N G2 row scales"""
        h=tl.program_id(0);w=tl.load(W+h).to(tl.int32);p=h.to(tl.int64)+base
        rows=tl.arange(0,N);a=tl.load(A+h*N+rows)
        for vb in range(V//16):
            v=vb*16+tl.arange(0,16);y=tl.zeros([16],tl.float32)
            if w==8: y=_acc(SB,SR,p,a,rows,v,N,V,8,1,G2)
            if w==6: y=_acc(SB,SR,p,a,rows,v,N,V,6,1,G2)
            if w==4: y=_acc(SB,SR,p,a,rows,v,N,V,4,1,G2)
            if w==3: y=_acc(SB,SR,p,a,rows,v,N,V,3,1,G2)
            if w==2: y=_acc(SB,SR,p,a,rows,v,N,V,2,G2,G2)
            tl.store(Y+h*V+v,y*tl.load(SC+p*V+v).to(tl.float32))
    @triton.jit
    def _kc(KB,p,j,d,w,D_:tl.constexpr,SEG_:tl.constexpr):
        """codes [128, 32] of tokens j, channels d of the block in slot p (128 D / 2 bytes)"""
        o=p*(SEG_*D_//2);c=tl.zeros([SEG_,32],tl.int32)
        if w==4: c=_codes(KB,(o+j*(D_//2))[:,None],d,D_,4)
        if w==3: c=_codes(KB,(o+j*(D_*3//8))[:,None],d,D_,3)
        if w==2: c=_codes(KB,(o+j*(D_//4))[:,None],d,D_,2)
        return c
    @triton.jit
    def _score(Q,KB,ST,NBR,WU,S,base,scaling,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D_:tl.constexpr,SEG_:tl.constexpr):
        """eng322d._score on slots"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];out=S+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:]
        acc=tl.zeros([Q2,SEG_],tl.float32)
        if b<tl.load(NBR+u//HK):
            w=tl.load(WU+u).to(tl.int32);p=base+u.to(tl.int64)*NB+b
            for db in range(D_//32):
                d=db*32+tl.arange(0,32);lo=tl.load(ST+p*(D_*2)+d*2).to(tl.float32);step=tl.load(ST+p*(D_*2)+d*2+1).to(tl.float32)
                k=_val(tl.trans(_kc(KB,p,j,d,w,D_,SEG_)),step[:,None],lo[:,None])
                q=tl.load(Q+(u*Q_+e)[:,None]*D_+d[None,:],mask=m,other=0.)
                acc+=tl.dot(q,k,input_precision='ieee')
            tl.store(out,acc*scaling,mask=m)
        else:
            tl.store(out,acc+float('-inf'),mask=m)
    @triton.jit
    def _mix(A,KB,ST,NBR,WU,O,base,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D_:tl.constexpr,SEG_:tl.constexpr):
        """eng322d._mix on slots"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];has=b<tl.load(NBR+u//HK)
        w=tl.load(WU+u).to(tl.int32);p=base+u.to(tl.int64)*NB+b
        a=tl.zeros([Q2,SEG_],tl.float32);lo=tl.zeros([SEG_],tl.float32);step=tl.zeros([SEG_],tl.float32)
        if has:
            a=tl.load(A+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:],mask=m,other=0.)
            lo=tl.load(ST+p*(SEG_*2)+j*2).to(tl.float32);step=tl.load(ST+p*(SEG_*2)+j*2+1).to(tl.float32)
        for db in range(D_//32):
            d=db*32+tl.arange(0,32);acc=tl.zeros([Q2,32],tl.float32)
            if has: acc=tl.dot(a,_val(_kc(KB,p,j,d,w,D_,SEG_),step[:,None],lo[:,None]),input_precision='ieee')
            tl.store(O+i.to(tl.int64)*(Q_*D_)+e[:,None]*D_+d[None,:],acc,mask=m)
def slots(n,N,V,gm,kd,k,dev):
    """state slots, row scales, KV slots of K and V, with their views by width"""
    h16=torch.float16;S=torch.zeros(n,N*V,dtype=U8,device=dev);R=torch.zeros(n,N*gm,dtype=h16,device=dev);K=[torch.zeros(k,SEG*kd//2,dtype=U8,device=dev) for _ in 'KV'];gr=lambda w:gm if w==2 else 1
    return S,R,K,{w:S.as_strided((n,N,V*w//8),(N*V,V*w//8,1)) for w in SW},{w:R.as_strided((n,N,gr(w)),(N*gm,gr(w),1)) for w in SW},[{w:x.as_strided((k,SEG,kd*w//8),(SEG*kd//2,kd*w//8,1)) for w in KW} for x in K]
def join(*mods):
    """weights of linear maps of one input in one tensor; the modules keep views of it"""
    b=getattr(mods[0],'joined',None)
    if b is None:
        w=[m.weight.data for m in mods];b=torch.cat(w);o=0
        for m,x in zip(mods,w): m.weight.data=b[o:o+x.shape[0]];o+=x.shape[0]
        mods[0].joined=b
    assert mods[0].weight.data_ptr()==b.data_ptr();return b
class Engine(D.Engine):
    def __init__(s,model,cfgdir,R,tokens,comp,sizes=(1024,256,1024),kern=None):
        """R rows, at most `tokens` cached tokens a row; sizes[1] = the small fold piece; comp True | False | 'check', kern as in eng322d.Engine"""
        c=model.config;assert c.model_type=='falcon_h1',c.model_type
        s.g=g=E.sol322.geo(cfgdir);s.R,s.m=R,model.model;s.head=model.lm_head;s.dev=dev=s.head.weight.device;s.dt=dt=s.head.weight.dtype;L,H,N,V,Gr,A,Hk,Dk=(g[k] for k in('L','H','N','V','Gr','A','Hk','D'));s.L,s.H,s.N,s.V,s.Gr,s.A,s.Hk,s.D=L,H,N,V,Gr,A,Hk,Dk;s.NB=NB=tokens//SEG+1;s.z=sizes
        B=s.m.layers;s.M=[b.mamba for b in B];s.T=[b.self_attn for b in B];F=[b.feed_forward for b in B];m0,a0,b0,f0=s.M[0],s.T[0],B[0],F[0];assert len(B)==L==A and all(m.time_step_limit[0]==0 and math.isinf(m.time_step_limit[1]) for m in s.M);s.rep=Q=a0.num_key_value_groups
        for b in B: assert all(x.bias is None for x in b.modules() if isinstance(x,torch.nn.Linear)),'a linear map with a bias'
        I,cd=m0.intermediate_size,m0.conv_dim;assert I==H*V and cd==I+2*Gr*N
        z=lambda *a,t=U8:torch.zeros(a,dtype=t,device=dev);h16,f32=torch.float16,torch.float32;n=L*R*H;k=A*R*Hk*NB;s.G2=gm=round(V/32)
        s.S_,s.R_,s.K_,s.sb,s.sr,s.kb=slots(n,N,V,gm,Dk,k,dev);s.sc=z(n,V,t=h16);s.qu,s.qus,s.qd=z(n,8,V),z(n,8,t=f32),z(n,8,t=f32);s.qb,s.qbs=z(L*R*Gr,8,N),z(L*R*Gr,8,t=f32)
        s.nu,s.nus,s.nd,s.nb,s.nbs=z(n,V),z(n,t=f32),z(n,t=f32),z(L*R*Gr,N),z(L*R*Gr,t=f32);s.ks=[z(k,1,Dk,2,t=h16),z(k,SEG,1,2,t=h16)];s.ring=[z(A*R*Hk,SEG,Dk,t=dt) for _ in 'KV'];s.nv=z(A,R,Hk,Dk,t=dt)
        s.conv=[z(R,cd,m.conv_kernel_size-1,t=m.conv1d.weight.dtype) for m in s.M];s.sg=torch.ones(A,2,R,Dk,device=dev);s.Had=had(Dk).to(dev)
        s.n=np.zeros(R,np.int64);s.pend=np.zeros(R,np.int64);s.on=np.zeros(R,bool);s.sw=np.full((L,R,H),8);s.tw=s.sw.copy();s.kw=np.full((A,2,R,Hk),4)
        by=lambda *t:sum(x[0].numel()*x.element_size() for x in t);s.bs={w:by(s.sb[w],s.sr[w],s.sc,s.qu,s.qus,s.qd)+by(s.qb,s.qbs)*Gr/H for w in SW};s.bk={w:tuple(by(s.kb[r][w],s.ks[r]) for r in(0,1)) for w in KW};s.win=2*A*Hk*SEG*Dk*2
        assert all(abs(s.bs[w]-g['sb'][w])<1e-6 for w in SW) and s.bk==g['kb'] and s.win==g['win'],('ledger',s.bs,g['sb'],s.bk,g['kb'])
        s.kern=dev.type=='cuda' if kern is None else kern;s.check=comp=='check';s.diff={}
        if s.kern: assert D.triton is not None and N&(N-1)==0 and V%32==0 and Dk%32==0
        if comp: torch._dynamo.config.automatic_dynamic_shapes=False;torch._dynamo.config.suppress_errors=not s.check
        small=sizes[1];s.zf=(small,small*min(6,max(1,math.ceil(R*L*H/18/small))));s.lut=lut=torch.arange(256,dtype=U8,device=dev).view(F8).float();s.ar=torch.arange(R,device=dev);s.pos=torch.arange(8,device=dev)
        s.Sbuf=torch.zeros(R*Hk,NB,Q,SEG,device=dev);s.Obuf=torch.zeros(R*Hk,NB,Q,Dk,device=dev);s.Ybuf=torch.zeros(R*H,V,device=dev)
        s.rowb=sum(x.numel()*x.element_size() for x in(s.S_,s.R_,*s.K_,s.sc,s.qu,s.qus,s.qd,s.qb,s.qbs,s.nu,s.nus,s.nd,s.nb,s.nbs,*s.ks,*s.ring,s.nv,*s.conv,s.Sbuf,s.Obuf))/R      # memory a row really takes
        with torch.no_grad(): s.cs,s.sn=(x[0].float() for x in s.m.rotary_emb(torch.empty(0,dtype=dt,device=dev),torch.arange(NB*SEG,device=dev)[None]))
        # ---- the glue
        eps=m0.layer_norm_epsilon;assert b0.input_layernorm.variance_epsilon==b0.pre_ff_layernorm.variance_epsilon==s.m.final_layernorm.variance_epsilon==eps
        act,mact=m0.act,f0.act_fn;gated=bool(m0.mamba_rms_norm);first=gated and m0.norm.norm_before_gate;ng=m0.n_groups;geps=m0.norm.variance_epsilon if gated else 0.;km,aim,aom,sim,som,gmul,dmul=a0.key_multiplier,b0.attention_in_multiplier,b0.attn_out_multiplier,m0.ssm_in_multiplier,b0.ssm_out_multiplier,f0.gate_multiplier,f0.down_multiplier;em,lm=s.m.embedding_multiplier,s.m.lm_head_multiplier;sc_=a0.scaling
        tp=torch.promote_types(dt,m0.mup_vector.dtype);tc=m0.conv1d.weight.dtype                # type of the projected inputs; of the convolution
        mul=lambda x,k:x if k==1 else rnd(x.float()*k,x.dtype).to(x.dtype)
        def rms(x,w): h=x.float();h=rnd(h*torch.rsqrt(h.pow(2).mean(-1,keepdim=True)+eps),x.dtype);return rnd(w.float()*h,x.dtype).to(x.dtype)
        def rope(x,c,s_): p,q=x.chunk(2,-1);c,s_=c[:,None],s_[:,None];return rnd(rnd(x*c,dt)+rnd(torch.cat([-q,p],-1)*s_,dt),dt)
        def lay_a(x,nw,Wi,mup,cw,cb,dtb,Alog,qd,Wq,sg,Had,conv,mask,cs,sn):
            h=rms(x,nw);gate,c,dl=rnd(linear(mul(h,sim),Wi).float()*mup,tp).split([I,cd,H],-1);cc=torch.cat([conv,rnd(c,tc).to(tc)[...,None]],-1);y=(cc.float()*cw[:,0].float()).sum(-1)+cb.float();c=rnd(act(rnd(y,tc)),tc);x_,B,C=c.split([I,Gr*N,Gr*N],-1)
            q,k,v=linear(mul(h,aim),Wq).split([Hk*Q*Dk,Hk*Dk,Hk*Dk],-1);q=rope(q.reshape(R,Hk*Q,Dk).float(),cs,sn).view(R,Hk,Q,Dk);k=rope(rnd(k.reshape(R,Hk,Dk).float()*km,dt),cs,sn).to(dt)
            return (gate,cc[...,1:].clone(),q,k,v.reshape(R,Hk,Dk),((q*sg[0][:,None,None])@Had).view(R*Hk,Q,Dk),*pre(x_,B,C,dl,dtb,Alog,qd,mask,H,Gr,N,V))
        def att_mid(S,q,K,n):
            """eng322d's: the ring block's scores go in, the softmax over all places"""
            d=q.device;pos=torch.arange(SEG,device=d);Sr=(q@K.float().transpose(-1,-2)*sc_).masked_fill(pos>(n%SEG)[:,None,None,None],-torch.inf);here=torch.arange(NB,device=d)==(n//SEG)[:,None]
            S=torch.where(here[:,None,:,None,None],Sr[:,:,None],S.view(R,Hk,NB,Q,SEG));W=S.transpose(2,3).reshape(R,Hk,Q,NB*SEG).softmax(-1)
            Wc=(W*(torch.arange(NB*SEG,device=d)<(n-SEG)[:,None])[:,None,None]).view(R*Hk,Q,NB,SEG).transpose(1,2).contiguous();return W,Wc
        def lay_b(res,D_,gw,Wo,qu,qus,qb,qbs,sg,Had,Wao,nf,Wf,Wd,V_,y,u,la,t,ld,B,C,x,mask,gate,O,W,v,n):
            o,nu,nus,nd,nb,nbs=post(y,u,la,t,ld,B,C,x,D_,qu,qus,qb,qbs,mask,lut,tp);sl=silu(gate)
            if gated:
                h=o if first else o*sl;h=h.view(R,ng,I//ng);h=(h*torch.rsqrt(h.pow(2).mean(-1,keepdim=True)+geps)).view(R,I)*gw.float();h=rnd(h*sl if first else h,tp)
            else: h=rnd(o*rnd(sl,tp),tp)
            m=mul(linear(rnd(h,dt).to(dt),Wo),som)
            pos=torch.arange(SEG,device=res.device);o=(O.sum(1)@Had.T).view(R,Hk,Q,Dk)*sg[1][:,None,None];p=n[:,None]-1-(n[:,None]-1-pos)%SEG;f=lambda p:W.gather(-1,p.clamp_min(0)[:,None,None].expand(-1,Hk,Q,-1))
            a=mul(linear((o+(f(p)*(p>=0)[:,None,None])@V_.float()+f(n[:,None])*v.float()[:,:,None]).to(dt).view(R,-1),Wao),aom)
            x=rnd(res.float()+rnd(m.float()+a.float(),dt),dt).to(dt);h=rms(x,nf);g_,up=linear(h,Wf).float().chunk(2,-1);h=rnd(up*rnd(mact(rnd(g_*gmul,dt)),dt),dt).to(dt);return rnd(x.float()+mul(linear(h,Wd),dmul).float(),dt).to(dt),nu,nus,nd,nb,nbs
        def head(x,nw,W): return rnd(linear(rms(x,nw),W).float()*lm,dt)
        def gather(qu,qus,nu,nus,qb,qbs,nb,nbs,qd,nd,i,v):
            c=lambda x,y,i:torch.cat([x[i],y[i][:,None]],1);return dec8(c(qu,nu,i),c(qus,nus,i),lut),dec8(c(qb,nb,v),c(qbs,nbs,v),lut),c(qd,nd,i).exp()
        def fn(name,f):
            if not comp: return f
            h=types.FunctionType(f.__code__.replace(co_name=name),f.__globals__,name,f.__defaults__,f.__closure__);c=torch.compile(h,fullgraph=s.check)
            if not s.check: return c
            def both(*a): x=c(*a);s.note(name,x,f(*a));return x
            return both
        s.f={f.__name__:fn(f.__name__,f) for f in(lay_a,att_mid,lay_b,head,gather)};s.embed=lambda i:mul(s.m.embed_tokens(i),em);s.mul_lm=lambda x:rnd(x.float()*lm,dt)
        s.fold_={w:fn(f'fold{w}',E.own(E.fold,w)) for w in SW};s.enc_={w:fn(f'encode{w}',E.own(E.encode,w)) for w in SW}
        d=lambda x:x.data;s.blocks=[]
        for l,b in enumerate(B):
            m,a,f=b.mamba,b.self_attn,b.feed_forward;i=slice(l*R*H,(l+1)*R*H);j=slice(l*R*Gr,(l+1)*R*Gr);K,V_=(x.view(A,R,Hk,SEG,Dk)[l] for x in s.ring);cb=d(m.conv1d.bias) if m.conv1d.bias is not None else torch.zeros(cd,dtype=tc,device=dev)
            s.blocks.append(((d(b.input_layernorm.weight),d(m.in_proj.weight),m.mup_vector.view(-1).float(),d(m.conv1d.weight),cb,d(m.dt_bias),d(m.A_log),s.qd[i],join(a.q_proj,a.k_proj,a.v_proj),s.sg[l],s.Had),K,
                (d(m.D),d(m.norm.weight) if gated else None,d(m.out_proj.weight),s.qu[i],s.qus[i],s.qb[j],s.qbs[j],s.sg[l],s.Had,d(a.o_proj.weight),d(b.pre_ff_layernorm.weight),join(f.gate_proj,f.up_proj),d(f.down_proj.weight),V_)))
        s.ready=True;s.rl=[[] for _ in range(L)];s.kl=[([],[]) for _ in range(A)];s.lists(True,True)
    def admit(s,r,prompt,group,plan):
        """eng322c.admit for a layer that holds both -> logits after the prompt"""
        P=len(prompt);assert not s.on[r] and P//SEG<s.NB and len(plan['state'])==s.L*s.H and len(plan['kv'])==2*s.A*s.Hk;o=s.m(input_ids=torch.tensor([prompt],device=s.dev),use_cache=True);c=o.cache;lg=s.mul_lm(s.head(o.last_hidden_state[:,-1])[0])
        for l,h,w in plan['state']: s.sw[l,r,h]=w
        s.tw[:,r]=s.sw[:,r];s.n[r]=P;s.pend[r]=0;s.on[r]=True
        for l,m in enumerate(s.M): s.conv[l][r]=c.get_conv_state(m.layer_idx,state_idx=0)[0][:,-(m.conv_kernel_size-1):]
        S=[c.get_recurrent_state(m.layer_idx,state_idx=0)[0] for m in s.M]
        for w in SW:
            for j in E.pieces(np.flatnonzero(s.sw[:,r]==w),s.z[1]): s.put(w,s.up((j//s.H*s.R+r)*s.H+j%s.H),torch.stack([S[i//s.H][i%s.H] for i in j]).float().transpose(-1,-2).contiguous())
        s.kw[:,:,r]=4;nb=P//SEG
        for a,m in enumerate(s.T):
            y=c.layers[m.layer_idx];q=s.up((a*s.R+r)*s.Hk+np.arange(s.Hk))
            for k,x in enumerate((y.keys[0],y.values[0])):
                s.sg[a,k,r]=sign(group,a,'KV'[k],s.D).to(s.dev);j=torch.arange(max(0,P-(P%SEG if k==0 else SEG)),P,device=s.dev);s.ring[k][q[:,None],j%SEG]=x[:,j]
                if nb: t=s.rot(x[:,:nb*SEG],k,q).unflatten(1,(nb,SEG)).flatten(0,1);p=(q[:,None]*s.NB+torch.arange(nb,device=s.dev)).flatten();s.putkv(k,p,t)
        s.lower([(a,k,r,h,w) for a,k,h,w in plan['kv']]);s.lists(True,True);return lg
    def putkv(s,k,p,t): s.kb[k][4][p],s.ks[k][p]=E.kcode(t,4,k-2)
    def read(s,l,a):
        w=s.wm[l];base=l*s.R*s.H
        if not s.kern: return D.read_ref(s.sb,s.sr,s.sc,w,a,base)
        y=s.Ybuf;_read[(s.R*s.H,)](w,a.contiguous(),s.S_,s.R_,s.sc,y,base,N=s.N,V=s.V,G2=s.G2)
        if s.check: s.note('kernel read',y,D.read_ref(s.sb,s.sr,s.sc,w,a,base))
        return y
    def kv(s,role,a,x):
        """role 0: scores of the queries x in every stored K block; role 1: the weights x times every stored V block"""
        R,Hk,NB,Q=s.R,s.Hk,s.NB,s.rep;out=(s.Sbuf,s.Obuf)[role];base=a*R*Hk*NB;wu=s.wu[a,role];sc=s.T[a].scaling
        ref=lambda o:D.score_ref(x,s.kb[0],s.ks[0],s.nbr,wu,o,base,sc,NB,Hk) if role==0 else D.mix_ref(x,s.kb[1],s.ks[1],s.nbr,wu,o,base,NB,Hk)
        if not s.kern: ref(out);return out
        x=x.contiguous();k=dict(NB=NB,HK=Hk,Q_=Q,Q2=1<<(Q-1).bit_length(),D_=s.D,SEG_=SEG)
        if role==0: _score[(R*Hk*NB,)](x,s.K_[0],s.ks[0],s.nbr,wu,out,base,sc,**k)
        else: _mix[(R*Hk*NB,)](x,s.K_[1],s.ks[1],s.nbr,wu,out,base,**k)
        if s.check: o=torch.empty_like(out);ref(o);s.note('kernel score' if role==0 else 'kernel mix',out,o)
        return out
    def step(s,tok):
        """tok: list of R ids (0 for an empty row) -> logits [R, vocabulary] FP32"""
        s.nt=s.up(s.n);s.begin();F=s.f;x=s.embed(s.up(np.asarray(tok,np.int64)));npos=s.nt%SEG;cs,sn=s.cs[s.nt],s.sn[s.nt]
        for l,(p,K,q) in enumerate(s.blocks):
            gate,s.conv[l],qr,k,v,qk,a,*z=F['lay_a'](x,*p,s.conv[l],s.mask,cs,sn);y=s.read(l,a);K[s.ar,:,npos]=k;s.nv[l]=v
            W,Wc=F['att_mid'](s.kv(0,l,qk),qr,K,s.nt);O=s.kv(1,l,Wc);x,*w=F['lay_b'](x,*q,y,*z,s.mask,gate,O,W,v,s.nt);s.put_write(l,w);s.wrote(l,z)
        x=F['head'](x,s.m.final_layernorm.weight.data,s.head.weight.data);c=s.queue();k=s.cache()
        if c or k: s.lists(c,k)
        return x
    def wrote(s,l,z):
        """for eng323t.Exact: z = (u, log decay, .., .., B, C, x) of layer l, exact"""
def load(path,dev='cuda',dt=torch.bfloat16,att='sdpa'):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path,dtype=dt,device_map=dev,use_kernels=False,attn_implementation=att).eval().requires_grad_(False)
if __name__=='__main__':
    n=sys.argv[1];J=json.load(open(A_+f'E-0191/specs/{n}.json'));from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(J['model']);model=load(J['model']);R,T=min(J['slots'],len(J['rows'])),room(J['rows']);e=Engine(model,J['model'],R,T,True);print(f'[eng323] {R} rows of at most {T} cached tokens, {e.rowb/1e6:.0f} MB a row',flush=True)
    D.serve(e,J,A_+f'E-0194/b/{n}.jsonl',lambda g:tk.decode(g,skip_special_tokens=True));print('[eng323] DONE',flush=True)
