"""eng322d.py = eng322c.py with few GPU operations a step (same interface, SPEC, output file, codec arithmetic and ledger; see eng322c.py's docstring for what is computed)
WHAT CHANGED
  state read   ONE Triton launch a recurrent layer over all heads of all widths (_read: a width a head, uint8 map [layer, row, head], 0 = empty row), not one a (width, 1,024 heads)
  KV           ONE score and ONE mix launch an attention layer over all (unit, block) places (_score, _mix); no index lists, only a width a unit and a number of blocks a row
  queue        ONE launch a layer (_put) writes the write in hand into its slot (a ninth write: into s.nu, read by the fold at the end of the step)
  glue         torch.compile'd functions of static shape, the weights passed as tensors, one graph for all layers: mamba_a (norm, in_proj, conv, gates), mamba_b (rest of the scan, FP8 encode, gated norm, out_proj, residual), mlp, head, att_in, att_mid, att_out, gather (fold)
  fold         pieces of TWO sizes, the large one proportional to the rows: the number of pieces does not grow with them
Every Triton kernel has a plain torch function of the same arguments beside it (*_ref), which is what runs on a CPU; eng322dt.py compares the two on the card
FP8 (e4m3fn) is encoded with the bits of the FP32 number and decoded from a table of 256 values, so that the compiled functions hold no FP8 tensor (equal to .to(float8_e4m3fn): eng322dt.py cpu 1, gpu)
BF16 results of the glue are rounded with bits (E.bf), since inductor drops x.to(bf16).float()"""
import json,math,os,sys,time,types,numpy as np,torch
from torch.nn.functional import linear,softplus,silu
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E
from eng322c import A_,SW,KW,SEG,CH,F8,U8,hf,bf,pack,unpack,level,decode,load,room,draw
try:
    import triton,triton.language as tl
except ImportError: triton=None
# ---------------------------------------------------------------- Triton
if triton is not None:
    @triton.jit
    def _codes(B,off,v,V:tl.constexpr,WD:tl.constexpr):
        """codes of width WD: packed rows that start at off [rows, 1], values v [cols] of a row of V -> [rows, cols] int32 (E.pack's layout: a field of k bits holds value v in byte v % m at bit (v // m) k, m = V k / 8)"""
        if WD==8: c=tl.load(B+off+v[None,:]).to(tl.int32)
        if WD==6 or WD==4: c=(tl.load(B+off+(v%(V//2))[None,:]).to(tl.int32)>>((v//(V//2))*4)[None,:])&15
        if WD==6: c=c|(((tl.load(B+off+V//2+(v%(V//4))[None,:]).to(tl.int32)>>((v//(V//4))*2)[None,:])&3)<<4)
        if WD==3 or WD==2: c=(tl.load(B+off+(v%(V//4))[None,:]).to(tl.int32)>>((v//(V//4))*2)[None,:])&3
        if WD==3: c=c|(((tl.load(B+off+V//4+(v%(V//8))[None,:]).to(tl.int32)>>(v//(V//8))[None,:])&1)<<2)
        return c
    @triton.jit
    def _acc(B,SR,p,a,rows,v,N:tl.constexpr,V:tl.constexpr,WD:tl.constexpr,G:tl.constexpr):
        rb:tl.constexpr=V*WD//8
        c=_codes(B,(p*(N*rb)+rows*rb)[:,None],v,V,WD)
        if WD==2: c=c*2-3
        else: c=c-((1<<(WD-1))-1)
        r=tl.load(SR+(p*(N*G)+rows*G)[:,None]+(v//(V//G))[None,:]).to(tl.float32)
        return tl.sum(r*a[:,None]*c.to(tl.float32),axis=0)
    @triton.jit
    def _read(W,A,SB8,SB6,SB4,SB3,SB2,SR8,SR6,SR4,SR3,SR2,SC,Y,base,N:tl.constexpr,V:tl.constexpr,G2:tl.constexpr):
        h=tl.program_id(0);w=tl.load(W+h).to(tl.int32);p=h.to(tl.int64)+base
        rows=tl.arange(0,N);a=tl.load(A+h*N+rows)
        for vb in range(V//16):
            v=vb*16+tl.arange(0,16);y=tl.zeros([16],tl.float32)
            if w==8: y=_acc(SB8,SR8,p,a,rows,v,N,V,8,1)
            if w==6: y=_acc(SB6,SR6,p,a,rows,v,N,V,6,1)
            if w==4: y=_acc(SB4,SR4,p,a,rows,v,N,V,4,1)
            if w==3: y=_acc(SB3,SR3,p,a,rows,v,N,V,3,1)
            if w==2: y=_acc(SB2,SR2,p,a,rows,v,N,V,2,G2)
            tl.store(Y+h*V+v,y*tl.load(SC+p*V+v).to(tl.float32))
    @triton.jit
    def _val(c,step,lo):
        """E.kval: code step + min, rounded to BF16"""
        return (c.to(tl.float32)*step+lo).to(tl.bfloat16).to(tl.float32)
    @triton.jit
    def _score(Q,KB4,KB3,KB2,ST,NBR,WU,S,base,scaling,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D:tl.constexpr,SEG_:tl.constexpr):
        """S [units, NB, queries, 128] = q K^T of every block, -inf where the unit's row holds no block b"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];out=S+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:]
        acc=tl.zeros([Q2,SEG_],tl.float32)
        if b<tl.load(NBR+u//HK):
            w=tl.load(WU+u).to(tl.int32);p=base+u.to(tl.int64)*NB+b
            for db in range(D//32):
                d=db*32+tl.arange(0,32);lo=tl.load(ST+p*(D*2)+d*2).to(tl.float32);step=tl.load(ST+p*(D*2)+d*2+1).to(tl.float32)
                c=tl.zeros([SEG_,32],tl.int32)
                if w==4: c=_codes(KB4,(p*(SEG_*D//2)+j*(D//2))[:,None],d,D,4)
                if w==3: c=_codes(KB3,(p*(SEG_*D*3//8)+j*(D*3//8))[:,None],d,D,3)
                if w==2: c=_codes(KB2,(p*(SEG_*D//4)+j*(D//4))[:,None],d,D,2)
                k=_val(tl.trans(c),step[:,None],lo[:,None])
                q=tl.load(Q+(u*Q_+e)[:,None]*D+d[None,:],mask=m,other=0.)
                acc+=tl.dot(q,k,input_precision='ieee')
            tl.store(out,acc*scaling,mask=m)
        else:
            tl.store(out,acc+float('-inf'),mask=m)
    @triton.jit
    def _mix(A,VB4,VB3,VB2,ST,NBR,WU,O,base,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D:tl.constexpr,SEG_:tl.constexpr):
        """O [units, NB, queries, D] = a V of every block the unit's row holds, 0 elsewhere"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];has=b<tl.load(NBR+u//HK)
        w=tl.load(WU+u).to(tl.int32);p=base+u.to(tl.int64)*NB+b
        a=tl.zeros([Q2,SEG_],tl.float32);lo=tl.zeros([SEG_],tl.float32);step=tl.zeros([SEG_],tl.float32)
        if has:
            a=tl.load(A+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:],mask=m,other=0.)
            lo=tl.load(ST+p*(SEG_*2)+j*2).to(tl.float32);step=tl.load(ST+p*(SEG_*2)+j*2+1).to(tl.float32)
        for db in range(D//32):
            d=db*32+tl.arange(0,32);acc=tl.zeros([Q2,32],tl.float32)
            if has:
                c=tl.zeros([SEG_,32],tl.int32)
                if w==4: c=_codes(VB4,(p*(SEG_*D//2)+j*(D//2))[:,None],d,D,4)
                if w==3: c=_codes(VB3,(p*(SEG_*D*3//8)+j*(D*3//8))[:,None],d,D,3)
                if w==2: c=_codes(VB2,(p*(SEG_*D//4)+j*(D//4))[:,None],d,D,2)
                acc=tl.dot(a,_val(c,step[:,None],lo[:,None]),input_precision='ieee')
            tl.store(O+i.to(tl.int64)*(Q_*D)+e[:,None]*D+d[None,:],acc,mask=m)
    @triton.jit
    def _slot(X,XS,Q,QS,H1,H1S,i,p,s,V:tl.constexpr,VP:tl.constexpr):
        v=tl.arange(0,VP);m=v<V
        if s<8:
            tl.store(Q+(p*8+s)*V+v,tl.load(X+i*V+v,mask=m,other=0),mask=m);tl.store(QS+p*8+s,tl.load(XS+i))
        if s==8:
            tl.store(H1+p*V+v,tl.load(X+i*V+v,mask=m,other=0),mask=m);tl.store(H1S+p,tl.load(XS+i))
    @triton.jit
    def _put(SL,NU,NUS,ND,NB_,NBS,QU,QUS,QD,QB,QBS,HU,HUS,HD,HB,HBS,base,gbase,NH:tl.constexpr,H:tl.constexpr,GR:tl.constexpr,V:tl.constexpr,VP:tl.constexpr,N:tl.constexpr):
        i=tl.program_id(0)
        if i<NH:
            s=tl.load(SL+i//H);p=(base+i).to(tl.int64);_slot(NU,NUS,QU,QUS,HU,HUS,i,p,s,V,VP)
            if s<8: tl.store(QD+p*8+s,tl.load(ND+i))
            if s==8: tl.store(HD+p,tl.load(ND+i))
        else:
            j=i-NH;s=tl.load(SL+j//GR);p=(gbase+j).to(tl.int64);_slot(NB_,NBS,QB,QBS,HB,HBS,j,p,s,N,N)
# ---------------------------------------------------------------- the same in plain torch (what a CPU runs)
def read_ref(sb,sr,sc,wm,a,base):
    """wm [heads] width (0 = empty row), a [heads, N] -> [heads, V]; heads stored from place base"""
    y=a.new_zeros((len(wm),sc.shape[-1]))
    for w in SW:
        j=(wm==w).nonzero()[:,0]
        if len(j): y[j]=E.read(sb[w],sr[w],sc,j+base,a[j],w)
    return y
def places(wu,nbr,NB,Hk,w):
    """(unit, block) of every stored block of width w"""
    return ((wu==w)[:,None]&(torch.arange(NB,device=wu.device)<nbr.repeat_interleave(Hk)[:,None])).nonzero(as_tuple=True)
def score_ref(q,kb,st,nbr,wu,S,base,scaling,NB,Hk):
    S.fill_(-torch.inf)
    for w in KW:
        u,b=places(wu,nbr,NB,Hk,w)
        for i in range(0,len(u),1024): x,y=u[i:i+1024],b[i:i+1024];S[x,y]=E.score(kb[w],st,base+x*NB+y,q[x],w)*scaling
def mix_ref(A,vb,st,nbr,wu,O,base,NB,Hk):
    O.zero_()
    for w in KW:
        u,b=places(wu,nbr,NB,Hk,w)
        for i in range(0,len(u),1024): x,y=u[i:i+1024],b[i:i+1024];O[x,y]=E.mix(vb[w],st,base+x*NB+y,A[x,y],w)
def put_ref(slot,nu,nus,nd,nb,nbs,qu,qus,qd,qb,qbs,hu,hus,hd,hb,hbs,base,gbase,H,Gr):
    for h,o,pairs in((H,base,((nu,qu,hu),(nus,qus,hus),(nd,qd,hd))),(Gr,gbase,((nb,qb,hb),(nbs,qbs,hbs)))):
        s=slot.repeat_interleave(h);i=(s<8).nonzero()[:,0];j=(s==8).nonzero()[:,0]
        for x,q,n in pairs: q[o+i,s[i]]=x[i];n[o+j]=x[j]
# ---------------------------------------------------------------- the glue (pure functions of tensors)
def rnd(x,t):
    """the value of x.to(t) held in FP32"""
    return bf(x) if t==torch.bfloat16 else x
def rms(x,w,eps):
    h=x.float();h=h*torch.rsqrt(h.pow(2).mean(-1,keepdim=True)+eps);return (w.float()*h).to(x.dtype)
def enc8(x):
    """E.enc8 without an FP8 tensor"""
    s=x.abs().amax(-1,keepdim=True).float()/448;y=E.dv(x.float(),s).clamp(-448,448);a=y.abs();i=a.view(torch.int32);big=((i+(2**19-1)+((i>>20)&1))>>20)-960;c=torch.where(a<2**-6,torch.round(a*512).to(torch.int32),big)+(y.view(torch.int32)<0).to(torch.int32)*128;return c.to(U8),s[...,0]
def dec8(c,s,lut): return lut[c.long()]*s[...,None]
def pre(x,B,C,dt,dtb,Alog,qd,mask,H,Gr,N,V):
    """eng322c.scan up to the read of the stored matrix"""
    R=x.shape[0];x=x.view(R,H,V).float();B,C=B.view(R,Gr,N).float(),C.view(R,Gr,N).float();d=softplus(dt.float()+dtb.float());la=-d*torch.exp(Alog.float());u=d[...,None]*x;ld=qd.view(R,H,8)*mask;t=ld.sum(-1);a=(C.repeat_interleave(H//Gr,1)*(t+la).exp()[...,None]).view(R*H,N);return a,u,la,t,ld,B,C,x
def post(y,u,la,t,ld,B,C,x,D,qu,qus,qb,qbs,mask,lut,typ):
    """eng322c.scan after it -> output of the scan (the value of its cast to the gates' type, FP32), the write in hand"""
    R,H,V=x.shape;Gr,N=B.shape[1:];e=H//Gr
    cb=(dec8(qb,qbs,lut).view(R,Gr,8,N)@C[...,None])[...,0].repeat_interleave(e,1);f=(t[...,None]-ld.cumsum(-1)+la[...,None]).exp()*mask*cb
    y=y.view(R,H,V)+(f[:,:,None]@dec8(qu,qus,lut).view(R,H,8,V))[:,:,0]+(C*B).sum(-1).repeat_interleave(e,1)[...,None]*u
    nu,nus=enc8(u.reshape(R*H,V));nb,nbs=enc8(B.reshape(R*Gr,N));return rnd(y+x*D.float()[:,None],typ).reshape(R,H*V),nu,nus,la.reshape(-1),nb,nbs
# ---------------------------------------------------------------- engine
class Engine(E.Engine):
    def __init__(s,model,cfgdir,R,tokens,comp,sizes=(1024,512,1024),kern=None):
        """as eng322c.Engine; sizes[1] = the small fold piece; comp 'check' = every compiled function and kernel also runs plain, differences in s.diff; kern = Triton (default: on a GPU)"""
        super().__init__(model,cfgdir,R,tokens,False,sizes);g=s.g;L,H,N,V,Gr,A,Hk,D,NB,dev,dt=s.L,s.H,s.N,s.V,s.Gr,s.A,s.Hk,s.D,s.NB,s.dev,s.dt
        s.kern=dev.type=='cuda' if kern is None else kern;s.check=comp=='check';s.diff={}
        if s.kern: assert triton is not None and N&(N-1)==0 and V%16==0 and D%32==0 and N==SEG
        if comp: torch._dynamo.config.automatic_dynamic_shapes=False;torch._dynamo.config.suppress_errors=not s.check
        s.G2=round(V/32);small=sizes[1];s.zf=(small,small*min(16,max(1,math.ceil(R*L*H/18/small))));s.lut=torch.arange(256,dtype=U8,device=dev).view(F8).float();s.ar=torch.arange(R,device=dev);s.pos=torch.arange(8,device=dev)
        Q=s.rep;s.Sbuf=torch.zeros(R*Hk,NB,Q,SEG,device=dev);s.Obuf=torch.zeros(R*Hk,NB,Q,D,device=dev);s.Ybuf=torch.zeros(R*H,V,device=dev)
        blocks=[b.block_type for b in s.m.layers];assert set(blocks)<={'linear_attention','full_attention','mlp'},blocks
        for b in s.m.layers:
            m=b.mixer;assert all(x.bias is None for x in m.modules() if isinstance(x,torch.nn.Linear))
        act=s.M[0].act;mlp=[b.mixer for b in s.m.layers if b.block_type=='mlp'];mact=mlp[0].act_fn if mlp else None
        eps={b.norm.variance_epsilon for b in s.m.layers};assert len(eps)==1 and len({(m.norm.variance_epsilon,m.norm.group_size) for m in s.M})==1;eps=eps.pop();geps,gs=s.M[0].norm.variance_epsilon,s.M[0].norm.group_size;I=s.M[0].intermediate_size;cd=s.M[0].conv_dim;sc_=s.T[0].scaling;lut=s.lut
        def mamba_a(x,nw,Wi,conv,cw,cb,dtb,Alog,qd,mask):
            h=rms(x,nw,eps);t=h.dtype;gate,c,dl=linear(h,Wi).split([I,cd,H],-1);cc=torch.cat([conv,c[...,None]],-1);z=(cc.float()*cw[:,0].float()).sum(-1)+cb.float();c=rnd(act(rnd(z,t)),t)
            x_,B,C=c.split([I,Gr*N,Gr*N],-1);return (gate,cc[...,1:].clone(),*pre(x_,B,C,dl,dtb,Alog,qd,mask,H,Gr,N,V))
        def mamba_b(res,y,u,la,t,ld,B,C,x,D_,qu,qus,qb,qbs,mask,gate,gw,Wo):
            typ=res.dtype;o,nu,nus,nd,nb,nbs=post(y,u,la,t,ld,B,C,x,D_,qu,qus,qb,qbs,mask,lut,typ)
            h=o*silu(gate.float());n=h.shape[0];h=h.view(n,h.shape[1]//gs,gs);h=h*torch.rsqrt(h.pow(2).mean(-1,keepdim=True)+geps);h=rnd(h.view(n,-1),typ);h=(gw.float()*h).to(typ)
            return res+linear(h,Wo),nu,nus,nd,nb,nbs
        def mlp_f(x,nw,Wu,Wd):
            h=rms(x,nw,eps);t=h.dtype;z=rnd(mact(linear(h,Wu).float()),t).to(t);return x+linear(z,Wd)
        def head(x,nw,W): return linear(rms(x,nw,eps),W).float()
        def att_in(x,nw,Wq,Wk,Wv,sg,Had):
            h=rms(x,nw,eps);q=linear(h,Wq).view(R,Hk,Q,D).float();k,v=linear(h,Wk).view(R,Hk,D),linear(h,Wv).view(R,Hk,D);return q,k,v,((q*sg[0][:,None,None])@Had).view(R*Hk,Q,D)
        def att_mid(S,q,K,n):
            """the ring block's scores go in, the softmax over all places"""
            d=q.device;pos=torch.arange(SEG,device=d);Sr=(q@K.float().transpose(-1,-2)*sc_).masked_fill(pos>(n%SEG)[:,None,None,None],-torch.inf);here=torch.arange(NB,device=d)==(n//SEG)[:,None]
            S=torch.where(here[:,None,:,None,None],Sr[:,:,None],S.view(R,Hk,NB,Q,SEG));W=S.transpose(2,3).reshape(R,Hk,Q,NB*SEG).softmax(-1)
            Wc=(W*(torch.arange(NB*SEG,device=d)<(n-SEG)[:,None])[:,None,None]).view(R*Hk,Q,NB,SEG).transpose(1,2).contiguous();return W,Wc
        def att_out(O,W,V_,v,sg,Had,n,Wo,res):
            pos=torch.arange(SEG,device=res.device);o=(O.sum(1)@Had.T).view(R,Hk,Q,D)*sg[1][:,None,None];p=n[:,None]-1-(n[:,None]-1-pos)%SEG;f=lambda p:W.gather(-1,p.clamp_min(0)[:,None,None].expand(-1,Hk,Q,-1))
            y=(o+(f(p)*(p>=0)[:,None,None])@V_.float()+f(n[:,None])*v.float()[:,:,None]).to(res.dtype).view(R,-1);return res+linear(y,Wo)
        def gather(qu,qus,nu,nus,qb,qbs,nb,nbs,qd,nd,i,v):
            c=lambda x,y,i:torch.cat([x[i],y[i][:,None]],1);return dec8(c(qu,nu,i),c(qus,nus,i),lut),dec8(c(qb,nb,v),c(qbs,nbs,v),lut),c(qd,nd,i).exp()
        def fn(name,f):
            if not comp: return f
            h=types.FunctionType(f.__code__.replace(co_name=name),f.__globals__,name,f.__defaults__,f.__closure__);c=torch.compile(h,fullgraph=s.check)
            if not s.check: return c
            def both(*a):
                x=c(*a);y=f(*a);s.note(name,x,y);return x
            return both
        s.f={f.__name__:fn(f.__name__,f) for f in(mamba_a,mamba_b,mlp_f,head,att_in,att_mid,att_out,gather)}
        s.fold_={w:fn(f'fold{w}',E.own(E.fold,w)) for w in SW};s.enc_={w:fn(f'encode{w}',E.own(E.encode,w)) for w in SW}
        # per layer: the weights as plain tensors (no nn.Parameter: one graph serves every layer) and views of the queue
        d=lambda x:x.data;s.blocks=[];l=a=0
        for b in s.m.layers:
            m=b.mixer;nw=d(b.norm.weight)
            if b.block_type=='linear_attention':
                i=slice(l*R*H,(l+1)*R*H);j=slice(l*R*Gr,(l+1)*R*Gr)
                s.blocks.append(('m',l,(nw,d(m.in_proj.weight)),(d(m.conv1d.weight),d(m.conv1d.bias),d(m.dt_bias),d(m.A_log),s.qd[i]),(d(m.D),s.qu[i],s.qus[i],s.qb[j],s.qbs[j]),(d(m.norm.weight),d(m.out_proj.weight))));l+=1
            elif b.block_type=='full_attention':
                K,V_=(z.view(A,R,Hk,SEG,D)[a] for z in s.ring);s.blocks.append(('a',a,(nw,d(m.q_proj.weight),d(m.k_proj.weight),d(m.v_proj.weight),s.sg[a],s.Had),K,V_,d(m.o_proj.weight)));a+=1
            else: s.blocks.append(('f',0,(nw,d(m.up_proj.weight),d(m.down_proj.weight))))
        s.ready=True;s.rl=[[] for _ in range(L)];s.kl=[([],[]) for _ in range(A)];s.lists(True,True)            # rl, kl: empty, for prof322.py's count
    def note(s,name,x,y):
        """check mode: largest difference / largest value of float results, share of different integer ones"""
        for i,(p,q) in enumerate(zip(x if isinstance(x,(tuple,list)) else[x],y if isinstance(y,(tuple,list)) else[y])):
            if not p.is_floating_point(): v=float((p!=q).float().mean());k='codes'
            else:
                k='float' if p.dtype==torch.float32 else 'half';p,q=p.float(),q.float();m=q.isfinite();assert torch.equal(m,p.isfinite()),(name,i,'infinities differ')
                v=float((p[m]-q[m]).abs().max()/q[m].abs().max().clamp_min(1e-30)) if m.any() else 0.
            s.diff[name,i,k]=max(v,s.diff.get((name,i,k),0.))
    def up(s,a):
        t=torch.from_numpy(np.ascontiguousarray(a))
        return t.pin_memory().to(s.dev,non_blocking=True) if s.dev.type=='cuda' and t.numel() else t.to(s.dev)      # pinned: the upload does not wait for the GPU
    def lists(s,st,kv):
        """a width a head and a KV unit and the number of blocks a row, uploaded when one of them changes"""
        if not getattr(s,'ready',False): return
        R,Hk=s.R,s.Hk
        if st: s.wm=s.up((s.sw*s.on[None,:,None]).astype(np.uint8).reshape(s.L,R*s.H))
        if kv:
            nb=(s.n//SEG)*s.on;s.nbr=s.up(nb.astype(np.int32));s.wu=s.up(s.kw.astype(np.uint8).reshape(s.A,2,R*Hk));s.vq={w:s.up(np.flatnonzero((s.kw[:,1]==w)&(nb>0)[:,None])) for w in KW}
    # ------------------------------------------------ the three launches
    def read(s,l,a):
        R,H,N,V=s.R,s.H,s.N,s.V;w=s.wm[l];base=l*R*H
        if not s.kern: return read_ref(s.sb,s.sr,s.sc,w,a,base)
        y=s.Ybuf;_read[(R*H,)](w,a.contiguous(),*(s.sb[k] for k in SW),*(s.sr[k] for k in SW),s.sc,y,base,N=N,V=V,G2=s.G2)
        if s.check: s.note('kernel read',y,read_ref(s.sb,s.sr,s.sc,w,a,base))
        return y
    def kv(s,role,a,x):
        """role 0: scores of the queries x in every stored K block; role 1: the weights x times every stored V block"""
        R,Hk,NB,D,Q=s.R,s.Hk,s.NB,s.D,s.rep;out=(s.Sbuf,s.Obuf)[role];base=a*R*Hk*NB;wu=s.wu[a,role];pool=s.kb[role]
        ref=lambda o:score_ref(x,pool,s.ks[0],s.nbr,wu,o,base,s.T[a].scaling,NB,Hk) if role==0 else mix_ref(x,pool,s.ks[1],s.nbr,wu,o,base,NB,Hk)
        if not s.kern: ref(out);return out
        x=x.contiguous();Q2=1<<(Q-1).bit_length();k=dict(NB=NB,HK=Hk,Q_=Q,Q2=Q2,D=D,SEG_=SEG)
        if role==0: _score[(R*Hk*NB,)](x,*(pool[w] for w in KW),s.ks[0],s.nbr,wu,out,base,s.T[a].scaling,**k)
        else: _mix[(R*Hk*NB,)](x,*(pool[w] for w in KW),s.ks[1],s.nbr,wu,out,base,**k)
        if s.check: o=torch.empty_like(out);ref(o);s.note('kernel score' if role==0 else 'kernel mix',out,o)
        return out
    def put_write(s,l,w):
        """w = (nu, nus, nd, nb, nbs) of layer l"""
        R,H,Gr,V,N=s.R,s.H,s.Gr,s.V,s.N;args=(s.slot,*(x.contiguous() for x in w),s.qu,s.qus,s.qd,s.qb,s.qbs,s.nu,s.nus,s.nd,s.nb,s.nbs,l*R*H,l*R*Gr)
        if not s.kern: put_ref(*args,H,Gr)
        else: _put[(R*H+R*Gr,)](*args,NH=R*H,H=H,GR=Gr,V=V,VP=1<<(V-1).bit_length(),N=N)
    # ------------------------------------------------ one token for all rows
    def begin(s):
        s.slot=s.up(np.where(s.on,s.pend,9).astype(np.int32));s.mask=s.pos<s.up(s.pend.astype(np.int64))[:,None,None]          # slot 9: empty row, nothing is written
    def scan(s,l,m,x,B,C,dt):
        """eng322c.scan (for the tests; step() holds the same inside mamba_a and mamba_b)"""
        s.begin();i=slice(l*s.R*s.H,(l+1)*s.R*s.H);j=slice(l*s.R*s.Gr,(l+1)*s.R*s.Gr);a,u,la,t,ld,B,C,x=pre(x,B,C,dt,m.dt_bias,m.A_log,s.qd[i],s.mask,s.H,s.Gr,s.N,s.V)
        o,*w=post(s.read(l,a),u,la,t,ld,B,C,x,m.D,s.qu[i],s.qus[i],s.qb[j],s.qbs[j],s.mask,s.lut,dt.dtype);s.put_write(l,w);return o.to(dt.dtype)
    def queue(s):
        """after the last layer (the writes in hand are already in their places): a row with its ninth write folds, its heads take their new widths"""
        w=np.flatnonzero(s.on&(s.pend<8));f=np.flatnonzero(s.on&(s.pend==8));R,H,Gr=s.R,s.H,s.Gr;changed=False
        if len(f):
            o,t=s.sw[:,f],s.tw[:,f];changed=bool((o!=t).any());key=o*16+t;small,big=s.zf
            for k in np.unique(key):
                a,b=int(k)//16,int(k)%16;l,r,h=np.nonzero(key==k);ids=(l*R+f[r])*H+h;n=len(ids);full=n//big*big;parts=[(ids[:full],big)] if full else []
                if n>full: parts.append((ids[full:],small if n-full<=small else big))
                for part,z in parts:
                    for q in E.pieces(part,z):
                        q=s.up(q);U,B,d=s.f['gather'](s.qu,s.qus,s.nu,s.nus,s.qb,s.qbs,s.nb,s.nbs,s.qd,s.nd,q,q//(H//Gr));s.put(b,q,s.fold_[a](s.sb[a],s.sr[a],s.sc,q,U,B,d))
            s.sw[:,f]=t
        s.pend[w]+=1;s.pend[f]=0;return changed
    def step(s,tok):
        """tok: list of R ids (0 for an empty row) -> logits [R, vocabulary] FP32"""
        s.nt=s.up(s.n);s.begin();F=s.f;x=s.m.embeddings(s.up(np.asarray(tok,np.int64)));npos=s.nt%SEG
        for B in s.blocks:
            if B[0]=='m':
                _,l,p,q,r,o=B;gate,conv,a,u,la,t,ld,Bm,C,xs=F['mamba_a'](x,*p,s.conv[l],*q,s.mask);s.conv[l]=conv;y=s.read(l,a)
                x,*w=F['mamba_b'](x,y,u,la,t,ld,Bm,C,xs,*r,s.mask,gate,*o);s.put_write(l,w)
            elif B[0]=='a':
                _,a,p,K,V_,Wo=B;q,k,v,qk=F['att_in'](x,*p);K[s.ar,:,npos]=k;s.nv[a]=v
                S=s.kv(0,a,qk);W,Wc=F['att_mid'](S,q,K,s.nt);O=s.kv(1,a,Wc);x=F['att_out'](O,W,V_,v,s.sg[a],s.Had,s.nt,Wo,x)
            else: x=F['mlp_f'](x,*B[2])
        x=F['head'](x,s.m.norm_f.weight.data,s.head.weight.data)
        c=s.queue();k=s.cache()
        if c or k: s.lists(c,k)
        return x
@torch.no_grad()
def serve(eng,J,out,text,every=30.):
    """eng322c.serve; the only change: the seeded numbers stay on the host and go up in one piece a step"""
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
                q=S[r]=dict(x=x,ev=ev,log=[],bytes=0,u=torch.rand(x['max'],generator=torch.Generator().manual_seed(int(x['seed'])),dtype=torch.float64).numpy());q['gen']=draw(lg[None],eng.up(q['u'][:1]),J['samp']);n+=1;look(r,q);end(r)
        L=[r for r in range(eng.R) if S[r]]
        if not L: break
        Ev=[]
        for r in L:
            q=S[r];t=len(q['gen'])-1;e=q['ev'].get(t)
            if e: Ev+=e;k=sum(y[1]=='k' for y in e);q['log'].append([t,len(e)-k,k])
        if Ev: eng.events(Ev)
        for r in L:
            if (eng.n[r])%SEG==0 or S[r]['ev'].get(len(S[r]['gen'])-1): look(r,S[r])
        lg=eng.step([S[r]['gen'][-1] if S[r] else 0 for r in range(eng.R)]);u=eng.up(np.array([S[r]['u'][len(S[r]['gen'])] if S[r] else 0. for r in range(eng.R)],np.float64));k=draw(lg,u,J['samp']);st+=1
        for r in L: S[r]['gen'].append(k[r]);n+=1;end(r)
        t=time.time()
        if t-t1>=every or not any(S) and not wait: g=torch.cuda.max_memory_allocated()/2**30 if eng.dev.type=='cuda' else 0;print(f'[eng322] {t-t0:.0f} s, step {st}, {n} tokens, {(n-n1)/(t-t1):.0f} tok/s now, {n/(t-t0):.0f} mean, rows {len(L)}, waiting {len(wait)}, cached tokens a row {eng.n[L].mean():.0f}, ledger MB a row {np.mean([eng.ledger(r) for r in L])/1e6:.1f}, torch peak GB {g:.1f}',flush=True);t1,n1=t,n
    F.close();return n/(time.time()-t0)
if __name__=='__main__':
    n=sys.argv[1];J=json.load(open(A_+f'E-0191/specs/{n}.json'));from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(J['model']);model=load(J['model']);serve(Engine(model,J['model'],min(J['slots'],len(J['rows'])),room(J['rows']),True),J,A_+f'E-0194/b/{n}.jsonl',lambda g:tk.decode(g,skip_special_tokens=True));print('[eng322] DONE',flush=True)
