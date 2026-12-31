"""hy394.py = hy373.py + kinds z (stalls only, 2612.29580 App. E) and g (z where the lost part > (1 - decay) / 2), see mkhy394.py; made by it
hy373.py (container aqrl_e187; step 373): Qwen3.5-4B (GatedDeltaNet), KL to the uncompressed state when the WHOLE recurrent state (24 layers x 32 heads, 128 x 128) is held at ONE width, nearest or stochastic last rounding, under two write rules, on given texts. transformers step path + torch codec; every arm is a row of one batch; no host sync a token.
usage  replay SPEC | test (CPU, no transformers model needed) | testm (CPU, a tiny random Qwen3.5: needs transformers with qwen3_5)
SPEC   E-0191/specs/SPEC.json: model, T, arms [names], rows [{rid, prompt_ids, gen, seed?}]
ARM    'exact' or <rounding><width>/<rule>[+]     width 8 6 4 3 2 | rule 1 = the matrix is coded again at EVERY write, 9 = once in 9 (fold) | + = a second copy of that row (noise floor)
       n nearest, NO dither, no RSR | s stochastic: up with chance = the fraction (hy363.scode; 2611.01864, 2612.29580), own draws an arm, layer, head, element, write | d (2 bit only) the engine's subtractive quad dither, no RSR
       r nearest + the engine's RSR row walk (at 2 bit with the dither too) = the engine's code as our arms X / G run it with b = c = 0
ENGINE CODEC, what is the same (kern207.py mode 1 for rule 1, kern300.py for rule 9; test373.py holds this file against those kernels' own source):
       row scale r = FP16 sqrt(mean |x| / w), w = P75_const 'w' (equal to the row weights of every deployed plan); 2 bit: one r a row and 32 columns; column scale c = FP16 max |x / r| / qm, one weighted refit (w^2), FP16; levels +-(2^(b-1) - 1), 2 bit -3 -1 1 3; x / r / c
       rule 1: queue of 8 pairs FP8 (E4M3, max to 448, FP32 scale), key sides aged and rounded in FP8 AGAIN at every write, the oldest pair goes into the matrix, matrix coded; read = exact recurrence of (matrix + queue) with this write exact, + the re-rounding error of the queue, both sums stored as BF16
       rule 9: 8 writes wait (k, beta BF16, gate FP32 = the inputs' own types; v FP8 with an FP16 scale), read = exact recurrence of the last coded matrix through them; the 9th folds all with its own v exact, one encode
       d, r: phase of the deployed count: ceil(prompt / 128) at the first write (rule 1: + 1 a write; rule 9: + 1 a fold), the start is coded with the phase before
       start: prompt run exact by the model, then the state coded once, no RSR there; the queue is empty
NOT the engine
       RSR (read-shaped rounding, lam 32) is not a scale basis but a last-rounding rule of its own: it sends codes to the level on the other side. It is OFF in n, s, d (it would undo a stochastic choice); the rivals' settled arms run without it, our arms X / G with it: 'r' is that row
       n at 2 bit has no dither, which no engine arm runs: the rivals' 2-bit code is 'd', ours 'r'
       no write correction (the engine's a = b = c = 0) and no added forgetting: as arm O; arm X has b, c
       numbers: the matrix is kept decoded in FP32 (values equal to decoding the codes), row sums in another order than the kernel (some 1e-4 of the codes differ); weights the BF16 fake-quant W4 checkpoint, not packed; attention = torch SDPA; KV exact BF16; conv state exact (as the engine)
       rule 9 updates the total densely each token (T <- a (T - b k k'T) + b k v') where the kernel walks the read back over the slots: the same numbers up to FP32 order
       s: draws from torch's generator, not from a counter of (layer, head, write): a deployable form needs the latter
OUT    E-0194/b/SPEC.jsonl.kl.npz: kl [text, arm, token] = KL(exact || arm), nll, top (same first token), ref [text, 256] = KL(model's own whole forward || exact row), rids, names. LAST LINE '[hy394] DONE'
env    EAGER=1: no torch.compile"""
import json,os,re,sys,time,types,importlib,numpy as np,torch
A_='/SSD/actquant_rloop/';H_='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';K=V=128;H=32;M32=0xFFFFFFFF;PHI=0x9E3779B9;LAM=32.;W=(8,6,4,3,2);RM=.005
torch.set_grad_enabled(False)
# ---------------------------------------------------------------- number formats, by bits: torch.compile drops a cast down and back up (price271f.py, r3603)
def rnd(y,mant,emin):
    e=((y.view(torch.int32)>>23)&255).clamp_min(emin+127)-mant;return torch.round(y*((254-e)<<23).view(torch.float32))*(e<<23).view(torch.float32)
def hf(x): return rnd(x.clamp(5.96e-8,65504.),10,-14)
def bf(x): return rnd(x,7,-110)
def fp8(x,half=False):
    s=x.abs().amax(-1,keepdim=True)/448;s=torch.where(s>0,hf(s),0.) if half else s;return rnd((x/torch.where(s>0,s,1.)).clamp(-448,448),3,-6)*s
def psi32(j,dev):
    """dithlib170 keys, [32, K, V] (= price102.psi32)"""
    def h(x): x=x&M32;x=x^(x>>16);x=(x*0x7FEB352D)&M32;x=x^(x>>15);x=(x*0x846CA68B)&M32;return x^(x>>16)
    a=lambda n:torch.arange(n,device=dev);return h(h(((j*64+a(32)[:,None,None])*128+a(K)[None,:,None])*128+a(V))^0xA5170001)
def phase(t,psi): return (((((t*t)&M32)*PHI&M32)+((t*psi)&M32)&M32)>>8).float()*2.**-24-.5
# ---------------------------------------------------------------- the codec, rows in fixed order: wide n r s | 2 bit n s d r
def refit(X,wb,r,qm,near):
    y0=X/r;c=hf(y0.abs().amax(-2,keepdim=True)/qm);v=r*near(y0/c);wv=wb*wb*v;den=(wv*v).sum(-2,keepdim=True);return hf(torch.where(den>0,(wv*X).sum(-2,keepdim=True)/den.clamp_min(1e-30),c))
def walkin(x,o,sp,z,u,lim,Ur,dec):
    """what the RSR row walk needs (price102.enc, rsr): error of the level taken, step to the level on the other side of x, G, C"""
    e0=o-x;za=z+u*torch.where((e0<0)==(sp>0),1.,-1.);dl=dec(za)-o;e1=e0+dl;D=e1*e1-e0*e0;ok=(za.abs()<=lim)&(sp!=0)&(e0!=0);return e0,dl,torch.where(ok,2*LAM*dl,0.),torch.where(ok,D.clamp_min(0)+LAM*D*(Ur*Ur).sum(-1)[...,None],1.)
def gate(U,y,yo,step,a,k):
    """k 0 = s: U as it is | 1 = z | 2 = g; y, yo new and stored value on the grid, step = distance of two levels; yo None = first encode, nearest for z, g"""
    if yo is None: return torch.where(k>0,.5,U)
    f=lambda v:torch.floor(v/step+(.5 if step==1 else 0.));lost=(f(yo)==f(y));return torch.where((k==0)|(lost&((k==1)|((y-yo).abs()/step>(1-a[...,None,None])/2))),U,.5)
def enc(X,w,qm,L,d,Uw,U2,Ur,ko=None,old=None,ret=None):
    """X [n, 32, K, V] -> decoded codes, walk inputs of the r rows. L = (wide n, r, s, 2-bit n, s, d, r) row counts, qm [wide, 1, 1, 1]"""
    wn,wr,ws,tn,ts,td,tr=L;nw=wn+wr+ws;nt=tn+ts+td+tr;wb=w[...,None];O=[];R=[]
    if nw:
        x=X[:nw];r=hf((x.abs().mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt());c=refit(x,wb,r,qm,lambda y:torch.maximum(torch.minimum(torch.round(y),qm),-qm));y=x/r/c;a=wn+wr;z=torch.round(y[:a])
        if ws: z=torch.cat([z,torch.floor(y[a:]+(Uw if ko is None else gate(Uw,y[a:],None if old is None else old[a:nw]/r[a:]/c[a:],1,None if ret is None else ret[a:nw],ko[0])))])
        z=torch.maximum(torch.minimum(z,qm),-qm);sp=r*c;o=sp*z;O.append(o)
        if wr: s_=sp[wn:a];R.append(walkin(x[wn:a],o[wn:a],s_,z[wn:a],1.,qm[wn:a],Ur,lambda q:s_*q))
    if nt:
        x=X[nw:];r=hf((x.abs().unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1);near=lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.);c=refit(x,wb,r,3.,near);sp=r*c;y=x/r/c;a,b=tn,tn+ts
        if tn: O.append(sp[:a]*near(y[:a]))
        if ts: O.append(sp[a:b]*(((y[a:b]+3)*.5+(U2 if ko is None else gate(U2,y[a:b],None if old is None else old[nw+a:nw+b]/sp[a:b],2,None if ret is None else ret[nw+a:nw+b],ko[1]))).floor().clamp(0,3)*2-3))
        if td+tr:
            s2=sp[b:];z=(2*torch.floor((x[b:]/s2+2*d)*.5)+1).clamp(-3,3);dec=lambda q,s:s*(q-2*d).clamp(-3,3);o=dec(z,s2);O.append(o)
            if tr: R.append(walkin(x[b+td:],o[td:],s2[td:],z[td:],2.,3.,Ur,lambda q:dec(q,s2[td:])))
    return torch.cat(O),([torch.cat(q) for q in zip(*R)] if R else None)
def walk_cpu(e0,dl,G,C,U):
    n=e0.shape[0];fl=torch.zeros_like(e0,dtype=torch.bool);z=torch.zeros(n,V,8,device=e0.device)
    for i in range(K): u=U[:,i][:,None];f=(z*u).sum(-1)*G[:,i]+C[:,i]<0;fl[:,i]=f;z+=(e0[:,i]+dl[:,i]*f)[...,None]*u
    return fl
def walk(e0,dl,G,C,U):
    """price271f.rsrk, the row walk as one Triton kernel; e0 .. C [n x 32, K, V], U [n x 32, K, 8]"""
    if e0.device.type=='cpu': return walk_cpu(e0,dl,G,C,U)
    fl=torch.empty(e0.shape,dtype=torch.int8,device=e0.device);kernel()[(len(e0),V//32)](*(x.contiguous() for x in(e0,dl,G,C,U)),fl,len(e0),K,V,32);return fl.bool()
KN=[]
def kernel():
    if not KN: import kern373;KN.append(kern373.rsrk)
    return KN[0]
def heads(q,k,v,g,b):
    """module inputs [n, 1, heads, .] -> per value head, FP32, as torch_recurrent_gated_delta_rule: normalised in FP32"""
    q,k=(x[:,0].float().repeat_interleave(H//x.shape[2],1) for x in(q,k));l=lambda x:x*torch.rsqrt((x*x).sum(-1,keepdim=True)+1e-6);return l(q)/K**.5,l(k),v[:,0].float(),g[:,0].float().exp(),b[:,0].float()
def each(M,P,U,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur,ko=None):
    """rule 1. M decoded matrix, P, U [n, 32, 8, .] the queue, oldest first; t = encode count of this write"""
    q,k,v,a,b=heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=a[...,None]*(q-c[...,None]*k);x2=a[...,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=fp8(Ap);Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    M,ex=enc(A+R[...,0,:,None]*U[...,0,None,:],w,qm,L,phase(t,psi),Uw,U2,Ur,ko,M,a);return M,torch.cat([R[...,1:,:],fp8(bk)[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v)[...,None,:]],-2),o,ex
def fold(T,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur,do:bool,ko=None,old=None,ret=None):
    """rule 9. T = stored matrix carried through the waiting writes; do: this is the 9th write"""
    q,k,v,a,b=heads(q,k,v,g,b);bk=b[...,None]*k;kT=(k[...,None]*T).sum(-2,keepdim=True);T=a[...,None,None]*(T-bk[...,None]*kT);o=bf((q*bk).sum(-1,keepdim=True)*v+(q[...,None]*T).sum(-2))
    if not do: return T+bk[...,None]*fp8(v,True)[...,None,:],o,None
    T,ex=enc(T+bk[...,None]*v[...,None,:],w,qm,L,phase(t,psi),Uw,U2,Ur,ko,old,None if ret is None else ret*a);return T,o,ex
EACH,FOLD=each,fold
# ---------------------------------------------------------------- arms in batch order
RX=re.compile(r'^([nsdrzg])([86432])/([19])(\+?)$')
class Grp:
    def __init__(s,rule,names,dev):
        p=[(RX.match(n).groups(),n) for n in names];wide=lambda c:[n for x,n in p if x[0]==c and x[1]!='2'];two=lambda c:[n for x,n in p if x[0]==c and x[1]=='2'];parts=[wide('n'),wide('r'),wide('s')+wide('z')+wide('g'),two('n'),two('s')+two('z')+two('g'),two('d'),two('r')];assert not wide('d'),'d is the 2-bit code only'
        s.rule=rule;s.names=sum(parts,[]);s.L=tuple(map(len,parts));s.n=len(s.names);assert s.n==len(names);wd=[int(RX.match(n)[2]) for n in s.names];s.nw=sum(s.L[:3]);s.qm=torch.tensor([2.**(b-1)-1 for b in wd[:s.nw]],device=dev).view(-1,1,1,1)
        s.r=[i for i,n in enumerate(s.names) if n[0]=='r'];s.ri=torch.tensor(s.r,device=dev,dtype=torch.long);s.dev=dev;q=[' szg'.index(n[0])-1 for n in s.names if n[0] in 'szg'];kk=lambda x:torch.tensor(x or [0],device=dev).view(-1,1,1,1);s.ko=(kk(q[:s.L[2]]),kk(q[s.L[2]:])) if any(q) else None
    def draws(s,g): f=lambda n:torch.rand(n,H,K,V,device=s.dev,generator=g) if n else None;return f(s.L[2]),f(s.L[4])
    def start(s,S,w,psi,t,g): return enc(S.expand(s.n,-1,-1,-1),w,s.qm,s.L,phase(t,psi),*s.draws(g),torch.zeros(1,H,K,8,device=s.dev),s.ko)[0].clone()      # no RSR on the prompt's state (deployed)
    def rsr(s,M,ex,U):
        if ex is None: return M
        nr=len(s.r);fl=walk(*(x.flatten(0,1) for x in ex),U[None].expand(nr,-1,-1,-1).flatten(0,1)).view(nr,H,K,V);M=M.clone();M[s.ri]+=ex[1]*fl;return M
def groups(arms,dev): assert arms.count('exact')==1 and len(set(arms))==len(arms);return [Grp(r,x,dev) for r in '19' for x in [[a for a in arms if a!='exact' and a.split('/')[1][0]==r]] if x]
class CT: on=False;j=0;ev=None
def const(): f='E-0191/out/coef/P75_const.npz';z=np.load((A_ if os.path.exists(A_+f) else H_)+f);return {n:torch.tensor(z[n],dtype=torch.float32) for n in('w','U')}
class Layer:
    """state of one GatedDeltaNet layer, all arms"""
    def __init__(s,j,S,G,w,U,plen,gen):
        d=S.device;s.G=G;s.S0=S.float().clone();s.w=w.to(d);s.U=U.to(d).contiguous();s.psi=psi32(j,d);t0=-(-plen//128);s.t1=torch.tensor(t0,device=d);s.t9=torch.tensor(t0,device=d);s.gen=gen;s.n=0;s.M=[g.start(s.S0,s.w,s.psi,s.t1-1,gen) for g in G];s.old=[m.clone() for m in s.M];s.ra=[torch.ones(g.n,H,device=d) for g in G]
        s.P=[torch.zeros(g.n,H,8,K,device=d) if g.rule=='1' else None for g in G];s.Q=[torch.zeros(g.n,H,8,V,device=d) if g.rule=='1' else None for g in G]
    def step(s,orig,q,k,v,g,b,kw):
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1;f=s.n%9==8                # row 0 = the module's own function
        for i,G in enumerate(s.G):
            y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n
            if G.rule=='1': s.M[i],s.P[i],s.Q[i],o,ex=EACH(s.M[i],s.P[i],s.Q[i],*y,s.w,G.qm,G.L,s.psi,s.t1,*G.draws(s.gen),s.U,G.ko)
            else:
                s.M[i],o,ex=FOLD(s.M[i],*y,s.w,G.qm,G.L,s.psi,s.t9,*(G.draws(s.gen) if f else(None,None)),s.U,f,G.ko,s.old[i],s.ra[i])
                if G.ko is not None:
                    s.ra[i]=torch.ones_like(s.ra[i]) if f else s.ra[i]*y[3][:,0].float().exp()
                    if f: s.old[i]=s.M[i].clone()
            s.M[i]=G.rsr(s.M[i],ex,s.U);O.append(o.to(O[0].dtype)[:,None])
        s.n+=1;s.t1+=1
        if f: s.t9+=1
        return torch.cat(O)
def patch(model):
    """the module's one-token rule -> the arms; attention: one query against grouped keys without repeating them"""
    m=[x for x in model.modules() if type(x).__name__.endswith('GatedDeltaNet')];mod=importlib.import_module(type(m[0]).__module__);name='torch_recurrent_gated_delta_rule';orig=getattr(mod,name)
    def rule(query,key,value,g,beta,initial_state=None,output_final_state=False,**kw):
        if not CT.on: return orig(query,key,value,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,**kw)
        e=CT.ev is not None and torch.cuda.is_available()
        if e: x=torch.cuda.Event(enable_timing=True);x.record()
        o=CT.st[CT.j].step(orig,query,key,value,g,beta,kw)
        if e: y=torch.cuda.Event(enable_timing=True);y.record();CT.ev.append((x,y))
        return o,initial_state                                                         # a dummy: the cache copies it onto itself
    setattr(mod,name,rule)
    for x in m: x.register_forward_pre_hook(lambda s,a:setattr(CT,'j',s.layer_idx))
    AF=mod.ALL_ATTENTION_FUNCTIONS;old=AF['sdpa']
    def att(s,q,k,v,mask,**kw):
        if not CT.on: return old(s,q,k,v,mask,**kw)
        n,hk=k.shape[:2];r=q.shape[1]//hk;return torch.nn.functional.scaled_dot_product_attention(q.reshape(n,hk,r,-1),k,v,scale=kw.get('scaling')).view(n,1,hk*r,-1),None          # one query, sees everything
    AF['sdpa']=att;return m
class Buf:
    def __init__(s,l,n,T):
        s.l=l;s.p=l.keys.shape[2];f=lambda x:torch.empty(n,x.shape[1],s.p+T,x.shape[3],dtype=x.dtype,device=x.device);s.k,s.v=f(l.keys),f(l.values);s.k[:,:,:s.p]=l.keys;s.v[:,:,:s.p]=l.values;l.update=s.update;s.show()
    def show(s): s.l.keys,s.l.values=s.k[:,:,:s.p],s.v[:,:,:s.p]
    def update(s,k,v,*a,**kw): s.k[:,:,s.p:s.p+1]=k;s.v[:,:,s.p:s.p+1]=v;s.p+=1;s.show();return s.l.keys,s.l.values
def widen(c,n,T,rec):
    B=[]
    for j,l in enumerate(c.layers):
        if j in rec:
            for q in(l.conv_states,l.recurrent_states):
                for i,x in q.items(): q[i]=None if x is None else x.expand(n,*x.shape[1:]).clone()
            l.recurrent_states[0]=torch.zeros(n,1,device=l.conv_states[0].device)
        else: B.append(Buf(l,n,T))
    return B
def text(model,rec,x,arms,G,cn,T,seed,chk=256):
    """one text -> kl, nll, top [arms, tokens] on the device, ref"""
    dev=model.device;tm={};t0=time.time();sync=lambda:torch.cuda.synchronize() if dev.type=='cuda' else None
    def lap(n): nonlocal t0;sync();tm[n]=round(time.time()-t0,1);t0=time.time()
    CT.on=False;n=len(arms);g=x['gen'][:T];p=torch.tensor([x['prompt_ids']],device=dev);gt=torch.tensor(g,device=dev);N=len(g);nc=min(chk,N);full=model(input_ids=torch.cat([p,gt[None,:nc-1]],1),use_cache=False,logits_to_keep=nc).logits[0].float().log_softmax(-1);lap('own forward')
    o=model(input_ids=p,use_cache=True,logits_to_keep=1);c=o.past_key_values;lg=o.logits[:,-1].float().expand(n,-1);del o;gen=torch.Generator(dev).manual_seed(seed);CT.st={j:Layer(k,c.get_recurrent_state(j,state_idx=0),G,cn['w'][k],cn['U'][k],p.shape[1],gen) for k,j in enumerate(rec)};B=widen(c,n,N,rec);lap('prompt, start codes')
    kl,nll,top=(torch.zeros(n,N,device=dev) for _ in range(3));ref=torch.zeros(nc,device=dev);CT.on=True;ev=[]
    try:
        for t in range(N):
            l=lg.log_softmax(-1);e=l[:1];kl[:,t]=(e.exp()*(e-l)).sum(-1);nll[:,t]=-l.index_select(1,gt[t:t+1])[:,0];a=l.argmax(-1);top[:,t]=(a==a[:1]).float()
            if t<nc: ref[t]=(full[t].exp()*(full[t]-l[0])).sum()
            if t==nc-1: full=None
            if t+1==N: break
            CT.ev=ev if t%64==63 else None;lg=model(input_ids=gt[t:t+1].expand(n,1),past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float()
    finally: CT.on=False;CT.ev=None
    lap('steps');k=len(ev)//len(rec)
    if k: tm['of a step, ms: state']=round(sum(a.elapsed_time(b) for a,b in ev)/k,1)
    tm['of a step, ms: all']=round(1e3*tm['steps']/max(1,N-1),1);CT.st={};del B,c;return kl,nll,top,ref,tm
def warm_(G,cn,dev,j=5):
    """compiled against eager on random states of the run's own shapes: casts dropped by the compiler would show as unrounded scales in every value"""
    global EACH,FOLD
    if os.environ.get('EAGER') or dev.type!='cuda': return 'eager'
    t=time.time();g=torch.Generator(dev).manual_seed(7);R=lambda *s:torch.randn(*s,device=dev,generator=g);w=cn['w'][j].to(dev);U=cn['U'][j].to(dev).contiguous();psi=psi32(j,dev);C=(torch.compile(each,dynamic=False),torch.compile(fold,dynamic=False));E=[];n0=torch.tensor(37,device=dev)
    for G_ in G:
        n=G_.n;M=(R(n,H,K,6)@R(n,H,6,V))*.1+R(n,H,K,V)*.05;M=enc(M,w,G_.qm,G_.L,phase(n0-1,psi),*G_.draws(g),U,G_.ko)[0];P,Q=fp8(R(n,H,8,K)*.05),fp8(R(n,H,8,V))
        for i in range(2):
            y=(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H,device=dev,generator=g)),torch.rand(n,1,H,device=dev,generator=g).bfloat16())
            for do in((None,) if G_.rule=='1' else(False,True)):
                d=G_.draws(g) if do is not False else(None,None);a,b=((f[0](M,P,Q,*y,w,G_.qm,G_.L,psi,n0,*d,U,G_.ko) if do is None else f[1](M,*y,w,G_.qm,G_.L,psi,n0,*d,U,do,G_.ko,M*.99,torch.full((n,H),.97,device=dev))) for f in((each,fold),C))
                for p,q in zip(a[:-1],b[:-1]): E.append(float(((p-q).abs()>1e-5*p.abs().amax()).float().mean()))
                assert (a[-1] is None)==(b[-1] is None)
            M=a[0]
    bad=max(E);assert bad<3e-3,('the compiled step differs from the eager one',E);EACH,FOLD=C;return f'compiled = eager but for {bad:.1e} of the values at most ({time.time()-t:.0f} s)'
def warm(*a):
    try: return warm_(*a)
    except Exception as e: import traceback;traceback.print_exc();return f'WARNING: compile failed or differs, this run goes on EAGER (same numbers, slower): {str(e)[:300]}'
def load(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda',use_kernels=False,attn_implementation='sdpa').eval()
def replay(n):
    t0=time.time();J=json.load(open(A_+f'E-0191/specs/{n}.json'));out=A_+f'E-0194/b/{n}.jsonl.kl.npz';assert not os.path.exists(out),out;model=load(J['model']);m=patch(model);rec=[x.layer_idx for x in m];dev=model.device;cn=const();assert len(rec)==24==len(cn['w']) and m[0].num_v_heads==H and m[0].head_v_dim==m[0].head_k_dim==128
    G=groups(J['arms'],dev);arms=['exact']+[a for g in G for a in g.names];T=J['T'];print('model',round(time.time()-t0),'s;',len(arms),'rows',arms,flush=True);print(warm(G,cn,dev),flush=True);X=[]
    for i,x in enumerate(J['rows']):
        torch.cuda.reset_peak_memory_stats();kl,nll,top,ref,tm=text(model,rec,x,arms,G,cn,T,x.get('seed',0)*1000+i);kl,nll,top,ref=(y.cpu().numpy() for y in(kl,nll,top,ref));X.append((kl,nll,top,ref));r=float(ref.mean())
        print(x['rid'],'prompt',len(x['prompt_ids']),'tokens',kl.shape[1],'| CHECK exact row against the model\'s own forward, 256 tokens: KL %.5f (largest %.4f)'%(r,ref.max()),'| s',tm,'| peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);print('  KL m nats a token',dict(zip(arms,(1e3*kl.mean(1)).round(3).tolist())),flush=True);assert r<RM,('exact row is not the model',r)
        torch.cuda.empty_cache()
    L=max(k[0].shape[1] for k in X);f=lambda i,l:np.stack([np.pad(k[i],[(0,0)]*(k[i].ndim-1)+[(0,l-k[i].shape[-1])],constant_values=np.nan) for k in X]);np.savez_compressed(out,kl=f(0,L),nll=f(1,L).astype(np.float16),top=f(2,L).astype(np.float16),ref=f(3,256),rids=[x['rid'] for x in J['rows']],names=np.array([json.dumps(arms)]*len(X)));print('[hy394] DONE',round(time.time()-t0),'s',flush=True)
def chk(ok,s): print(('ok   ' if ok else 'FAIL ')+s,flush=True);assert ok,s
ALL=['exact']+[f'{k}{b}/{r}' for r in '19' for b in W for k in 'nsrzg']+['d2/1','d2/9','n4/1+','s3/9+']
def test():
    """the batched rows against one arm alone written the slow way (dense queue replay), rounding rules, bits formats; the engine itself: test373.py"""
    torch.manual_seed(0);x=torch.randn(4000)*torch.randn(4000).exp();chk(torch.equal(hf(x.abs()),x.abs().clamp(5.96e-8,65504).half().float()) and torch.equal(bf(x),x.bfloat16().float()),'FP16, BF16 by bits = casts')
    y=torch.randn(50,128);s=y.abs().amax(-1,keepdim=True)/448;chk(torch.equal(fp8(y),(y/s).clamp(-448,448).to(torch.float8_e4m3fn).float()*s) and torch.equal(fp8(torch.zeros(2,8)),torch.zeros(2,8)),'FP8 by bits = cast')
    w=.5+torch.rand(H,K);X=(torch.randn(1,H,K,6)@torch.randn(1,H,6,V))*.3+torch.randn(1,H,K,V)*.2;d=phase(torch.tensor(9),psi32(3,'cpu'));o=lambda n,U=None:(lambda g:enc(X,w,g.qm,g.L,d,U if g.L[2] else None,U if g.L[4] else None,torch.zeros(H,K,8)))(Grp('1',[n+'/1'],'cpu'))[0][0]
    for b in W:
        n=o(f'n{b}');h=o(f's{b}',torch.full((1,H,K,V),.5));m=torch.stack([o(f's{b}',torch.rand(1,H,K,V)) for _ in range(16)]);q=lambda e:float(e.norm()/X.norm());e1,e2,e3=q(n-X[0]),q(m[0]-X[0]),q(m.mean(0)-X[0]);chk(float((h!=n).float().mean())<1e-3 and 1<e2/e1<2 and (b<4 or e3<1.6*e2/4),f'{b} bit: draw .5 = nearest; error nearest {e1:.4f} stochastic {e2:.4f}, mean of 16 draws {e3:.4f}')
    e1,e2=q(o('n2')-X[0]),q(o('d2')-X[0]);print(f'     2 bit, one encode: nearest without dither {e1:.4f}, engine dither {e2:.4f}')
    # closed loop: all arms in one batch against each arm alone, and rule 1 / 9 against a dense replay
    G=groups(ALL,'cpu');U=torch.randn(H,K,8)*.2;S=X.clone();L=Layer(3,S,G,w,U,1000,torch.Generator().manual_seed(1));orig=lambda q,k,v,g,beta,initial_state,output_final_state:ref_rule(q,k,v,g,beta,initial_state);names=['exact']+[a for g in G for a in g.names];st={n:None for n in names};D={}
    kq,qq=torch.randn(20,1,1,16,K).bfloat16(),torch.randn(20,1,1,16,K).bfloat16();vv,gg,bb=torch.randn(20,1,1,H,V).bfloat16()*.5,torch.log(1-.1*torch.rand(20,1,1,H)),torch.rand(20,1,1,H).bfloat16()
    for a in ('n6/1','d2/1','n4/9','d2/9'): i=[(g,g.names.index(a),k) for k,g in enumerate(G) if a in g.names][0];D[a]=dict(M=L.M[i[2]][i[1]].clone(),q=[],i=i,one=Grp(a[3],[a],'cpu'),t=8)
    N=len(names);mx=0.;e6=[]
    for t in range(20):
        O=L.step(orig,*(z[t].expand(N,*z[t].shape[1:]) for z in(qq,kq,vv,gg,bb)),{});q,k,v,a,b=(z[0] for z in heads(qq[t],kq[t],vv[t],gg[t],bb[t]));bk=b[:,None]*k;adv=lambda T,v,k=k,a=a,bk=bk:a[:,None,None]*(T-bk[:,:,None]*(k[:,:,None]*T).sum(1,keepdim=True))+(bk[:,:,None]*v[:,None] if v is not None else 0)
        for n,z in D.items():
            g=z['one'];co=lambda T:enc(T[None],w,g.qm,g.L,phase(torch.tensor(z['t']),psi32(3,'cpu')),None,None,U)[0][0]
            if n[3]=='1':
                Q=sum((p[:,:,None]*u[:,None] for p,u in z['q']),torch.zeros_like(z['M']));r=(q[:,:,None]*adv(z['M']+Q,v)).sum(1);A=adv(z['M'],None);P=[(a[:,None]*(p-(p*k).sum(-1,keepdim=True)*bk),u) for p,u in z['q']];Rr=[(fp8(p),u) for p,u in P];r=r+sum(((((f-p)*q).sum(-1,keepdim=True)*u) for (p,u),(f,_) in zip(P,Rr)),torch.zeros_like(r))
                if len(Rr)==8: A=A+Rr[0][0][:,:,None]*Rr[0][1][:,None];Rr=Rr[1:]
                z['M']=co(A);z['t']+=1;z['q']=Rr+[(fp8(bk),fp8(v))]
            else:
                T=z['M']
                for av,vf in z['q']: T=av(T,vf)
                r=(q[:,:,None]*adv(T,v)).sum(1)
                if len(z['q'])==8: z['M']=co(adv(T,v));z['q']=[];z['t']+=1
                else: z['q'].append((adv,fp8(v,True)))
            i=z['i'];M=L.M[i[2]][i[1]];T=z['M']
            for av,vf in (z['q'] if n[3]=='9' else []): T=av(T,vf)
            e6.append(float(((M-T).abs()>1e-4*T.abs().amax()).float().mean()));mx=max(mx,float((O[names.index(n),0].float()-r).norm()/r.norm()))
    chk(mx<8e-3 and max(e6)<1e-2,f'20 writes, rules 1 and 9 in the batch against a slow replay of one arm: reads differ by {mx:.1e} (BF16 reads), values of the state on another level {max(e6):.1e}');f=lambda n:[L.M[k][g.names.index(n)] for k,g in enumerate(G) if n in g.names][0]
    tgate();chk(torch.equal(f('n4/1'),f('n4/1+')) and not torch.equal(f('s3/9'),f('s3/9+')),'duplicate: nearest equal, stochastic with draws of its own');S1=[f'{n}' for n in names[1:] if not torch.isfinite(f(n)).all()];chk(not S1,'all finite');E=L.S0[0];print('     |state - exact| / |exact| after 20 writes',{n:round(float((tot(L,G,n)-E).norm()/E.norm()),4) for n in names[1:]});print('TEST PASS')
def tgate():
    """gate against a loop written apart: stall, threshold, all else nearest; 4 and 2 bit"""
    torch.manual_seed(5);w=.5+torch.rand(H,K);d=phase(torch.tensor(9),psi32(3,'cpu'))
    for b in(4,2):
        G=Grp('1',[f'{k}{b}/1' for k in 'nszg'],'cpu');B=(torch.randn(1,H,K,6)@torch.randn(1,H,6,V))*.3+torch.randn(1,H,K,V)*.2;U=torch.rand(3,H,K,V);Z=lambda X,old=None,a=None:enc(X.expand(4,-1,-1,-1),w,G.qm,G.L,d,U if b>2 else None,U if b==2 else None,torch.zeros(H,K,8),G.ko,old,a)[0]
        M=Z(B);chk(torch.equal(M[0],M[2]) and torch.equal(M[0],M[3]) and not torch.equal(M[0],M[1]),f'{b} bit, first encode: z, g = nearest, s not');a=torch.rand(4,H)*.3+.7;X=M[0]*.985+.12*torch.randn(H,K,V);O=Z(X[None],M,a);n=O[0]
        # levels of the new grid read off the nearest row's own output: value / smallest step of its column is not needed, only which entries moved
        q=lambda x,sp:(torch.round(x/sp).clamp(-7,7) if b==4 else torch.where(x>=0,1.,-1.)*torch.where((x/sp).abs()>=2,3.,1.))
        wb=w[...,None]
        if b==4: r_=hf((X.abs().mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt());near=lambda y:torch.round(y).clamp(-7,7);c=refit(X[None],wb,r_[None],torch.tensor(7.),near)[0]
        else: r_=hf((X.abs().unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1);c=refit(X[None],wb,r_[None],3.,lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.))[0]
        sp=r_*c;st=1 if b==4 else 2;lost=q(M[0],sp)==q(X,sp);p=((X-M[0])/sp).abs()/st
        for i,k in((2,'z'),(3,'g')):
            on=lost&((k=='z')|(p>(1-a[i][:,None,None])/2));want=torch.where(on,O[1]*0+sp*((torch.floor(X/sp+U[i-1]).clamp(-7,7)) if b==4 else ((X/sp+3)*.5+U[i-1]).floor().clamp(0,3)*2-3),n);bad=float(((want-O[i]).abs()>1e-4*sp.abs()).float().mean());chk(bad<2e-3,f'{b} bit {k}: stochastic on {float(on.float().mean()):.3f} of the entries, stalled {float(lost.float().mean()):.3f}, moved off nearest {float((O[i]!=n).float().mean()):.4f}, differs from the loop {bad:.1e}')
def tot(L,G,n): k,g=[(k,g) for k,g in enumerate(G) if n in g.names][0];i=g.names.index(n);return L.M[k][i]+(L.P[k][i].transpose(-1,-2)@L.Q[k][i] if g.rule=='1' else 0)
def ref_rule(q,k,v,g,b,S):
    q,k,v,a,b=heads(q,k,v,g,b);S=S*a[...,None,None];S=S+k[...,None]*((v-(S*k[...,None]).sum(-2))*b[...,None])[...,None,:];return (S*q[...,None]).sum(-2).bfloat16()[:,None],S
def testm():
    """a tiny random Qwen3.5: the patched step path's exact row and its KV buffers against the model's own forward"""
    from transformers import AutoConfig,AutoModelForCausalLM;import transformers
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    torch.manual_seed(0);c=Qwen3_5TextConfig(vocab_size=97,hidden_size=64,intermediate_size=64,num_hidden_layers=4,num_attention_heads=8,num_key_value_heads=2,head_dim=16,linear_num_key_heads=16,linear_num_value_heads=32,linear_key_head_dim=128,linear_value_head_dim=128,layer_types=['linear_attention']*3+['full_attention']);m=AutoModelForCausalLM.from_config(c,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    r=[x.layer_idx for x in patch(m)];cn=const();G=groups(['exact','n8/1','n2/9','n8/9','s6/1','n8/1+'],'cpu');arms=['exact']+[a for g in G for a in g.names];x=dict(prompt_ids=torch.randint(0,97,(40,)).tolist(),gen=torch.randint(0,97,(24,)).tolist());kl,nll,top,ref,tm=text(m,r,x,arms,G,cn,24,0,chk=20)
    print(transformers.__version__,'layers',r,'ref',float(ref.max()),dict(zip(arms,kl.mean(1).tolist())),tm);i=arms.index;chk(float(ref.abs().max())<2e-3 and kl.shape==(6,24) and bool(torch.isfinite(kl).all()) and torch.equal(kl[i('n8/1')],kl[i('n8/1+')]) and float(kl[i('n2/9')].mean())>float(kl[i('n8/9')].mean()),'exact row = own forward, duplicate equal, 2 bit worse than 8');print('TESTM PASS')
if __name__=='__main__': dict(replay=lambda:replay(sys.argv[2]),test=test,testm=testm)[sys.argv[1]]()
