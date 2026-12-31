"""price380.py price SPEC | test (container aqrl_e187; test = CPU, a tiny random Qwen3.5, under a minute). Step 380: stored-path price of every GatedDeltaNet state head of Qwen3.5-4B (24 layers x 32 heads) under nearest (n) and stochastic (s) last rounding, 8 6 4 3 2 bit, write rules 9 (once in 9) and 1 (every write), on calibration texts
HOW    1 forward a text from the prompt's exact state (price pass, graph kept), 1 backward a label draw: dJ/dread of every layer, J = sum of log p of labels drawn from the model itself
       2 ONE replay a text, LAY layers side by side: hy373.each / hy373.fold / Grp.start (the code whose KL step 373 measured) run in closed loop on the exact inputs q k v g beta of the forward, all 10 slots a rule; read error = read of the stored path - read of the exact recurrence; contracted with all draws, 9 writes at a time
OUT    E-0194/b/SPEC.jsonl.price.npz, layout as hy363p.py: rids, P_i; sp_i_d [layer, head, 0 n | 1 s, width, fold] rule 9, fold f = reads 9 f .. 9 f + 8 (f = 0: error of the start code); sp1_i_d the same sums under rule 1; sq1_i_d [layer, head, rounding, width] sum of squares of the single writes; red_i [rule 9 | 1, coherent | folds apart | writes apart, layer, head, rounding, width], mean over draws, nats a text (writes apart: rule 1 only, else nan)
       price = 1/2 (sum over folds)^2. By READ window, as hy363p: a window holds all error stored so far. price300.py cuts the same total by the WRITE at which an error is made: coherent is the same number, its 'squares apart' (I) is not
NOT the code of the measured KL
       reads are taken in FP32: hy373 stores both sums of rule 1 and the reads of every arm in BF16 (hy373.bf is the identity here); that floor does not depend on width or rounding rule, but it is in the measured KL
       inputs are the exact text's for every head (first order, one head at a time); in the KL run all 768 heads are coded at once and inputs drift
       draws: same rule (torch generator, own draws an arm, layer, head, element, write), other numbers
CHECKS (asserted) [gate] price pass against the model's own whole forward without a cache, KL a token <= 2e-3 | [read] exact recurrence against the module's own reads, relative <= 1e-3 | [zero] codec and FP8 switched off in hy373's own functions: read error <= 1e-2, price <= 1e-3 of 8-bit nearest's | [300] first text, 3 layers, 1,024 tokens (told at once, asserted after the file is written): price300.errors (its own encode, RSR walk off) on the same inputs and gradient, nearest once in 9 at 8 4 3 bit, FP8 scale of v left unrounded as there: read errors of the first 9 and first 90 reads within max(.05, 3 x what a start 1e-6 away does), size over all reads within 5 %; the prices are told beside, not gated: one closed loop is chaotic at ties. Beside it with RSR on
       price300's own FILES (out/f/p300_*) cannot be met: RSR on, 2 bit with dither, FP8 scale of v not rounded to FP16, reference run with KV at 4 bit, windows of 2,048 from token 2,048 / 4,096 / 6,144 with the state coded there, one label draw, other texts
env    LAY 4 (layers side by side, divides 24), KEEP 26 (GB on the card before the graph goes to the host), EAGER=1 no torch.compile, ROWS n first texts only, NO300=1"""
import copy,importlib,json,os,sys,time,numpy as np,torch
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);import hy373 as hy
from torch.utils.checkpoint import checkpoint
hy.bf=lambda x:x
A_,W,K,V,PER=hy.A_,hy.W,128,128,9;NM=[k+str(b) for k in 'ns' for b in W];RULES=('1','9')          # order of the groups as hy373.groups
class CP: on=False;j=0;X={};S={};Y={};GY={};inj={}
def patch(model):
    m=[x for x in model.modules() if type(x).__name__.endswith('GatedDeltaNet')];mod=importlib.import_module(type(m[0]).__module__);name='torch_chunk_gated_delta_rule';orig=getattr(mod,name);CP.rec=staticmethod(getattr(mod,'torch_recurrent_gated_delta_rule'))
    def rule(query,key,value,g,beta,initial_state=None,output_final_state=False,**kw):
        if not CP.on: return orig(query,key,value,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,**kw)
        j=CP.j;S0=initial_state.detach().float().clone();CP.X[j]=[x.detach()[0].clone() for x in(query,key,value,g,beta)];CP.S[j]=S0
        f=lambda q,k,v,g,b:orig(q.float(),k,v,g=g,beta=b,initial_state=S0,output_final_state=False,**kw)[0]          # FP32 reads, cast below as the function itself does
        y=checkpoint(f,query,key,value,g,beta,use_reentrant=False) if torch.is_grad_enabled() else f(query,key,value,g,beta);CP.Y[j]=y.detach()[0]
        if j in CP.inj: y=y+CP.inj[j][None]
        if y.requires_grad: y.register_hook(lambda gy:CP.GY.setdefault(j,[]).append(gy[0].to(query.dtype).cpu()))
        return y.to(query.dtype),initial_state                                          # a dummy: the cache copies it onto itself (hy373.patch)
    setattr(mod,name,rule)
    for x in m: x.register_forward_pre_hook(lambda s,a:setattr(CP,'j',s.layer_idx))
    return m
def keeper(model,keep):
    """hy363p.keeper: what the backward pass needs stays on the card up to keep GB"""
    w={p.untyped_storage().data_ptr() for p in list(model.parameters())+list(model.buffers())}
    def pack(x): return (x,None) if x.device.type!='cuda' or x.untyped_storage().data_ptr() in w or torch.cuda.memory_allocated()<keep*2**30 else (x.cpu(),x.device)
    return torch.autograd.graph.saved_tensors_hooks(pack,lambda q:q[0] if q[1] is None else q[0].to(q[1]))
def grads(model,rec,x,T,nd,seed,keep):
    """(the text is cut by up to 7 tokens so that prompt + text is a multiple of 8: the backward of the masked attention refuses other strides, r5030) -> D: inputs, start states, reads, dJ/dread [draw][T, 32, V] by layer; prompt length; KL gate; labels"""
    dev=model.device;p=torch.tensor([x['prompt_ids']],device=dev);P=p.shape[1];g=x['gen'][:T];g=torch.tensor(g[:len(g)-(P+len(g))%8],device=dev);n=len(g);CP.on=False;CP.X,CP.S,CP.Y,CP.GY={},{},{},{}
    with torch.no_grad(): own=model.model(input_ids=torch.cat([p,g[None]],1),use_cache=False).last_hidden_state[0,P:].clone();c=model.model(input_ids=p,use_cache=True).past_key_values
    x['_cache']=copy.deepcopy(c) if x.get('_keep') else None;CP.on=True
    with torch.enable_grad(),keeper(model,keep): e=model.get_input_embeddings()(g[None]).detach().requires_grad_(True);h=model.model(inputs_embeds=e,past_key_values=c,use_cache=True).last_hidden_state
    CP.on=False;gen=torch.Generator(dev).manual_seed(1000*seed);Wf=model.lm_head.weight.float();gh=torch.zeros(nd,n,h.shape[-1],device=dev);kl=0.;Y=[]
    with torch.no_grad():
        for a in range(0,n,256):
            b=min(n,a+256);l=model.lm_head(h[0,a:b]).float().log_softmax(-1);o=model.lm_head(own[a:b]).float().log_softmax(-1);kl=kl+(o.exp()*(o-l)).sum();q=l.exp();y=torch.multinomial(q,nd,replacement=True,generator=gen);Y.append(y);gh[:,a:b]=Wf[y.T]-(q@Wf)[None]          # d sum log p(y) / d hidden, by hand: the logits are never kept
    gh[:,n-1]=0;del Wf,own,l,o,q;gate=float(kl)/n
    for d in range(nd): torch.autograd.grad(h,e,grad_outputs=gh[d][None].to(h.dtype),retain_graph=d<nd-1)
    assert all(len(CP.GY[j])==nd for j in rec);D=dict(X=[CP.X[j] for j in rec],S=[CP.S[j] for j in rec],Y=[CP.Y[j] for j in rec],GY=[torch.stack(CP.GY[j]) for j in rec]);CP.X,CP.S,CP.Y,CP.GY={},{},{},{};return D,P,gate,torch.cat(Y)
# ---------------------------------------------------------------- the replay
def exact(E,q,k,v,g,b): q,k,v,a,b=hy.heads(q,k,v,g,b);bk=b[...,None]*k;T=a[...,None,None]*(E-bk[...,None]*(k[...,None]*E).sum(-2,keepdim=True));o=(q*bk).sum(-1,keepdim=True)*v+(q[...,None]*T).sum(-2);return T+bk[...,None]*v[...,None,:],o
class FN: each,fold=hy.each,hy.fold;ready=False
def setup(ls,D,cn,P,dev):
    """layers side by side = more heads: hy373's functions take any head count through hy373.H"""
    hy.H=32*len(ls);c=lambda z:torch.cat(list(z)).to(dev);X=[torch.cat([D['X'][l][i] for l in ls],1).to(dev)[:,None,None] for i in range(5)];S=torch.cat([D['S'][l] for l in ls],1).to(dev);G=[hy.Grp(r,[f'{a}/{r}' for a in NM],dev) for r in RULES]
    return X,S,G,(c(cn['w'][l] for l in ls),c(hy.psi32(l,dev) for l in ls),c(cn['U'][l] for l in ls).contiguous()),torch.tensor(-(-P//128),device=dev)
def replay(ls,D,cn,P,gen,each,fold,upto=None,keep=False):
    """-> sp [rule, draw, head, 10 slots, folds], sq (single writes squared), rms [rule, slot] of the read error, relative rest of the exact reads; slots in the order NM, rules as RULES"""
    dev=gen.device;X,S,G,(w,psi,U),t0=setup(ls,D,cn,P,dev);h=hy.H;T=len(X[0]) if upto is None else upto;gy=torch.cat([D['GY'][l] for l in ls],2).to(dev);nd=len(gy);Y=torch.cat([D['Y'][l] for l in ls],1);n=len(NM);ix=[torch.tensor([g.names.index(f'{a}/{r}') for a in NM],device=dev) for g,r in zip(G,RULES)]
    M=[g.start(S,w,psi,t0-1,gen) for g in G];Pq=torch.zeros(n,h,8,K,device=dev);Qq=torch.zeros(n,h,8,V,device=dev);E=S;sp=torch.zeros(2,nd,h,n,T//PER+1,device=dev);sq=torch.zeros(2,nd,h,n,device=dev,dtype=torch.float64);rms=torch.zeros(2,n,device=dev,dtype=torch.float64);buf=torch.zeros(PER,2,n,h,V,device=dev);z=torch.zeros(2,h,device=dev,dtype=torch.float64);t1,t9=t0.clone(),t0.clone();R=[]
    for t in range(T):
        y1=[x[t] for x in X];y=[x.expand(n,*x.shape[1:]) for x in y1];f=t%PER==PER-1;E,oe=exact(E,*y1)
        M[0],Pq,Qq,o1,_=each(M[0],Pq,Qq,*y,w,G[0].qm,G[0].L,psi,t1,*G[0].draws(gen),U);M[1],o9,_=fold(M[1],*y,w,G[1].qm,G[1].L,psi,t9,*(G[1].draws(gen) if f else (None,None)),U,f)
        buf[t%PER,0]=(o1-oe)[ix[0]];buf[t%PER,1]=(o9-oe)[ix[1]];r=Y[t].to(dev);z[0]+=(oe[0]-r).square().sum(-1);z[1]+=r.square().sum(-1);t1=t1+1
        if f: t9=t9+1
        if f or t==T-1:
            a=t//PER*PER;m=t+1-a;b=buf[:m];s=torch.einsum('dthv,trnhv->rdhnt',gy[:,a:t+1].float(),b);sp[...,t//PER]=s.sum(-1);sq+=s.double().square().sum(-1);rms+=b.double().square().sum((0,3,4))
            if keep: R.append(b.clone())
    return sp,sq,(rms/(T*h*V)).sqrt(),(z[0].view(len(ls),32).sum(-1)/z[1].view(len(ls),32).sum(-1)).sqrt(),torch.cat(R) if keep else None
def warm(ls,D,cn,P,dev):
    """compiled against eager, one write at a time from the same state (as hy373.warm_), on the run's own inputs"""
    if os.environ.get('EAGER') or dev.type!='cuda': return 'eager'
    t_=time.time()
    try:
        X,S,G,(w,psi,U),t0=setup(ls,D,cn,P,dev);n=len(NM);C=(torch.compile(hy.each,dynamic=False),torch.compile(hy.fold,dynamic=False));g=torch.Generator(dev).manual_seed(7);M=[q.start(S,w,psi,t0-1,g) for q in G];Pq=torch.zeros(n,hy.H,8,K,device=dev);Qq=torch.zeros(n,hy.H,8,V,device=dev);E=[]
        def cmp(a,b):
            for p,q in zip(a[:-1],b[:-1]): E.append(float(((p-q).abs()>1e-5*p.abs().amax()).float().mean()))
        for t in range(18):
            y=[x[t].expand(n,*x.shape[2:]) for x in X];f=t%PER==PER-1;d=G[0].draws(g);a,b=(q(M[0],Pq,Qq,*y,w,G[0].qm,G[0].L,psi,t0+t,*d,U) for q in(hy.each,C[0]));cmp(a,b);M[0],Pq,Qq=a[:3]
            d=G[1].draws(g) if f else(None,None);a,b=(q(M[1],*y,w,G[1].qm,G[1].L,psi,t0+t//PER,*d,U,f) for q in(hy.fold,C[1]));cmp(a,b);M[1]=a[0]
        assert max(E)<3e-3,('compiled differs from eager',max(E));FN.each,FN.fold=C;return f'compiled = eager but for {max(E):.1e} of the values at most ({time.time()-t_:.0f} s)'
    except Exception as e: import traceback;traceback.print_exc();return f'WARNING: compile failed or differs, EAGER from here (same numbers, slower): {str(e)[:300]}'
def zero(ls,D,cn,P,dev,upto=None):
    """no-code slot: hy373's own each / fold with codec and FP8 as identity must give the exact reads"""
    upto=upto or min(270,len(D['X'][0][0]));g=lambda:torch.Generator(dev).manual_seed(5);r=replay(ls,D,cn,P,g(),hy.each,hy.fold,upto);k=hy.enc,hy.fp8;hy.enc,hy.fp8=(lambda X,*a:(X,None)),(lambda x,half=False:x)
    try: z=replay(ls,D,cn,P,g(),hy.each,hy.fold,upto)
    finally: hy.enc,hy.fp8=k
    q=lambda y:.5*y[0].double().sum(-1).square().mean(1).sum(1);e,p=(z[2]/r[2][:,:1]).max(),(q(z)/q(r)[:,:1]).max();print(f'[zero] nothing coded, {upto} writes: read error / that of 8-bit nearest {float(e):.1e}, price / its price {float(p):.1e} (largest of all slots, both rules)',flush=True);assert e<=1e-2 and p<=1e-3,'the recursion itself is not exact'
def rank(a,b): r=lambda x:np.argsort(np.argsort(x));return float(np.corrcoef(r(a),r(b))[0,1])
def load300():
    for a,b in dict(NOCOMPILE='1',PLAN='none',KVC='KIVI179',KREF='4',KVSIGN='1',STATE='1').items(): os.environ[a]=b
    av,sys.argv=sys.argv,sys.argv[:1]
    try: return importlib.import_module('price300')
    finally: sys.argv=av
def by300(M3,l,D,P,dev,rsr):
    """price300.errors on this text's inputs -> read error [T, width in the order W, 32, V]: its write errors carried by the exact recurrence, as in price300.py cpu"""
    B,C,Q,PP=M3.B,M3.C,M3.Q,M3.P;hy.H=32;C.tt=torch.tensor([-(-P//128)],device=dev);C.const=Q.Const(dev=dev);c,t0=PP.consts(l,32);q,k,v,a,b=hy.heads(*(x.to(dev)[:,None] for x in D['X'][l]));S=D['S'][l][0].to(dev);T=len(q);R=torch.zeros(T,5,32,V,device=dev);Z=[torch.zeros_like(S) for _ in W];o=B.rsr
    def put(t,i,e):
        if t: Z[i]=B.adv(Z[i],k[t-1],0*v[t-1],a[t-1],b[t-1]);R[t-1,W.index(B.W[i])]=(q[t-1][:,None]@Z[i])[:,0]
        Z[i]=Z[i]+e
    if not rsr: B.rsr=lambda e0,dl,G,Cc,U:torch.zeros_like(e0,dtype=torch.bool)
    try: M3.errors(c,t0,S,(k,v,a,b),put)
    finally: B.rsr=o
    return R
def check300(ls,D,cn,P,dev,n=1024):
    """layers ls, first n tokens: price300.errors (RSR off) against our nearest once in 9, read by read. The closed loop is chaotic at ties: a start 1e-6 away already moves single errors and prices (row 'noise'), so equality is asked read by read early on and in size, not of one price -> error text or None"""
    M3=load300();t=time.time();n=min(n,len(D['X'][0][0]));E=dict(D,X=[[y[:n] for y in x] for x in D['X']],GY=[y[:,:n] for y in D['GY']],Y=[y[:n] for y in D['Y']]);N=dict(E,S=[y*(1+1e-6*torch.randn(y.shape,device=y.device,generator=torch.Generator(y.device).manual_seed(3))) for y in E['S']]);f8=hy.fp8;H={};A={}
    def ours(l,D_,g):
        hy.fp8=g
        try: return replay([l],D_,cn,P,torch.Generator(dev).manual_seed(1),hy.each,hy.fold,keep=True)[4][:,1,:5]
        finally: hy.fp8=f8
    un=lambda x,half=False:f8(x)
    for l in ls:
        gy=D['GY'][l][:,:n].to(dev).float();R=dict(ours=ours(l,E,f8),unrounded=ours(l,E,un),noise=ours(l,N,un),off=by300(M3,l,E,P,dev,False),on=by300(M3,l,E,P,dev,True))
        for k,x in R.items(): A.setdefault(k,[]).append((.5*torch.einsum('dthv,tnhv->dhn',gy,x).double().square().mean(0)).cpu().numpy())
        q=lambda a,b,s:((R[a][s]-R[b][s]).square().sum((0,2,3),dtype=torch.float64)/R[b][s].square().sum((0,2,3),dtype=torch.float64)).sqrt().cpu().numpy();z=lambda k:R[k].square().sum((0,2,3),dtype=torch.float64).sqrt().cpu().numpy()
        for k,v in dict(d1=q('off','unrounded',slice(0,9)),d10=q('off','unrounded',slice(0,90)),n1=q('noise','unrounded',slice(0,9)),n10=q('noise','unrounded',slice(0,90)),size=z('off')/z('ours')).items(): H.setdefault(k,[]).append(v)
    H={k:np.stack(v) for k,v in H.items()};A={k:np.concatenate(v) for k,v in A.items()};T_=lambda a,b:np.round(A[a].sum(0)/A[b].sum(0),3).tolist();f=lambda x:np.round(x,4).tolist()
    print(f"[300] layers {list(ls)}, {n} tokens, 8 6 4 3 2 bit (2 bit: dither against none, not comparable). READ ERRORS price300 - ours with v's FP8 scale unrounded as there, relative: first 9 reads {f(H['d1'].max(0))}, first 90 {f(H['d10'].max(0))} | ours started 1e-6 away: {f(H['n1'].max(0))}, {f(H['n10'].max(0))} | size price300 / ours {f(H['size'].mean(0))}\n      POOLED PRICE price300 / ours {T_('off','ours')}, / ours unrounded {T_('off','unrounded')}, noise run / ours unrounded {T_('noise','unrounded')}, rank over {len(A['ours'])} heads {[round(rank(A['off'][:,i],A['ours'][:,i]),3) for i in range(5)]} | RSR on / off in price300 {T_('on','off')} | {time.time()-t:.0f} s",flush=True)
    bad=[W[i] for i in(0,2,3) if (H['d1'][:,i]>np.maximum(.05,3*H['n1'][:,i])).any() or (H['d10'][:,i]>np.maximum(.05,3*H['n10'][:,i])).any() or (abs(H['size'][:,i]-1)>.05).any()];return f'price300 and hy373 are not the same code at {bad} bit' if bad else None
def reduce_(sp,sq):
    """[rule, draw, layer, head, slot, fold] -> red [9 | 1, kinds, layer, head, rounding, width]"""
    o=np.full((2,3,*sp.shape[2:4],2,5),np.nan)
    for a,r in((0,1),(1,0)):
        x=sp[r].astype(np.float64);o[a,0]=(.5*x.sum(-1)**2).mean(0).reshape(*o.shape[2:]);o[a,1]=(.5*np.einsum('...f,...f->...',x,x)).mean(0).reshape(*o.shape[2:])
    o[1,2]=(.5*sq[0]).mean(0).reshape(*o.shape[2:]);return o
def one(model,rec,x,cn,T,nd,lay,keep):
    """one text -> sp, sq (numpy), P, D"""
    dev=model.device;t0=time.time();D,P,gate,_=grads(model,rec,x,T,nd,x.get('seed',0),keep);n=len(D['X'][0][0]);pk=torch.cuda.max_memory_allocated()/2**30 if dev.type=='cuda' else 0;print(f"{x['rid']} prompt {P} tokens {n} [gate] own whole forward against price pass, KL a token {gate:.1e}",flush=True);assert gate<=2e-3,'price pass is not the model'
    if dev.type=='cuda': torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    t1=time.time();L=len(rec);assert L%lay==0
    if not FN.ready: print('[compile]',warm(range(lay),D,cn,P,dev),flush=True);zero(range(lay),D,cn,P,dev);FN.ready=True
    t2=time.time();gen=torch.Generator(dev).manual_seed(x.get('seed',0)*1000+1);SP,SQ,RM,rest=[],[],[],[]
    for a in range(0,L,lay):
        ls=range(a,a+lay);sp,sq,rm,z,_=replay(ls,D,cn,P,gen,FN.each,FN.fold);u=lambda y:y.unflatten(2,(lay,32)).cpu().numpy();SP.append(u(sp));SQ.append(u(sq));RM.append(rm.cpu().numpy());rest.append(z)
    rest=float(torch.cat(rest).max());sp,sq=np.concatenate(SP,2),np.concatenate(SQ,2);assert np.isfinite(sp).all();print(f'[read] exact recurrence against the module, largest of the layers {rest:.1e}',flush=True);assert rest<=1e-3
    t3=time.time();print(f"[time] {x['rid']}: forward, {nd} backward {t1-t0:.0f} s, compile and zero check {t2-t1:.0f} s, replay {t3-t2:.0f} s | peak GB {pk:.1f}, then {torch.cuda.max_memory_allocated()/2**30 if pk else 0:.1f}",flush=True)
    return sp,sq,P,D
def price(name):
    t0=time.time();J=json.load(open(A_+f'E-0191/specs/{name}.json'));out=A_+f'E-0194/b/{name}.jsonl.price.npz';assert not os.path.exists(out),out;E=os.environ.get;model=hy.load(J['model']).requires_grad_(False);m=patch(model);rec=[x.layer_idx for x in m];cn=hy.const();assert len(rec)==24==len(cn['w']) and m[0].num_v_heads==32 and m[0].head_v_dim==m[0].head_k_dim==128 and J['T']>=1024
    X=J['rows'][:int(E('ROWS') or 0) or None];nd=J['draws'];O={};R=[];bad=None;print('model',round(time.time()-t0),'s;',len(X),'texts,',nd,'draws',flush=True);f=lambda v:' '.join(f'{x:.3f}' for x in v)
    for i,x in enumerate(X):
        torch.cuda.reset_peak_memory_stats();sp,sq,P,D=one(model,rec,x,cn,J['T'],nd,int(E('LAY') or 4),float(E('KEEP') or 26));r=reduce_(sp,sq);O[f'red_{i}']=r;O[f'P_{i}']=P;R.append(r)
        for d in range(nd):
            s=lambda z:z[d].reshape(24,32,2,5,*z.shape[4:]).astype(np.float32);O[f'sp_{i}_{d}'],O[f'sp1_{i}_{d}'],O[f'sq1_{i}_{d}']=s(sp[1]),s(sp[0]),s(sq[0])
        for a,q in((0,'once in 9'),(1,'every write')): u=r[a].sum((1,2));print(f"  {x['rid']} {q}: nearest, nats a token {f(u[0,0]/len(x['gen'][:J['T']]))} | stochastic / nearest at 8 6 4 3 2 bit: coherent {f(u[0,1]/u[0,0])}, folds apart {f(u[1,1]/u[1,0])}"+(f', writes apart {f(u[2,1]/u[2,0])}' if a else ''),flush=True)
        if not i and not E('NO300'): bad=check300((2,11,20),D,cn,P,model.device)
        del D;torch.cuda.empty_cache()
    np.savez(out,rids=[x['rid'] for x in X],**O)
    for a,q in((0,'once in 9'),(1,'every write')): u=sum(R)[a].sum((1,2));print('POOLED',q,'stochastic / nearest: coherent',f(u[0,1]/u[0,0]),'| folds apart',f(u[1,1]/u[1,0]))
    assert bad is None,(bad,'the file is written, the check failed')
    print('[price380] DONE',round(time.time()-t0),'s',flush=True)
def test():
    """tiny random Qwen3.5 in FP32: hook, gradient by finite differences, replay = hy373.Layer.step arm by arm, layers side by side = alone, zero slot, price300 on the same inputs"""
    from transformers import AutoModelForCausalLM;from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    torch.manual_seed(0);c=Qwen3_5TextConfig(vocab_size=97,hidden_size=64,intermediate_size=64,num_hidden_layers=3,num_attention_heads=8,num_key_value_heads=2,head_dim=16,linear_num_key_heads=16,linear_num_value_heads=32,linear_key_head_dim=128,linear_value_head_dim=128,layer_types=['linear_attention','full_attention','linear_attention']);model=AutoModelForCausalLM.from_config(c,dtype=torch.float32,attn_implementation='sdpa').eval().requires_grad_(False);rec=[x.layer_idx for x in patch(model)];cn=hy.const();T=int(os.environ.get('TT',46));x=dict(rid='tiny',prompt_ids=torch.randint(0,97,(150,)).tolist(),gen=torch.randint(0,97,(T,)).tolist(),_keep=1,seed=3);nd=2
    D,P,gate,Y=grads(model,rec,x,T,nd,3,26);hy.chk(gate<1e-5 and rec==[0,2],f'layers {rec}, own whole forward = price pass, KL {gate:.1e}')
    def J(inj): CP.on=True;CP.inj=inj;h=model.model(input_ids=torch.tensor([x['gen']]),past_key_values=copy.deepcopy(x['_cache']),use_cache=True).last_hidden_state;CP.on=False;CP.inj={};return model.lm_head(h)[0].double().log_softmax(-1).gather(-1,Y)[:-1].sum(0)
    E=[]
    for i,j in enumerate(rec):
        d=torch.randn(T,32,V)*D['Y'][i].std();a=(J({j:.01*d})-J({j:-.01*d}))/.02;b=(D['GY'][i].float()*d).sum((1,2,3));E.append(float(((a-b).abs()/b.abs().clamp_min(.1*b.abs().max())).max()))
    hy.chk(max(E)<.03,f'dJ/dread against central differences of J, both draws and layers: {[round(e,4) for e in E]}')
    for l in(0,1):
        G=torch.Generator().manual_seed(11);sp,sq,rm,z,R=replay([l],D,cn,P,G,hy.each,hy.fold,keep=True);hy.H=32;arms=['exact']+[f'{a}/{r}' for r in RULES for a in NM];gr=hy.groups(arms,'cpu');names=['exact']+[a for g in gr for a in g.names];Q=hy.Layer(l,D['S'][l],gr,cn['w'][l],cn['U'][l],P,torch.Generator().manual_seed(11));e=0.
        for t in range(T):
            o=Q.step(CP.rec,*(y[t][None,None].expand(len(names),1,*y.shape[1:]).float() for y in D['X'][l]),dict(use_qk_l2norm_in_kernel=True))[:,0]
            for k,r in enumerate(RULES): q=torch.stack([o[names.index(f'{a}/{r}')] for a in NM])-o[:1];e=max(e,float((q-R[t,k]).abs().max()/o[0].abs().max()))
        s=torch.einsum('dthv,trnhv->rdhnt',D['GY'][l].float(),R);hy.chk(e<2e-5 and float(z.max())<1e-5,f'layer {l}: read errors of all 20 arms = hy373.Layer.step, same draws, to {e:.1e} of the read; exact reads = the module to {float(z.max()):.1e}');hy.chk(float((s.sum(-1)-sp.sum(-1)).abs().max())<1e-4*float(sp.sum(-1).abs().max()) and float((s.double().square().sum(-1)-sq).abs().max())<1e-4*float(sq.max()),'sums over folds and single squares')
    g=lambda:torch.Generator().manual_seed(1);a=replay([0,1],D,cn,P,g(),hy.each,hy.fold)[0];b=torch.cat([replay([l],D,cn,P,g(),hy.each,hy.fold)[0] for l in(0,1)],2);hy.chk(float((a[...,:5,:]-b[...,:5,:]).abs().max())<1e-3*float(b[...,:5,:].abs().max()),'two layers side by side = each alone (nearest)');zero([0,1],D,cn,P,torch.device('cpu'),T)
    load300().B.rsr=load300().P.walk;bad=check300((0,1),D,cn,P,torch.device('cpu'));hy.chk(bad is None,bad or 'price300 on the same inputs')
    sp,sq,_,_=one(model,rec,dict(x,_keep=0),cn,T,nd,2,26);r=reduce_(sp,sq);hy.chk(r.shape==(2,3,2,32,2,5) and np.isfinite(r[:,:2]).all() and np.isfinite(r[1,2]).all(),'whole path, shapes');print('TEST PASS')
if __name__=='__main__': dict(price=lambda:price(sys.argv[2]),test=test)[sys.argv[1]]()
