"""hy377.py (container aqrl_e187; step 377): Qwen3.5-4B (GatedDeltaNet, 24 layers x 32 state heads), KL to the uncompressed state when every state head FOLLOWS A GRADUAL SCHEDULE of widths (8 > 6 > 4 > 3 > 2, arm X's own cuts), one state codec a row. hy373.py = the same with one width for the whole state; its text loop, model patch, KV buffers, number formats, refit, row walk are imported, not copied.
usage  replay SPEC   (CPU tests: test377.py)
SPEC   E-0191/specs/SPEC.json (mk377.py): model, T, arms [names], rows [{rid, prompt_ids, gen, cuts [[n, [[width, [heads 0 .. 767]], ..]], ..], w0? (width of all heads at the prompt's end, 8), seed?}]; n = tokens cached; the cut stands between write n and write n + 1, so it is first felt by the read of write n + 1 = kl[n - prompt + 1]
ARM    'exact' or <code>/<rule>[+]      rule 1 = the matrix is coded again at EVERY write, 9 = once in 9 (fold) | + = a second copy of the row
       code   8 6 4 3 bit      2 bit
       P      nearest          nearest                          = hy373's n (rivals' code)
       Q      nearest          quad dither                      = n, d
       D      nearest + RSR    quad dither                      = r, d
       N      nearest + RSR    nearest                          = r, n
       R      nearest + RSR    nearest + RSR, NO dither         = r with the phase put to 0 (new)
       O      nearest + RSR    quad dither + RSR                = r (arm O = X with b = c = 0)
       X      as O, plus arm X's write correction (rule 1 only) constants U8z U6z U4z U3z U2z (joint187.py), kern183._b2: x <- x + clamp(b (am - m) + c (x - am), +- .5 level gap / dither unit: lim KAP |r c|), lim 2 at 2 bit, else 1; scales are fitted to the x before it; no correction for a write whose rounded matrix would carry <d1, x> > 1.05 |x|^2
       U      nearest, NEVER CUT (stays at w0)                  the uncut reference
A CUT  as the engine (cut365.py for rule 1, cut346.py for rule 9): the head's matrix is decoded and coded ONCE at the new width with the codec's own 2-bit form, NO RSR and NO correction in that encode; several steps of a head at one token = one encode at the last width
       rule 1: phase of the stored codes (writes - 1), queue of 8 pairs unchanged; the head takes the constants b, c of the new width from its next write on
       rule 9: the waiting writes are folded in first, phase + 1 if there were any, and the head's count of waiting writes starts at 0: heads cut at different tokens fold at different tokens from then on, each with a phase of its own
       n = prompt: the state is coded at 8 bit once, then cut (two encodes), as state159b.convert at a prompt's end
NOT the engine, beside what hy373.py says
       KV stays exact BF16; the cuts of KV that the plan makes in the same queue are only in the spec's 'tab'. So this is the state's own share of the loss under the joint plan
       rule 9 rows follow arm X's table, which was priced for writes at every token; the engine's fold arm G has a plan of its own
       P = the PM-KVQ rivals' code as they run it in the tables: arm Op, joint371.py, no quad dither at 2 bit. (hy373.py's note names the dithered d2 for the rivals: that is not what joint371.py says of N A H I.) N and R are no engine arms
       R's level without dither at an exact tie (|y| = 2) is the upper one, N's the outer one
HOW    a row's heads have mixed widths, so scales and levels of both kinds are computed for all heads and chosen by mask (same operations, in hy373's order: a head held at one width gives hy373's bits, test377.py). Rule 9: the folding heads of a token are known from the schedule, their indices lie on the card before the loop, padded to 4 8 16 32 by repeating one, so shapes stay few. No host sync a token but at cuts
OUT    E-0194/b/SPEC.jsonl.kl.npz: hy373's arrays (kl nll top [text, arm, token], ref, rids, names) + wbar [text, token] = mean state width the schedule holds, plen. LAST LINE '[hy377] DONE'
env    EAGER=1: no torch.compile"""
import json,os,re,sys,time,numpy as np,torch
import hy373 as Y
A_,K,V,H,LAM,W=Y.A_,Y.K,Y.V,Y.H,Y.LAM,Y.W;hf,bf,fp8,phase=Y.hf,Y.bf,Y.fp8,Y.phase;KAP,TAU=.5,.05;PAD=(4,8,16,32)
#          RSR wide, RSR 2 bit, dither's formula at 2 bit, dither on
CODE=dict(P=(0,0,0,0),Q=(0,0,1,1),U=(0,0,0,0),D=(1,0,1,1),N=(1,0,0,0),R=(1,1,1,0),O=(1,1,1,1),X=(1,1,1,1));ORDER='PQUDNROX'
RX=re.compile(r'^([PQUDNROX])/([19])(\+?)$')
# ---------------------------------------------------------------- the codec, widths mixed over heads
def enc(X,w,two,qm,form,dith,d,a,Ur,rs2,cor,nx):
    """X [n, h, K, V] -> decoded codes, walk inputs of the rows a: (none if Ur is None). two, qm [n, h, 1, 1] width of the head; form, dith, rs2 [n, 1, 1, 1] of the row; d [h, K, V] phase; cor [nx, h, K, V] = write correction before its cap, for the last nx rows"""
    wb=w[...,None];m=X.abs();r=torch.where(two,hf((m.unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1),hf((m.mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt()))
    nr=lambda y,tw,q:torch.where(tw,torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.),torch.maximum(torch.minimum(torch.round(y),q),-q))
    c=Y.refit(X,wb,r,qm,lambda y:nr(y,two,qm));sp=r*c;tf=two&form;D=d*dith
    lev=lambda q,s:sp[s]*torch.where(tf[s],(q-2*D[s]).clamp(-3,3),q)
    near=lambda x,s:torch.where(tf[s],(2*torch.floor((x/sp[s]+2*D[s])*.5)+1).clamp(-3,3),nr(x/r[s]/c[s],two[s],qm[s]))
    al=slice(None)
    if nx:
        s=slice(X.shape[0]-nx,None);x=X[s];cap=torch.where(two[s],2.,1.)*KAP*sp[s].abs();dx=torch.maximum(torch.minimum(cor,cap),-cap);d1=lev(near(x+dx,s),s);hit=(d1*x).sum((-2,-1),keepdim=True)>(1+TAU)*(x*x).sum((-2,-1),keepdim=True);X=torch.cat([X[:X.shape[0]-nx],x+torch.where(hit,0.,1.)*dx])
    z=near(X,al);o=lev(z,al)
    if Ur is None: return o,None
    s=slice(a,None);e0=o[s]-X[s];za=z[s]+torch.where(two[s],2.,1.)*torch.where((e0<0)==(sp[s]>0),1.,-1.);dl=lev(za,s)-o[s];e1=e0+dl;Q=e1*e1-e0*e0;ok=(za.abs()<=qm[s])&(sp[s]!=0)&(e0!=0)&(rs2[s]|~two[s])
    return o,(e0,dl,torch.where(ok,2*LAM*dl,0.),torch.where(ok,Q.clamp_min(0)+LAM*Q*(Ur*Ur).sum(-1)[...,None],1.))
def each(M,P,U,q,k,v,g,b,w,two,qm,form,dith,rs2,psi,t,a,Ur,bh,ch,nx):
    """rule 1, = hy373.each with enc above; bh, ch [h, 1, 1] constants of the head's width now"""
    q,k,v,x2,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=x2[...,None]*(q-c[...,None]*k);x2=x2[...,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=fp8(Ap);Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    X=A+R[...,0,:,None]*U[...,0,None,:];s=X.shape[0]-nx;cor=bh*(A[s:]-M[s:])+ch*(X[s:]-A[s:]) if nx else None
    M,ex=enc(X,w,two,qm,form,dith,phase(t,psi),a,Ur,rs2,cor,nx);return M,torch.cat([R[...,1:,:],fp8(bk)[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v)[...,None,:]],-2),o,ex
def adv(T,q,k,v,g,b,do):
    """rule 9, every write: the total through the write in hand; do [h, 1] = heads that fold now (their own v exact)"""
    q,k,v,a,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;kT=(k[...,None]*T).sum(-2,keepdim=True);T=a[...,None,None]*(T-bk[...,None]*kT);o=bf((q*bk).sum(-1,keepdim=True)*v+(q[...,None]*T).sum(-2));return T+bk[...,None]*torch.where(do,v,fp8(v,True))[...,None,:],o
def encf(T,w,two,qm,form,dith,rs2,psi,t,a,Ur): return enc(T,w,two,qm,form,dith,phase(t,psi),a,Ur,rs2,None,0)      # rule 9, the folding heads; t [h, 1, 1]
FN=dict(each=each,adv=adv,encf=encf)
# ---------------------------------------------------------------- arms in batch order
class Grp:
    def __init__(s,rule,names,dev):
        s.rule=rule;s.names=sorted(names,key=lambda n:(ORDER.index(n[0]),n));s.n=len(names);c=[CODE[n[0]] for n in s.names];s.a=sum(not x[0] for x in c);assert all(x[0] for x in c[s.a:]);s.nx=sum(n[0]=='X' for n in s.names);assert not(s.nx and rule=='9'),'the write correction is a rule of the write at every token'
        s.rs2,s.form,s.dith=(torch.tensor([x[i] for x in c],device=dev).view(-1,1,1,1) for i in(1,2,3));s.rs2,s.form,s.dith=s.rs2.bool(),s.form.bool(),s.dith.float();s.fo=[i for i,n in enumerate(s.names) if n[0]!='U'];s.dev=dev
    def rsr(s,M,ex,U):
        """M [n, h, K, V] <- the row walk's flips on the rows a:; U [h, K, 8]"""
        if ex is None or s.a==s.n: return M
        n=s.n-s.a;h=U.shape[0];fl=Y.walk(*(x.flatten(0,1) for x in ex),U[None].expand(n,-1,-1,-1).flatten(0,1)).view(n,h,K,V);return torch.cat([M[:s.a],M[s.a:]+ex[1]*fl])
def groups(arms,dev): assert arms.count('exact')==1 and len(set(arms))==len(arms) and all(a=='exact' or RX.match(a) for a in arms),arms;return [Grp(r,x,dev) for r in '19' for x in [[a for a in arms if a!='exact' and a.split('/')[1][0]==r]] if x]
def laws():
    """arm X's constants: width -> b, c [24, 32]"""
    o={}
    for w in W:
        f=f'E-0191/out/coef/U{w}z_cmp.npz';z=np.load((A_ if os.path.exists(A_+f) else Y.H_)+f);assert float(z['kap'])==KAP and float(z['tau'])==TAU and not z['ah'].any() and z['bh'].shape==(24,32),f;o[w]=np.stack([z['bh'],z['ch']],-1).astype(np.float32)
    return o
class CUR: cuts=[];w0=8;N=0;law=None      # of the text in hand
class Layer:
    """state of one GatedDeltaNet layer, all arms; takes the place of hy373.Layer in its text()"""
    def __init__(s,j,S,G,w,U,plen,gen=None):
        d=S.device;s.j=j;s.G=G;s.S0=S.float().clone();s.w=w.to(d);s.U=U.to(d).contiguous();s.psi=Y.psi32(j,d);t0=-(-plen//128);s.t1=torch.tensor(t0,device=d);s.ph=torch.full((H,),t0-1,device=d);s.fn=np.zeros(H,int);s.plen=plen;s.n=0;s.wd=np.full(H,CUR.w0) if np.isscalar(CUR.w0) else np.array(CUR.w0)[32*j:32*j+32].copy()
        s.cut={}
        for n,e in CUR.cuts:
            q=[(v,[h%32 for h in hs if h//32==j]) for v,hs in e];q=[(v,h) for v,h in q if h];assert n>=plen,('a cut inside the prompt',n,plen)
            if q: s.cut[n]=q
        x=torch.tensor(s.wd,device=d);s.two=[(x==2).expand(g.n,-1)[...,None,None].clone() for g in G];s.qm=[torch.tensor([3. if v==2 else 2.**(v-1)-1 for v in s.wd],dtype=torch.float32,device=d).expand(g.n,-1)[...,None,None].clone() for g in G]
        if any(g.nx for g in G): s.law={v:torch.tensor(q[j],device=d) for v,q in CUR.law.items()};s.bc=torch.stack([s.law[v][h] for h,v in enumerate(s.wd.tolist())])
        else: s.bc=torch.zeros(H,2,device=d)
        s.M=[enc(s.S0.expand(g.n,-1,-1,-1),s.w,s.two[i],s.qm[i],g.form,g.dith,phase(s.t1-1,s.psi),g.a,None,g.rs2,None,0)[0].clone() for i,g in enumerate(G)]
        s.P=[torch.zeros(g.n,H,8,K,device=d) if g.rule=='1' else None for g in G];s.Q=[torch.zeros(g.n,H,8,V,device=d) if g.rule=='1' else None for g in G];s.ix={}
        if any(g.rule=='9' for g in G):      # which heads fold together, over the whole text: index tensors before the loop
            f=s.fn.copy();key=set()
            for t in range(CUR.N):
                for v,h in s.cut.get(plen+t,[]): f[h]=0
                do=f==8;key.add(do.tobytes());f=np.where(do,0,f+1)
            for b in key: s.index(b,d)
    def index(s,b,d):
        do=np.frombuffer(b,bool);h=np.flatnonzero(do);m=next((p for p in PAD if p>=len(h)),0) if len(h) else 0;s.ix[b]=(torch.tensor(do.copy(),device=d)[:,None],torch.tensor(np.r_[h,np.full(m-len(h),h[0])],device=d) if m else None);return s.ix[b]
    def lower(s,ev):
        """the cuts of this layer at one token"""
        d=s.S0.device;h=[x for _,q in ev for x in q];v=[a for a,q in ev for _ in q];assert len(set(h))==len(h) and all(a<s.wd[x] for a,x in zip(v,h)),('a head goes down only',s.j,ev);hs=torch.tensor(h,device=d);two=torch.tensor([a==2 for a in v],device=d)[None,:,None,None];qm=torch.tensor([3. if a==2 else 2.**(a-1)-1 for a in v],dtype=torch.float32,device=d)[None,:,None,None];p9=s.ph[hs]+torch.tensor(s.fn[h]>0,device=d)
        for i,g in enumerate(s.G):
            if not g.fo: continue
            r=torch.tensor(g.fo,device=d);q=(r[:,None],hs[None]);t=s.t1-1 if g.rule=='1' else p9[:,None,None];n=len(g.fo)
            s.M[i][q]=enc(s.M[i][q],s.w[hs],two.expand(n,-1,-1,-1),qm.expand(n,-1,-1,-1),g.form[r],g.dith[r],phase(t,s.psi[hs]),0,None,g.rs2[r],None,0)[0];s.two[i][q]=two.expand(n,-1,-1,-1);s.qm[i][q]=qm.expand(n,-1,-1,-1)
        s.ph[hs]=p9;s.fn[h]=0;s.wd[h]=v
        if any(g.nx for g in s.G): s.bc[hs]=torch.stack([s.law[a][x] for a,x in zip(v,h)])
    def step(s,orig,q,k,v,g,b,kw):
        e=s.cut.get(s.plen+s.n)
        if e: s.lower(e)
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1;do=s.fn==8;B=do.tobytes()                # row 0 = the module's own function
        for i,G in enumerate(s.G):
            y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n
            if G.rule=='1': M,s.P[i],s.Q[i],o,ex=FN['each'](s.M[i],s.P[i],s.Q[i],*y,s.w,s.two[i],s.qm[i],G.form,G.dith,G.rs2,s.psi,s.t1,G.a,s.U if G.a<G.n else None,s.bc[:,0,None,None],s.bc[:,1,None,None],G.nx);s.M[i]=G.rsr(M,ex,s.U)
            else:
                dm,ix=s.ix.get(B) or s.index(B,s.S0.device);s.M[i],o=FN['adv'](s.M[i],*y,dm)
                if ix is not None:
                    U=s.U if len(ix)==H else s.U[ix];M,ex=FN['encf'](s.M[i][:,ix],s.w[ix],s.two[i][:,ix],s.qm[i][:,ix],G.form,G.dith,G.rs2,s.psi[ix],(s.ph[ix]+1)[:,None,None],G.a,U if G.a<G.n else None);T=s.M[i].clone();T[:,ix]=G.rsr(M,ex,U);s.M[i]=T
            O.append(o.to(O[0].dtype)[:,None])
        ix=(s.ix.get(B) or (None,None))[1]
        if ix is not None: s.ph[ix]=s.ph[ix]+1
        s.fn=np.where(do,0,s.fn+1);s.n+=1;s.t1+=1;return torch.cat(O)
def warm_(G,cn,law,dev,j=5):
    """compiled against eager on random states, widths mixed: all shapes of the run are compiled here"""
    if os.environ.get('EAGER') or dev.type!='cuda': return 'eager'
    t=time.time();g=torch.Generator(dev).manual_seed(7);R=lambda *s:torch.randn(*s,device=dev,generator=g);w=cn['w'][j].to(dev);U=cn['U'][j].to(dev).contiguous();psi=Y.psi32(j,dev);C={n:torch.compile(f,dynamic=False) for n,f in FN.items()};E=[];n0=torch.tensor(37,device=dev);wd=[W[h%5] for h in range(H)];bc=torch.stack([torch.tensor(law[v][j][h],device=dev) for h,v in enumerate(wd)]) if law else torch.zeros(H,2,device=dev)
    def cmp(n,*a):
        x,y=FN[n](*a),C[n](*a)
        for p,q in zip(x,y):
            if torch.is_tensor(p): E.append((float(((p-q).abs()>1e-5*p.abs().amax()).float().mean()),n))
        return x
    for G_ in G:
        n=G_.n;two=torch.tensor([v==2 for v in wd],device=dev).expand(n,-1)[...,None,None].clone();qm=torch.tensor([3. if v==2 else 2.**(v-1)-1 for v in wd],device=dev).expand(n,-1)[...,None,None].clone();Ur=U if G_.a<n else None;M=(R(n,H,K,6)@R(n,H,6,V))*.1+R(n,H,K,V)*.05;M=enc(M,w,two,qm,G_.form,G_.dith,phase(n0-1,psi),G_.a,None,G_.rs2,None,0)[0];P,Q=fp8(R(n,H,8,K)*.05),fp8(R(n,H,8,V))
        for i in range(2):
            y=(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H,device=dev,generator=g)),torch.rand(n,1,H,device=dev,generator=g).bfloat16())
            if G_.rule=='1': M=cmp('each',M,P,Q,*y,w,two,qm,G_.form,G_.dith,G_.rs2,psi,n0,G_.a,Ur,bc[:,0,None,None],bc[:,1,None,None],G_.nx)[0]
            else:
                M=cmp('adv',M,*y,torch.arange(H,device=dev)[:,None]%3==i)[0]
                for m in PAD: ix=torch.arange(m,device=dev)*(H//m);cmp('encf',M[:,ix],w[ix],two[:,ix],qm[:,ix],G_.form,G_.dith,G_.rs2,psi[ix],(n0+ix)[:,None,None],G_.a,None if Ur is None else (U if m==H else U[ix]))
    bad=max(E);assert bad[0]<3e-3,('the compiled step differs from the eager one',sorted(E)[-6:]);FN.update(C);return f'compiled = eager but for {bad[0]:.1e} of the values at most ({time.time()-t:.0f} s)'
def warm(*a):
    try: return warm_(*a)
    except Exception as e: import traceback;traceback.print_exc();return f'WARNING: compile failed or differs, this run goes on EAGER (same numbers, slower): {str(e)[:300]}'
def widths(x,N):
    """[N] mean width of the 768 heads at the read of every token (index as kl)"""
    s=np.full(768,x.get('w0',8)) if np.isscalar(x.get('w0',8)) else np.array(x['w0']);p=len(x['prompt_ids']);o=np.zeros(N);C=dict((n,e) for n,e in x['cuts']);seen=set(s.tolist());assert len(C)==len(x['cuts'])
    for t in range(N):
        for v,h in C.get(p+t-1,[]): assert (s[h]>v).all();s[h]=v;seen.add(v)
        o[t]=s.mean()
    return o,sorted(seen,reverse=True)
def text(model,rec,x,arms,G,cn,T,seed=0,**kw):
    """hy373.text with the scheduled layers: one text -> kl, nll, top, ref, times"""
    CUR.cuts=x['cuts'];CUR.w0=x.get('w0',8);CUR.N=min(T,len(x['gen']));old=Y.Layer;Y.Layer=Layer
    try: return Y.text(model,rec,x,arms,G,cn,T,seed,**kw)
    finally: Y.Layer=old
def replay(n):
    t0=time.time();J=json.load(open(A_+f'E-0191/specs/{n}.json'));out=A_+f'E-0194/b/{n}.jsonl.kl.npz';assert not os.path.exists(out),out;model=Y.load(J['model']);m=Y.patch(model);rec=[x.layer_idx for x in m];dev=model.device;cn=Y.const();assert len(rec)==24==len(cn['w']) and m[0].num_v_heads==H and m[0].head_v_dim==m[0].head_k_dim==128
    G=groups(J['arms'],dev);arms=['exact']+[a for g in G for a in g.names];T=J['T'];CUR.law=laws() if any(g.nx for g in G) else None;print('model',round(time.time()-t0),'s;',len(arms),'rows',arms,flush=True);print(warm(G,cn,CUR.law,dev),flush=True);X=[]
    for i,x in enumerate(J['rows']):
        N=min(T,len(x['gen']));wb,seen=widths(x,N);torch.cuda.reset_peak_memory_stats();kl,nll,top,ref,tm=text(model,rec,x,arms,G,cn,T,x.get('seed',0)*1000+i);kl,nll,top,ref=(y.cpu().numpy() for y in(kl,nll,top,ref));X.append((kl,nll,top,ref,wb));r=float(ref.mean())
        print(x['rid'],'prompt',len(x['prompt_ids']),'tokens',kl.shape[1],'| CHECK exact row against the model\'s own forward, 256 tokens: KL %.5f (largest %.4f)'%(r,ref.max()),'| s',tm,'| peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);print('  state widths entered',seen,'; mean width at the end of each quarter',[round(float(wb[min(N-1,N*q//4)]),2) for q in(1,2,3,4)],flush=True);print('  KL m nats a token',dict(zip(arms,(1e3*kl.mean(1)).round(3).tolist())),flush=True);assert r<Y.RM,('exact row is not the model',r)
        torch.cuda.empty_cache()
    L=max(k[0].shape[1] for k in X);f=lambda i,l:np.stack([np.pad(k[i],[(0,0)]*(k[i].ndim-1)+[(0,l-k[i].shape[-1])],constant_values=np.nan) for k in X]);np.savez_compressed(out,kl=f(0,L),nll=f(1,L).astype(np.float16),top=f(2,L).astype(np.float16),ref=f(3,256),wbar=f(4,L).astype(np.float32),plen=[len(x['prompt_ids']) for x in J['rows']],rids=[x['rid'] for x in J['rows']],names=np.array([json.dumps(arms)]*len(X)));print('[hy377] DONE',round(time.time()-t0),'s',flush=True)
if __name__=='__main__': dict(replay=lambda:replay(sys.argv[2]))[sys.argv[1]]()
