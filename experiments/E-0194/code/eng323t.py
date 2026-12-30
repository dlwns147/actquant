"""eng323t.py cpu | gpu [KEY]: tests of eng323.py (Falcon-H1)
cpu  (gs14cpu.sh; two small random falcon_h1 models: 256 x 128 heads with the gated norm, multipliers as in the 7B; 128 x 64 heads, two groups, no norm) 0 Triton kernels compile to PTX; the slot views hold codes as eng322c's pools do 1 uncompressed: Exact (the engine's own glue, exact stores) against the plain transformers forward
     2 against hy322n.py's replay: three texts x (fixed widths, changing plans) in one batch, FP32 and BF16, stored codes after folds, ledger = sol322c.check 3 serve: 3 rows, 1 row and a restart give the same file 4 compiled functions against plain, graphs
gpu  (one card of 44 GB; SPEC eng323t_KEY.json from mk323eng.py) COMPILED kernels and functions, PARITY uncompressed and against hy322n.py on 2 texts x 1,024 tokens with gradual plans, beside a repeat of the same path in another batch size; SPEED 48, 96, 128 rows at 5,500 cached tokens, draw, serve. LAST LINE '[eng323] DONE'"""
import json,os,shutil,sys,tempfile,time,types,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as C,eng322d as D,eng323 as N3,sol322c as S
from eng322ct import forced,kl,codes,kcode32
from eng322dt import report
class Exact(N3.Engine):
    """the engine with exact stores: no codec, no FP8 queue"""
    def __init__(s,*a,**k):
        super().__init__(*a,**k);s.X=torch.zeros(s.L,s.R*s.H,s.N,s.V,device=s.dev);s.kx=[torch.zeros(s.A,s.R*s.Hk,s.NB,C.SEG,s.D,device=s.dev) for _ in 'KV']
    def put(s,w,i,X): super().put(w,i,X);s.X.flatten(0,1)[i]=X
    def putkv(s,k,p,t): super().putkv(k,p,t);s.kx[k].flatten(0,2)[p]=t
    def admit(s,r,prompt,group,plan):
        lg=super().admit(r,prompt,group,plan);P=len(prompt);b=P//C.SEG
        for k in(0,1):
            for a in range(s.A): q=torch.arange(s.Hk,device=s.dev)+(a*s.R+r)*s.Hk;s.kx[k][a,r*s.Hk:(r+1)*s.Hk,b,:P%C.SEG]=s.rot(s.ring[k][q,:P%C.SEG],k,q)
        return lg
    def read(s,l,a): return torch.einsum('hn,hnv->hv',a,s.X[l])
    def wrote(s,l,z): u,la,_,_,B,_,_=z;s.X[l]=s.X[l]*la.exp().reshape(-1,1,1)+B.repeat_interleave(s.H//s.Gr,1).reshape(-1,s.N,1)*u.reshape(-1,1,s.V)
    def put_write(s,l,w): pass
    def queue(s): return False
    def kv(s,role,a,x):
        if role: return torch.einsum('ubqs,ubsd->ubqd',x,s.kx[1][a])
        return (torch.einsum('uqd,ubsd->ubqs',x,s.kx[0][a])*s.T[a].scaling).masked_fill(torch.arange(s.NB,device=s.dev)[:,None,None]>=s.nbr.repeat_interleave(s.Hk).view(-1,1,1,1),-torch.inf)
    def cache(s):
        q=torch.arange(s.A*s.R*s.Hk,device=s.dev);n=s.nt[q//s.Hk%s.R]
        for k,x in enumerate((s.ring[0][q,n%C.SEG],s.nv.flatten(0,2))): s.kx[k].flatten(0,1)[q,n//C.SEG,n%C.SEG]=s.rot(x[:,None],k,q)[:,0]
        return super().cache()
def reference(path,tmp,dev,dt):
    """hy322n.py's module with its model loaded once; run(rows, arms, T) -> logits [text][token, arm, vocabulary], decoded states of the last text"""
    f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'hy322n.py');t=open(f).read();t=t.replace("'cuda'","'cpu'") if dev=='cpu' else t
    H=types.ModuleType('ref323');H.__file__=f;exec(compile(t,f,'exec'),H.__dict__);H.A_=tmp+'/';[os.makedirs(f'{tmp}/{d}',exist_ok=True) for d in('E-0191/specs','E-0194/b')];model=H.load(path,dt);rec=[]
    def call(**k): o=model(**k);rec.append(o.logits[:,-1].cpu());return o
    H.load=lambda *a:call
    def run(rows,arms,T):
        model.set_attn_implementation('eager');rec.clear();json.dump(dict(model=path,T=T,rows=rows,arms={x['rid']:a for x,a in zip(rows,arms)}),open(tmp+'/E-0191/specs/t.json','w'));H.replay('t');o=[];i=0
        for x,a in zip(rows,arms): n=min(T,len(x['gen']));o.append(torch.stack([rec[i].expand(len(a),-1)]+rec[i+1:i+n]));i+=n
        assert i==len(rec);model.set_attn_implementation('sdpa');return o,{H.g.sl[j]:v for j,v in H.g.S.items()}
    model.set_attn_implementation('sdpa');return model,run
def fixed(g,a,b,T): return dict(state=[[l,h,a] for l in range(g['L']) for h in range(g['H'])],kv=[[x,r,h,b] for x in range(g['A']) for r in(0,1) for h in range(g['Hk'])],ev=[],reach=T)
def f3(v): return [f'{float(x):.1e}' for x in v]
# ---------------------------------------------------------------- cpu
def ptx():
    try:
        import triton;from triton.backends.compiler import GPUTarget;from triton.compiler.compiler import ASTSource,compile as tc
    except Exception as x: print('0 no ahead-of-time compile here:',repr(x)[:300]);return
    u,f,h,i='*u8','*fp32','*fp16','*i32';one=lambda fn,sig,const: tc(ASTSource(fn,sig,const),target=GPUTarget('cuda',89,32))
    for N,V,G2 in((256,128,4),(128,64,2)): one(N3._read,dict(W=u,A=f,SB=u,SR=h,SC=h,Y=f,base='i64'),dict(N=N,V=V,G2=G2))
    for Dk,Q,Q2 in((128,6,8),(64,4,4)):
        k=dict(NB=48,HK=2,Q_=Q,Q2=Q2,D_=Dk,SEG_=128);one(N3._score,dict(Q=f,KB=u,ST=h,NBR=i,WU=u,S=f,base='i64',scaling='fp32'),k);one(N3._mix,dict(A=f,KB=u,ST=h,NBR=i,WU=u,O=f,base='i64'),k)
    for N,V in((256,128),(128,64)): one(D._put,dict(SL=i,NU=u,NUS=f,ND=f,NB_=u,NBS=f,QU=u,QUS=f,QD=f,QB=u,QBS=f,HU=u,HUS=f,HD=f,HB=u,HBS=f,base='i64',gbase='i64'),dict(NH=2304,H=24,GR=1,V=V,VP=V,N=N))
    print('0 Triton kernels read, score, mix, put compile to PTX for heads 256 x 128 and 128 x 64',flush=True)
def views():
    """codes written through a view of one width come back, and those of a slot rewritten narrower"""
    n,N,V,k,Dk=5,256,128,7,64;S_,R_,K_,sb,sr,kb=N3.slots(n,N,V,4,Dk,k,'cpu');sc=torch.zeros(n,V,dtype=torch.float16)
    for w in C.SW:
        i=torch.tensor([3,1]);b,r,c=C.encode(torch.randn(2,N,V)*3,w);sb[w][i]=b;sr[w][i]=r;sc[i]=c;assert torch.equal(sb[w][i],b) and torch.equal(sr[w][i],r) and torch.equal(S_[3,:N*V*w//8],b[0].flatten()) and torch.equal(R_[1,:r[0].numel()],r[1].flatten())
        assert not S_[[0,2,4]].any() and not R_[[0,2,4]].any()
    for w in C.KW: b=torch.randint(0,256,(1,128,Dk*w//8),dtype=torch.uint8);kb[1][w][4:5]=b;assert torch.equal(K_[1][4,:128*Dk*w//8],b.flatten()) and not K_[0].any() and not K_[1][[3,5]].any()
    print('0 slot views: codes and scales of every width come back, neighbours untouched',flush=True)
BIG=dict(mamba_d_state=256,mamba_d_head=128,mamba_n_heads=4,mamba_d_ssm=512,mamba_n_groups=1,mamba_rms_norm=True,mamba_norm_before_gate=False,embedding_multiplier=5.656854249492381,lm_head_multiplier=.4,key_multiplier=.4,attention_in_multiplier=.9,attention_out_multiplier=.6,ssm_in_multiplier=.7,ssm_out_multiplier=.5,ssm_multipliers=[.6,.8,.7,.9,.6],mlp_multipliers=[.5,.3])
SMALL=dict(mamba_d_state=128,mamba_d_head=64,mamba_n_heads=6,mamba_d_ssm=384,mamba_n_groups=2,mamba_rms_norm=False,key_multiplier=.5,mlp_multipliers=[1.,1.],ssm_multipliers=[1.,1.,1.,1.,.5])
def tiny(tmp,over):
    from transformers import AutoConfig,AutoModelForCausalLM
    torch.manual_seed(0);cf=dict(num_hidden_layers=3,hidden_size=96,intermediate_size=192,num_attention_heads=6,num_key_value_heads=2,head_dim=64,vocab_size=101,mamba_d_conv=4,mamba_expand=2,mamba_chunk_size=32,rms_norm_eps=1e-5,eos_token_id=2,max_position_embeddings=4096,rope_parameters=dict(rope_type='default',rope_theta=1e11),**over);m=AutoModelForCausalLM.from_config(AutoConfig.for_model('falcon_h1',**cf))
    with torch.no_grad():
        for n,p in m.named_parameters():
            if n.endswith('proj.weight'): p.mul_(4)                     # a flat random model would show no error at all
            elif n.endswith('norm.weight') or n.endswith('dt_bias') or n.endswith('mamba.D'): p.mul_(1+.3*torch.randn_like(p))
        m.lm_head.weight.mul_(20);[l.mamba.dt_bias.sub_(3.) for l in m.model.layers]
    m.save_pretrained(tmp+'/m');os.makedirs(tmp+'/g');json.dump(dict(cf,model_type='falcon_h1'),open(tmp+'/g/config.json','w'));return tmp+'/m',tmp+'/g'
def one(name,over):
    tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng323_');z=(7,5,6)
    try:
        path,geo=tiny(tmp,over);g=S.geo(geo);rg=np.random.default_rng(0);T=280;rows=[dict(rid=f't{i}',prompt_ids=rg.integers(3,101,P).tolist(),gen=rg.integers(3,101,T).tolist()) for i,P in enumerate((300,171,100))]
        O=S.queue(g,np.sort(rg.lognormal(-14,2,(g['L'],g['H'],5)),-1),np.sort(rg.lognormal(-14,2,(g['A'],2,g['Hk'],3)),-1));arms=[]
        for x in rows: P=len(x['prompt_ids']);arms.append([dict(name='exact')]+[dict(p,name=n) for n,p in(('8/4',fixed(g,8,4,T)),('4/3',fixed(g,4,3,T)),('2/2',fixed(g,2,2,T)),('A',S.plan(g,O,P,T,.7*S.full(g,P+T))),('B',S.plan(g,O,P,T,.58*S.full(g,P+T))))])
        ev=[e for b in arms for a in b[4:] for e in a['ev']];print(name,{k:g[k] for k in('L','H','N','V','Gr','A','Hk','D')},'plans: state cuts, KV cuts',[[(sum(e[1]=='s' for e in a['ev']),sum(e[1]=='k' for e in a['ev'])) for a in b[4:]] for b in arms],'reach',[[a['reach'] for a in b[4:]] for b in arms],flush=True);assert any(e[1]=='s' for e in ev) and any(e[1]=='k' for e in ev)
        J=[(x,a) for x,b in zip(rows,arms) for a in b[1:]]
        for dt in(torch.float32,torch.bfloat16):
            model,run=reference(path,tmp,'cpu',dt)
            # 1
            e=Exact(model,geo,3,1024,False,z);got,_=forced(e,[(x,fixed(g,8,4,T)) for x in rows],T);full=torch.stack([model(input_ids=torch.tensor([x['prompt_ids']+x['gen'][:T-1]]),logits_to_keep=T).logits[0].float() for x in rows],1);d=float(kl(full,got).mean());print('1',name,dt,'uncompressed engine against the transformers forward, 3 rows x',T,'tokens: KL a token %.1e, largest logit difference / std %.1e'%(d,float((got-full).abs().max()/full.std())),flush=True);assert d<(1e-8 if dt==torch.float32 else 2e-2),d
            # 2
            ref,_=run(rows,arms,T);e=N3.Engine(model,geo,len(J),1024,False,z);got,mb=forced(e,J,T);R_=torch.cat([q[:,1:] for q in ref],1).float();X_=torch.cat([q[:,:1].expand(-1,5,-1) for q in ref],1).float();own=kl(X_,R_).mean(0);dif=kl(R_,got).mean(0);floor=float(kl(full,X_[:,::5]).mean())
            print('2',name,dt,'transformers step path (exact arm) against its own whole forward, KL a token %.1e'%floor)
            print('2',name,dt,'KL a token: hy322n arm against exact',f3(own),'\n    engine against exact',f3(kl(X_,got).mean(0)),'\n    engine against the hy322n arm',f3(dif),'largest share of the arm\'s own %.1e'%float((dif/own).max()),flush=True)
            al=[]
            for i in(3,8,12): e1=N3.Engine(model,geo,1,1024,False,z);o,_=forced(e1,[J[i]],T);al.append(float(kl(got[:,i:i+1],o).mean()))
            print('    a row in the batch of 15 against the same row alone, KL a token',f3(al),flush=True)
            for (x,a),b in zip(J,mb):
                if a['reach']==T: w=S.check(g,dict(a),len(x['prompt_ids']),T,0);assert abs(w-b)<1e-3,(a['name'],w,b)
            print('    ledger = sol322c.check for every plan that reaches the end',flush=True)
            if dt==torch.float32:
                assert float((dif/own).max())<3e-3 and max(al)<1e-6
                for t in(10,46,271):
                    _,st=run(rows[-1:],arms[-1:],t);e2=N3.Engine(model,geo,5,1024,False,z);kc=C.kcode;e2.ks=[q.float() for q in e2.ks];C.kcode=kcode32;forced(e2,J[-5:],t);C.kcode=kc;q=[codes(e2,st,l) for l in range(e2.L)];print('    KV scales in FP32 as hy322n keeps them, after',(t-1)//9,'folds: state codes that differ, by layer',f3(q),flush=True);assert max(q)<2e-2
                E32=N3.Engine(model,geo,3,1024,False,z),N3.Engine(model,geo,1,1024,False,z)
            else:
                e2=N3.Engine(model,geo,len(J),1024,False,z);kc=C.kcode;e2.ks=[q.float() for q in e2.ks];C.kcode=kcode32;o,_=forced(e2,J,T);C.kcode=kc;print('    engine with KV scales in FP32 as hy322n keeps them (the ledger charges FP16) against the hy322n arm',f3(kl(R_,o).mean(0)),flush=True);assert bool((dif<=(.1*own).clamp_min(3*floor)).all()),(dif,own,floor)
            # 4
            from torch._dynamo.utils import counters
            counters.clear();q=N3.Engine(model,geo,3,1024,'check',z);t0=time.time();forced(q,[J[i] for i in(1,4,9)],30);n=counters['stats']['unique_graphs'];assert report(q.diff,f'cpu {name} {dt}');print('4 graphs compiled',n,round(time.time()-t0),'s',flush=True);assert n<=40,n
        # 3
        rw=[]
        for i in range(7): P=int(rg.integers(90,330));mx=[40,200,150,9,170,260,120][i];cap=(.58 if i%2 else .7)*S.full(g,P+mx);rw.append(dict(id=f'q{i}',prompt_ids=rg.integers(3,101,P).tolist(),seed=i,max=mx,cap=cap,plan=S.plan(g,O,P,mx,cap)))
        x=rw[4];P=len(x['prompt_ids']);x['cap']=g['L']*g['H']*g['sb'][2]+g['win']+P//128*g['A']*g['Hk']*sum(g['kb'][2])+1;x['plan']=S.plan(g,O,P,x['max'],x['cap']);J2=dict(stop=[2],samp=dict(temperature=.6,top_p=.95),rows=rw);o=[]
        for i,e in enumerate(E32): D.serve(e,J2,f'{tmp}/o{i}',str);o.append({q['id']:q for q in map(json.loads,open(f'{tmp}/o{i}'))})
        b=open(tmp+'/o0','rb').read();k=b.index(b'\n')+1;open(tmp+'/o2','wb').write(b[:k+50]);D.serve(E32[0],J2,tmp+'/o2',str);q2=[]
        for l in open(tmp+'/o2'):
            try: q2.append(json.loads(l))
            except ValueError: pass
        print('3',name,'serve',{i:(q['n'],q['reason'],round(q['bytes']/q['cap'],3)) for i,q in o[0].items()});assert o[0]==o[1]=={q['id']:q for q in q2} and len(q2)==7;print('  records the same in 3 rows, 1 row and after a restart with a cut line',flush=True)
    finally: shutil.rmtree(tmp)
def cpu():
    ptx();views();one('7B-like',BIG);one('Tiny-like',SMALL);print('PASS cpu\nDONE',flush=True)
# ---------------------------------------------------------------- gpu
def kernels():
    torch.manual_seed(0);dev='cuda';ok=True;rb=lambda *a:torch.randint(0,256,a,dtype=torch.uint8,device=dev);rh=lambda *a:torch.randn(a,device=dev).half();f=lambda *a:torch.randn(a,device=dev)
    def line(name,a,b,tol):
        nonlocal ok;m=b.isfinite();q=float((a.float()[m]-b.float()[m]).abs().max()/b.float()[m].abs().max());g=q<tol and torch.equal(m,a.isfinite());ok&=g;print('COMPILED',name,'kernel against torch: largest difference / largest value %.1e'%q,'' if g else 'FAIL',flush=True)
    for H,N,V,Q,Q2,Dk in((24,256,128,6,8,128),(24,128,64,4,4,64)):
        G2=V//32;R,Hk,NB=5,2,7;U=R*Hk;k=2*U*NB;n=H*7;S_,R_,K_,sb,sr,kb=N3.slots(n,N,V,G2,Dk,k,dev);S_.random_(0,256);R_.copy_(rh(*R_.shape).abs());[x.random_(0,256) for x in K_];sc=rh(n,V);wm=torch.tensor([0,2,3,4,6,8],dtype=torch.uint8,device=dev)[torch.randint(0,6,(H*3,),device=dev)];a=f(H*3,N);y=torch.empty(H*3,V,device=dev);t=f'{N} x {V}, D {Dk}:'
        N3._read[(H*3,)](wm,a,S_,R_,sc,y,H*4,N=N,V=V,G2=G2);line(t+' read',y,D.read_ref(sb,sr,sc,wm,a,H*4),1e-5)
        st=[torch.stack([f(k,*z),torch.rand(k,*z,device=dev)*.1],-1).half() for z in((1,Dk),(128,1))];wu=torch.tensor([2,3,4],dtype=torch.uint8,device=dev)[torch.randint(0,3,(U,),device=dev)];nbr=torch.randint(0,NB+1,(R,),dtype=torch.int32,device=dev);q=f(U,Q,Dk);A=torch.rand(U,NB,Q,128,device=dev);kw=dict(NB=NB,HK=Hk,Q_=Q,Q2=Q2,D_=Dk,SEG_=128)
        x,z=torch.empty(U,NB,Q,128,device=dev),torch.empty(U,NB,Q,128,device=dev);N3._score[(U*NB,)](q,K_[0],st[0],nbr,wu,x,U*NB,.0884,**kw);D.score_ref(q,kb[0],st[0],nbr,wu,z,U*NB,.0884,NB,Hk);line(t+' score',x,z,1e-5)
        x,z=torch.empty(U,NB,Q,Dk,device=dev),torch.empty(U,NB,Q,Dk,device=dev);N3._mix[(U*NB,)](A,K_[1],st[1],nbr,wu,x,U*NB,**kw);D.mix_ref(A,kb[1],st[1],nbr,wu,z,U*NB,NB,Hk);line(t+' mix',x,z,1e-5)
        Gr,L=1,3;m=L*R*H;mg=L*R*Gr;slot=torch.tensor([0,7,8,9,3],dtype=torch.int32,device=dev);new=(rb(R*H,V),f(R*H),f(R*H),rb(R*Gr,N),f(R*Gr));store=[rb(m,8,V),f(m,8),f(m,8),rb(mg,8,N),f(mg,8),rb(m,V),f(m),f(m),rb(mg,N),f(mg)];other=[x.clone() for x in store]
        D._put[(R*H+R*Gr,)](slot,*new,*store,R*H,R*Gr,NH=R*H,H=H,GR=Gr,V=V,VP=V,N=N);D.put_ref(slot,*new,*other,R*H,R*Gr,H,Gr);g=all(torch.equal(a_,b_) for a_,b_ in zip(store,other));ok&=g;print('COMPILED',t,'put kernel against torch','equal' if g else 'FAIL',flush=True)
    print('COMPILED kernels','PASS' if ok else 'FAIL',flush=True);return ok
def ready(e,J,T):
    """rows admitted from the spec, then put by hand at about T cached tokens with the widths their plan has there, writes in the queue staggered (the arithmetic is a real step's, the values are not)"""
    for r in range(e.R):
        x=J['rows'][r%len(J['rows'])];e.admit(r,x['prompt_ids'],x['id'],x['plan'])
        for t,c,*u in x['plan']['ev']:
            if t>T-len(x['prompt_ids']): break
            if c=='s': e.sw[u[0],r,u[1]]=u[2]
            else: e.kw[u[0],u[1],r,u[2]]=u[3]
        e.n[r]=T+7*r%128;e.pend[r]=r%9
    e.tw=e.sw.copy();e.lists(True,True)
def speed(model,J,R,T,table):
    from torch.profiler import profile,ProfilerActivity as PA
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();b0=torch.cuda.memory_allocated();e=N3.Engine(model,J['model'],R,T+600,True);t=time.time();ready(e,J,T);ad=(time.time()-t)/R;tok=[100]*R
    for _ in range(30): lg=e.step(tok)
    torch.cuda.synchronize();t=time.time()
    for _ in range(63): e.step(tok)
    torch.cuda.synchronize();ms=(time.time()-t)/63*1e3;u=torch.rand(R,dtype=torch.float64,device='cuda');t=time.time()
    for _ in range(10): C.draw(lg,u,J['samp'])
    dr=(time.time()-t)*100
    with profile(activities=[PA.CPU,PA.CUDA]) as p:
        torch.cuda.synchronize();t=time.time()
        for _ in range(9): e.step(tok)
        torch.cuda.synchronize();w=(time.time()-t)*1e6
    ev=sorted((k.time_range.start,k.time_range.end) for k in p.events() if str(k.device_type).endswith('CUDA') and not k.is_user_annotation);b=0;z=-1
    for a,c in ev:
        if c>z: b+=c-max(a,z);z=c
    print(f'SPEED eng323 rows {R} at {T} cached tokens: {ms:.1f} ms a step + draw {dr:.1f} ms, {R/(ms+dr)*1e3:.0f} tok/s, {len(ev)/9:.0f} GPU operations a step, GPU work {b/9e3:.1f} ms a step, busy {b/w:.2f} (profiled step {w/9e3:.1f} ms), admission {ad:.2f} s a row; peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}, model {b0/2**30:.1f}, a row {e.rowb/1e6:.0f} MB at room for {T+600} tokens, its ledger {np.mean([e.ledger(r) for r in range(R)])/1e6:.0f} MB',flush=True)
    if table: print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=25,max_name_column_width=60));print(p.key_averages().table(sort_by='self_cpu_time_total',row_limit=20,max_name_column_width=60),flush=True)
@torch.no_grad()
def gpu(key='h1r7'):
    good=kernels();assert good,'a kernel differs from its torch function: nothing else is worth running';tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng323_')
    try:
        J=json.load(open(C.A_+f'E-0191/specs/eng323t_{key}.json'));path=J['model'];rows=J['parity'];T=min(len(x['gen']) for x in rows);PL=[dict(x['plan'],name='J') for x in rows];pair=list(zip(rows,PL));room=max(len(x['prompt_ids']) for x in rows)+T;model,run=reference(path,tmp,'cuda',torch.bfloat16)
        f=lambda a,b:torch.cat([kl(a[i:i+128].cuda(),b[i:i+128].cuda()).cpu() for i in range(0,len(a),128)])
        # uncompressed: the transformers forward, its own step path, the engine with exact stores
        full=torch.stack([model(input_ids=torch.tensor([x['prompt_ids']+x['gen'][:T-1]],device='cuda'),logits_to_keep=T).logits[0].cpu() for x in rows],1);e0=dict(name='exact');r1,_=run(rows,[[e0,p] for p in PL],T);ex=torch.stack([q[:,0] for q in r1],1);ref=torch.stack([q[:,1] for q in r1],1)
        e=Exact(model,path,2,room,False);got,_=forced(e,[(x,fixed(e.g,8,4,T)) for x in rows],T);del e;torch.cuda.empty_cache();noise,d,d2=f(full,ex).mean(0),f(full,got).mean(0),f(ex,got).mean(0);ok=bool((d<=(2*noise).clamp_min(2e-3)).all());good&=ok
        print('PARITY uncompressed, 2 texts x',T,'tokens, KL a token: engine against the transformers forward',f3(d),'| transformers step path against its forward',f3(noise),'| engine against the step path',f3(d2),'PASS' if ok else 'FAIL',flush=True);del full,got
        # gradual plans: hy322n, hy322n again in a batch of 5, the engine plain and compiled
        r2,_=run(rows,[[e0,p,p,e0,p] for p in PL],T);rp=torch.stack([q[:,1] for q in r2],1);del r1,r2;own,rep=f(ex,ref).mean(0),f(ref,rp).mean(0)
        for cp in(False,True):
            e=N3.Engine(model,path,2,room,cp);t=time.time();got,mb=forced(e,pair,T);b=f(ex,got).mean(0);x=f(ref,got);d=x.mean(0);r=b/own;w=[S.check(e.g,p,len(q['prompt_ids']),T,0) for q,p in pair if p['reach']==T];led=len(w)==2 and max(abs(p-q) for p,q in zip(w,mb))<1;ok=bool(((r-1).abs()<.1).all() and (d<=torch.maximum(3*rep,.1*own)).all()) and led;good&=ok
            print('PARITY','compiled' if cp else 'plain','gradual plans, events',[len(p['ev']) for p in PL],'KL a token against exact: hy322n',f3(own),'engine',f3(b),'ratio',[round(float(q),3) for q in r],'| engine against hy322n',f3(d),'first 64 tokens',f3(x[:64].mean(0)),'| hy322n against itself in another batch size',f3(rep),'| ledger',mb,'sol322c',w,round(time.time()-t),'s','PASS' if ok else 'FAIL',flush=True);del e;torch.cuda.empty_cache()
        del ref,rp,ex,got
        e=N3.Engine(model,path,2,room,'check');forced(e,pair,40);good&=report(e.diff,'model');del e
        for R in(48,96,128):
            try: speed(model,J,R,5500,R==96)
            except torch.cuda.OutOfMemoryError: print(f'SPEED eng323 rows {R}: out of memory',flush=True)
            torch.cuda.empty_cache()
        K=dict(J,stop=[],rows=[dict(x,id=f"{x['id']}~{i}",max=256) for i,x in enumerate((J['rows']*96)[:96])]);torch.cuda.reset_peak_memory_stats();e=N3.Engine(model,path,64,C.room(K['rows']),True)
        for k in('first pass, with compiling','second pass'): t=time.time();D.serve(e,K,f'{tmp}/{k[0]}',str,every=5.);print('SPEED serve 64 rows, 96 texts x 256 tokens',k,': %.0f s, %.0f tok/s with prompts'%(time.time()-t,96*256/(time.time()-t)),flush=True)
        print('PASS gpu' if good else 'FAIL gpu');print('[eng323] DONE',flush=True)
    finally: shutil.rmtree(tmp)
if __name__=='__main__': cpu() if sys.argv[1]=='cpu' else gpu(*sys.argv[2:])
