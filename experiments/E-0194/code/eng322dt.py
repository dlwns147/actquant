"""eng322dt.py cpu | gpu [SPEC]: tests of eng322d.py against eng322c.py
cpu  (gs14cpu.sh, small random model) 0 the Triton kernels compile to PTX (no GPU needed) 1 enc8 / dec8 = .to(float8) 2 same inputs into both scans: stored state equal bit for bit over folds, changes, an empty row
     3 whole path FP32 and BF16, 9 rows x 280 tokens with cuts: logits and stored codes of the two engines, ledger 4 serve: the same file from both, in 3 rows and 1, restart 5 compiled functions against plain, graphs compiled
gpu  (container, one L40S) COMPILED kernels against their torch functions on random data, then every compiled function and kernel against plain on the model; PARITY with eng322c (1,024 given tokens; 48 rows at 5,500 tokens);
     SPEED eng322c and eng322d at 48, 96, 144 rows x 5,500 cached tokens, set up as prof322.py does (rows of specs/SPEC.json, default an322_J), then serve. LAST LINE '[eng322] DONE'"""
import json,os,shutil,sys,tempfile,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as C,eng322d as D,sol322c as S
from eng322ct import forced,kl
TOL=dict(float=1e-3,half=2e-2,codes=1e-2)
def report(diff,tag):
    ok=True;by={}
    for (n,i,k),v in diff.items(): by.setdefault(n,[]).append((i,k,v));ok&=v<=TOL[k]
    for n,l in by.items(): print('COMPILED',tag,n,'largest differences by output',' '.join(f'{i}:{k} {v:.1e}' for i,k,v in sorted(l)),'' if all(v<=TOL[k] for _,k,v in l) else 'FAIL',flush=True)
    print('COMPILED',tag,'PASS' if ok else 'FAIL',len(by),'functions',flush=True);return ok
def pools(e):
    """every stored byte of an engine"""
    return {**{f'sb{w}':e.sb[w] for w in C.SW},**{f'sr{w}':e.sr[w] for w in C.SW},'sc':e.sc,**{f'kb{r}{w}':e.kb[r][w] for r in(0,1) for w in C.KW},'ks0':e.ks[0],'ks1':e.ks[1]}
def differ(a,b): return {k:float((a[k]!=b[k]).float().mean()) for k in a if not torch.equal(a[k],b[k])}
# ---------------------------------------------------------------- cpu
def ptx():
    """compile the four kernels for an L40S without a card"""
    try:
        import triton;from triton.backends.compiler import GPUTarget;from triton.compiler.compiler import ASTSource,compile as tc
    except Exception as x: print('0 no ahead-of-time compile here:',repr(x)[:300]);return
    u,f,h,i='*u8','*fp32','*fp16','*i32';one=lambda fn,sig,const: tc(ASTSource(fn,sig,const),target=GPUTarget('cuda',89,32))
    for V,G2 in((80,2),(64,2)):
        sig=dict(W=u,A=f,**{f'SB{w}':u for w in C.SW},**{f'SR{w}':h for w in C.SW},SC=h,Y=f,base='i64');one(D._read,sig,dict(N=128,V=V,G2=G2))
    for Dk,Q,Q2 in((128,5,8),(64,3,4)):
        k=dict(NB=44,HK=8,Q_=Q,Q2=Q2,D=Dk,SEG_=128);one(D._score,dict(Q=f,KB4=u,KB3=u,KB2=u,ST=h,NBR=i,WU=u,S=f,base='i64',scaling='fp32'),k);one(D._mix,dict(A=f,VB4=u,VB3=u,VB2=u,ST=h,NBR=i,WU=u,O=f,base='i64'),k)
    sig=dict(SL=i,NU=u,NUS=f,ND=f,NB_=u,NBS=f,QU=u,QUS=f,QD=f,QB=u,QBS=f,HU=u,HUS=f,HD=f,HB=u,HBS=f,base='i64',gbase='i64');one(D._put,sig,dict(NH=4608,H=96,GR=8,V=80,VP=128,N=128))
    print('0 Triton kernels read, score, mix, put compile to PTX',flush=True)
def f8(dev='cpu'):
    g=torch.Generator().manual_seed(1);lut=torch.arange(256,dtype=torch.uint8).view(C.F8).float()
    t=torch.arange(256,dtype=torch.uint8).view(C.F8).float();t=t[t.isfinite()&(t>=0)].sort().values;m=(t[1:]+t[:-1])/2      # every value and every halfway point, and their neighbours in FP32
    x=torch.cat([t,m,torch.nextafter(m,torch.zeros_like(m)),torch.nextafter(m,m+1),torch.randn(10**6,generator=g)*100,torch.randn(10**6,generator=g)*.01,torch.tensor([0.,-0.,448.,460.,1e-9])]);x=torch.cat([x,-x]).to(dev)
    big=torch.full((len(x),1),448.,device=dev);X=torch.cat([x[:,None].clamp(-448,448),big],1)          # largest value 448 -> scale 1, so every x is met as it is
    for Y in(X,torch.randn(4000,80,generator=g).to(dev)*torch.rand(4000,1,generator=g).to(dev)*30,torch.zeros(3,80,device=dev)):
        c,s=D.enc8(Y);c0,s0=C.enc8(Y);assert torch.equal(c,c0) and torch.equal(s,s0),('enc8',int((c!=c0).sum()));assert torch.equal(D.dec8(c,s,lut.to(dev)),C.dec8(c0,s0)),'dec8'
def tiny(tmp):
    from transformers import AutoConfig,AutoModelForCausalLM
    torch.manual_seed(0);cf=dict(model_type='nemotron_h',hybrid_override_pattern='M-M*M-*M-',mamba_num_heads=8,mamba_head_dim=80,ssm_state_size=128,n_groups=2,num_attention_heads=6,num_key_value_heads=2,head_dim=64,hidden_size=96,intermediate_size=192,vocab_size=101,conv_kernel=4,expand=2,chunk_size=32,num_hidden_layers=9,use_mamba_kernels=False,layer_norm_epsilon=1e-5,eos_token_id=2,mlp_hidden_act='relu2')
    os.makedirs(tmp+'/g');json.dump(cf,open(tmp+'/g/config.json','w'));k=dict(cf);k.pop('model_type');m=AutoModelForCausalLM.from_config(AutoConfig.for_model('nemotron_h',**k))
    with torch.no_grad(): [p.mul_(4) for n,p in m.named_parameters() if n.endswith('proj.weight')];m.lm_head.weight.mul_(20)
    m.save_pretrained(tmp+'/m');return tmp+'/m',tmp+'/g'
def cpu():
    tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng322d_')
    try:
        ptx();f8();print('1 enc8 and dec8 = .to(float8_e4m3fn), codes and values equal',flush=True)
        path,geo=tiny(tmp);g=S.geo(geo);rg=np.random.default_rng(0);model=C.load(path,'cpu',torch.float32)
        # 2
        R=3;e=[C.Engine(model,geo,R,1024,False,(5,3,4)),D.Engine(model,geo,R,1024,False,(5,3,4))];sw=rg.choice(C.SW,e[0].sw.shape);X=torch.randn(e[0].L,R,e[0].H,e[0].N,e[0].V)
        for q in e:
            q.on[:]=True;q.on[1]=False;q.sw[:]=sw;q.tw[:]=sw
            for w in C.SW: j=np.flatnonzero(q.sw.reshape(-1)==w);q.put(w,torch.from_numpy(j),X.flatten(0,2)[torch.from_numpy(j)])
            q.lists(True,False)
        d=0;folds=0
        for t in range(40):
            if t in(4,20):
                ch=[(l,r,h,int(rg.choice([w for w in C.SW if w<=e[0].tw[l,r,h]]))) for l,r,h in zip(*np.nonzero(rg.random(sw.shape)<.3))]
                for q in e:
                    for l,r,h,w in ch: q.tw[l,r,h]=w
            e[0].mask=torch.arange(8)<torch.from_numpy(e[0].pend)[:,None,None]
            for l in range(e[0].L):
                a=[torch.randn(R,z) for z in(e[0].H*e[0].V,e[0].Gr*e[0].N,e[0].Gr*e[0].N,e[0].H)];y=[q.scan(l,q.M[l],*a) for q in e];on=torch.from_numpy(e[0].on);d=max(d,float((y[0]-y[1])[on].abs().max()/y[0].abs().max()))
            c=[q.queue() for q in e];assert c[0]==c[1] and (e[0].pend==e[1].pend).all() and (e[0].sw==e[1].sw).all()
            for q,z in zip(e,c):
                if z: q.lists(True,False)
            assert not differ(pools(e[0]),pools(e[1])),(t,differ(pools(e[0]),pools(e[1])))
        print('2 scan: 40 steps, 4 folds, 2 changes, an empty row: stored state equal bit for bit; outputs, largest difference / largest value %.1e'%d,flush=True);assert d<1e-5
        # 3
        T=280;sp=np.sort(rg.lognormal(-14,2,(g['L'],g['H'],5)),-1);kp=np.sort(rg.lognormal(-14,2,(g['A'],2,g['Hk'],3)),-1);O=S.queue(g,sp,kp)
        fix=lambda a,b:dict(state=[[l,h,a] for l in range(g['L']) for h in range(g['H'])],kv=[[x,r,h,b] for x in range(g['A']) for r in(0,1) for h in range(g['Hk'])],ev=[],reach=T)
        J=[]
        for i,P in enumerate((300,171,100)):
            x=dict(rid=f't{i}',prompt_ids=rg.integers(3,101,P).tolist(),gen=rg.integers(3,101,T).tolist());J+=[(x,p) for p in(fix(4,3),S.plan(g,O,P,T,.62*S.full(g,P+T)),S.plan(g,O,P,T,.5*S.full(g,P+T)))]
        assert any(v[1]=='k' for _,p in J for v in p['ev']) and any(v[1]=='s' for _,p in J for v in p['ev'])
        for dt in(torch.float32,torch.bfloat16):
            m=model if dt==torch.float32 else C.load(path,'cpu',dt);o=[]
            for E_ in(C,D):
                q=E_.Engine(m,geo,len(J),1024,False,(7,5,6));got,mb=forced(q,J,T);o.append((got,mb,{k:v.clone() for k,v in pools(q).items()}))
            a,b=o;df=differ(a[2],b[2]);x=kl(a[0],b[0]);ld=float((a[0]-b[0]).abs().max()/a[0].std());assert a[1]==b[1],'ledger'
            print('3',dt,'eng322c against eng322d, 9 rows x',T,'tokens: logits, largest difference / std %.1e, KL a token %.1e; share of stored entries that differ'%(ld,float(x.mean())),{k:float(f'{v:.1e}') for k,v in df.items()} or 'none','; ledgers equal',flush=True)
            if dt==torch.float32: assert ld<1e-4 and not df
            else: assert float(x.mean())<1e-3
        # 4
        rw=[]
        for i in range(7): P=int(rg.integers(90,330));mx=[40,200,150,9,170,260,120][i];cap=(.55 if i%2 else .62)*S.full(g,P+mx);rw.append(dict(id=f'q{i}',prompt_ids=rg.integers(3,101,P).tolist(),seed=i,max=mx,cap=cap,plan=S.plan(g,O,P,mx,cap)))
        x=rw[4];P=len(x['prompt_ids']);x['cap']=g['L']*g['H']*g['sb'][2]+g['win']+P//128*g['A']*g['Hk']*sum(g['kb'][2])+1;x['plan']=S.plan(g,O,P,x['max'],x['cap']);J2=dict(stop=[2],samp=dict(temperature=1.,top_p=.95),rows=rw)
        read=lambda p:{q['id']:q for q in map(json.loads,open(p))}
        C.serve(C.Engine(model,geo,3,1024,False,(7,5,6)),J2,tmp+'/c',str);e3,e1=(D.Engine(model,geo,r,1024,False,(7,5,6)) for r in(3,1));D.serve(e3,J2,tmp+'/d3',str);D.serve(e1,J2,tmp+'/d1',str)
        b=open(tmp+'/d3','rb').read();k=b.index(b'\n')+1;open(tmp+'/r','wb').write(b[:k+50]);D.serve(e3,J2,tmp+'/r',str);q=[]
        for l in open(tmp+'/r'):
            try: q.append(json.loads(l))
            except ValueError: pass
        print('4 serve',{i:(v['n'],v['reason'],len(v['events'])) for i,v in read(tmp+'/c').items()});assert read(tmp+'/c')==read(tmp+'/d3')==read(tmp+'/d1')=={v['id']:v for v in q} and len(q)==7
        print('  the records of eng322c (3 rows) and eng322d (3 rows, 1 row, restart after a cut line) are the same',flush=True)
        # 5
        from torch._dynamo.utils import counters
        for dt in(torch.float32,torch.bfloat16):
            m=model if dt==torch.float32 else C.load(path,'cpu',dt);counters.clear();q=D.Engine(m,geo,3,1024,'check',(7,5,6));t0=time.time();forced(q,[J[i] for i in(1,4,7)],30);n=counters['stats']['unique_graphs']
            assert report(q.diff,f'cpu {dt}');print('5 graphs compiled',n,'(one a function and shape, not one a layer)',round(time.time()-t0),'s',flush=True);assert n<=40,n
        print('TEST PASS',flush=True)
    finally: shutil.rmtree(tmp)
# ---------------------------------------------------------------- gpu
def kernels():
    torch.manual_seed(0);dev='cuda';H,N,V=96,128,80;n=H*7;rb=lambda *a:torch.randint(0,256,a,dtype=torch.uint8,device=dev);rh=lambda *a:torch.randn(a,device=dev).half();ok=True
    def line(name,a,b,tol):
        nonlocal ok;m=b.isfinite();q=float((a.float()[m]-b.float()[m]).abs().max()/b.float()[m].abs().max());g=q<tol and torch.equal(m,a.isfinite());ok&=g;print('COMPILED',name,'kernel against torch: largest difference / largest value %.1e'%q,'' if g else 'FAIL',flush=True)
    sb={w:rb(n,N,V*w//8) for w in C.SW};sr={w:rh(n,N,2 if w==2 else 1).abs() for w in C.SW};sc=rh(n,V);wm=torch.tensor([0,2,3,4,6,8],dtype=torch.uint8,device=dev)[torch.randint(0,6,(H*3,),device=dev)];a=torch.randn(H*3,N,device=dev);y=torch.empty(H*3,V,device=dev)
    D._read[(H*3,)](wm,a,*(sb[w] for w in C.SW),*(sr[w] for w in C.SW),sc,y,H*4,N=N,V=V,G2=2);line('read',y,D.read_ref(sb,sr,sc,wm,a,H*4),1e-5)
    R,Hk,NB,Q,Dk=5,8,7,5,128;U=R*Hk;k=2*U*NB;kb={w:rb(k,128,Dk*w//8) for w in C.KW};st=[torch.stack([torch.randn(k,*z,device=dev),torch.rand(k,*z,device=dev)*.1],-1).half() for z in((1,Dk),(128,1))]
    wu=torch.tensor([2,3,4],dtype=torch.uint8,device=dev)[torch.randint(0,3,(U,),device=dev)];nbr=torch.randint(0,NB+1,(R,),dtype=torch.int32,device=dev);q=torch.randn(U,Q,Dk,device=dev);A=torch.rand(U,NB,Q,128,device=dev);kw=dict(NB=NB,HK=Hk,Q_=Q,Q2=8,D=Dk,SEG_=128)
    x,z=torch.empty(U,NB,Q,128,device=dev),torch.empty(U,NB,Q,128,device=dev);D._score[(U*NB,)](q,*(kb[w] for w in C.KW),st[0],nbr,wu,x,U*NB,.0884,**kw);D.score_ref(q,kb,st[0],nbr,wu,z,U*NB,.0884,NB,Hk);line('score',x,z,1e-5)
    x,z=torch.empty(U,NB,Q,Dk,device=dev),torch.empty(U,NB,Q,Dk,device=dev);D._mix[(U*NB,)](A,*(kb[w] for w in C.KW),st[1],nbr,wu,x,U*NB,**kw);D.mix_ref(A,kb,st[1],nbr,wu,z,U*NB,NB,Hk);line('mix',x,z,1e-5)
    R,Gr,L=5,8,3;m=L*R*H;mg=L*R*Gr;slot=torch.tensor([0,7,8,9,3],dtype=torch.int32,device=dev);f=lambda *a:torch.randn(a,device=dev)
    new=(rb(R*H,V),f(R*H),f(R*H),rb(R*Gr,N),f(R*Gr));store=[rb(m,8,V),f(m,8),f(m,8),rb(mg,8,N),f(mg,8),rb(m,V),f(m),f(m),rb(mg,N),f(mg)];other=[t.clone() for t in store]
    D._put[(R*H+R*Gr,)](slot,*new,*store,R*H,R*Gr,NH=R*H,H=H,GR=Gr,V=V,VP=128,N=N);D.put_ref(slot,*new,*other,R*H,R*Gr,H,Gr)
    g=all(torch.equal(a_,b_) for a_,b_ in zip(store,other));ok&=g;print('COMPILED put kernel against torch: queue and ninth-write buffers','equal' if g else 'FAIL',flush=True)
    f8('cuda');enc=torch.compile(D.enc8,fullgraph=True);X=torch.randn(4608,80,device=dev)*torch.rand(4608,1,device=dev)*40;c,s=enc(X);c0,s0=C.enc8(X);q=float((c!=c0).float().mean());g=q<1e-4;ok&=g;print('COMPILED enc8 compiled against .to(float8) on the card: share of codes that differ %.1e'%q,'' if g else 'FAIL',flush=True)
    print('COMPILED kernels','PASS' if ok else 'FAIL',flush=True);return ok
def setup(Eng,model,J,R,T):
    """prof322.py's rows: admitted from the spec, then put by hand at about T cached tokens with the widths their plan has there, writes in the queue staggered"""
    X=[J['rows'][i%len(J['rows'])] for i in range(R)];e=Eng(model,J['model'],R,T+600,True)
    for r,x in enumerate(X):
        e.admit(r,x['prompt_ids'],x['id'],x['plan'])
        for t,c,*u in x['plan']['ev']:
            if t>T-len(x['prompt_ids']): break
            if c=='s': e.sw[u[0],r,u[1]]=u[2]
            else: e.kw[u[0],u[1],r,u[2]]=u[3]
        e.n[r]=T+7*r%128;e.pend[r]=r%9
    e.tw=e.sw.copy();e.lists(True,True);return e
def speed(name,Eng,model,J,R,T):
    from torch.profiler import profile,ProfilerActivity as PA
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();e=setup(Eng,model,J,R,T);tok=[100]*R
    for _ in range(30): e.step(tok)
    torch.cuda.synchronize();t=time.time()
    for _ in range(60): e.step(tok)
    torch.cuda.synchronize();ms=(time.time()-t)/60*1e3
    with profile(activities=[PA.CPU,PA.CUDA]) as p:
        torch.cuda.synchronize();t=time.time()
        for _ in range(9): e.step(tok)
        torch.cuda.synchronize();w=(time.time()-t)*1e6
    ev=sorted((k.time_range.start,k.time_range.end) for k in p.events() if str(k.device_type).endswith('CUDA') and not k.is_user_annotation);b=0;z=-1
    for a,c in ev:
        if c>z: b+=c-max(a,z);z=c
    print(f'SPEED {name} rows {R} at {T} cached tokens: {ms:.1f} ms a step, {R/ms*1e3:.0f} tok/s, {len(ev)/9:.0f} GPU operations a step, GPU work {b/9e3:.1f} ms a step, busy {b/w:.2f} (profiled step {w/9e3:.1f} ms), peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}',flush=True)
    if name=='eng322d': print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=25,max_name_column_width=60));print(p.key_averages().table(sort_by='self_cpu_time_total',row_limit=20,max_name_column_width=60),flush=True)
    del e
def gpu(spec='an322_J'):
    assert kernels(),'a kernel differs from its torch function: nothing else is worth running'
    A=C.A_+'E-0191/specs/';tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng322d_')
    try:
        J=json.load(open(A+f'{spec}.json'));path=J['model'];model=C.load(path);Q=[json.load(open(A+f'rr322_nemo4b_{i}.json')) for i in(1,3)];T=1024
        rows=[(dict(q['rows'][0],gen=q['rows'][0]['gen'][:T]),dict([a for a in q['arms'] if a['name']=='J'][0],reach=q['T'])) for q in Q]
        e=D.Engine(model,path,2,2304,'check');forced(e,rows,40);report(e.diff,'model');del e;torch.cuda.empty_cache()
        # PARITY, given tokens
        o={}
        for name,Eng,cp in(('c',C.Engine,True),('c plain',C.Engine,False),('d',D.Engine,True)):
            t=time.time();e=Eng(model,path,2,2304,cp);got,mb=forced(e,rows,T);o[name]=(got,mb,{k:v.cpu() for k,v in pools(e).items()});print('  ran',name,round(time.time()-t),'s',flush=True);del e;torch.cuda.empty_cache()
        f=lambda a,b:float(torch.cat([kl(a[i:i+128].cuda(),b[i:i+128].cuda()).cpu() for i in range(0,len(a),128)]).mean())
        noise=f(o['c'][0],o['c plain'][0]);d=f(o['c'][0],o['d'][0]);df=differ(o['c'][2],o['d'][2]);dn=differ(o['c'][2],o['c plain'][2]);ok=d<max(2*noise,1e-4) and o['c'][1]==o['d'][1]
        print('PARITY 2 texts x',T,'tokens: KL a token, eng322c against eng322d %.2e, against itself not compiled %.2e; first 64 tokens %.2e; ledger'%(d,noise,f(o['c'][0][:64],o['d'][0][:64])),o['c'][1],o['d'][1],flush=True)
        print('PARITY share of stored entries that differ: eng322d',{k:float(f'{v:.1e}') for k,v in df.items()},'| eng322c not compiled',{k:float(f'{v:.1e}') for k,v in dn.items()},'PASS' if ok else 'FAIL',flush=True);del o
        # PARITY, 48 rows at 5,500 tokens, 12 steps (every row folds once, blocks fill)
        o={}
        for name,Eng in(('c',C.Engine),('d',D.Engine)):
            e=setup(Eng,model,J,48,5500);tok=[100]*48;lg=[]
            for _ in range(12): lg.append(e.step(tok).cpu())
            o[name]=(torch.stack(lg),{k:v.flatten()[::97].cpu() for k,v in pools(e).items()});del e;torch.cuda.empty_cache()
        x=torch.stack([kl(o['c'][0][t].cuda(),o['d'][0][t].cuda()) for t in range(12)]);first=float((o['c'][0][0]-o['d'][0][0]).abs().max()/o['c'][0][0].std())
        print('PARITY 48 rows at 5,500 tokens: KL a token %.2e (largest %.2e), first step largest logit difference / std %.1e; share of every 97th stored entry that differs'%(float(x.mean()),float(x.max()),first),{k:float(f'{v:.1e}') for k,v in differ(o['c'][1],o['d'][1]).items()},'PASS' if float(x.mean())<max(3*noise,1e-3) else 'FAIL',flush=True);del o
        # SPEED
        for R in(48,96,144):
            for name,Eng in(('eng322c',C.Engine),('eng322d',D.Engine)):
                try: speed(name,Eng,model,J,R,5500)
                except torch.cuda.OutOfMemoryError: print(f'SPEED {name} rows {R}: out of memory',flush=True)
                torch.cuda.empty_cache()
        K=dict(J,stop=[],rows=[dict(x,max=256) for x in J['rows'][:96]])
        for name,m_,Eng in(('eng322c',C,C.Engine),('eng322d',D,D.Engine)):
            e=Eng(model,path,48,C.room(K['rows']),True)
            for k in('first pass, with compiling','second pass'): t=time.time();m_.serve(e,K,f'{tmp}/{name}{k[0]}',str,every=5.);print('SPEED serve',name,'48 rows, 96 texts x 256 tokens',k,': %.0f s, %.0f tok/s with prompts'%(time.time()-t,96*256/(time.time()-t)),flush=True)
            del e;torch.cuda.empty_cache()
        print('[eng322] DONE',flush=True)
    finally: shutil.rmtree(tmp)
if __name__=='__main__': cpu() if sys.argv[1]=='cpu' else gpu(*sys.argv[2:])
