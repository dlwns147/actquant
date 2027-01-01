"""test402.py [SLOTS] (k402.sh test402 | test402_SLOTS, one card, default 24 slots) | cpu [SMALL]: tests of eng402.py (Falcon-H1, exact state and / or exact KV)
0 KERNEL   _score_x, _mix_x against plain torch                                    1 SAME    both 0 = eng323: 4 rows x 300 tokens, every field of the output file; then a spec with both 1 through the same program
2 PARITY   both 1, compiled, two given texts x 1,024 tokens against the transformers forward; beside it transformers' own step path against its forward = what another order of sums costs in BF16
3 STORES   four engines read the same tokens and get the SAME layer inputs (those of the exact / exact run): bitwise comparison of the stores        4 CALLS   codec functions and kernels called, by store
5 SPEED    the four arms at SLOTS rows with the room of an400_Z0 (21,812 tokens), at about 14,600 cached tokens a row, torch peak (the last two arms are left out after 8 minutes)
cpu: 0 compiles the kernels to PTX, 1 to 4 on eng323t.py's small random model in BF16. LAST LINE PASS or FAIL"""
import json,os,shutil,sys,tempfile,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E,eng322d as D,eng323 as N3,eng402 as N4
from eng322ct import forced,kl
T0=time.time();bad=[];ARMS=((0,0),(1,0),(0,1),(1,1));nm=lambda a:f'xstate {a[0]} xkv {a[1]}'
def say(tag,ok,*a):
    if not ok: bad.append(tag)
    print(tag,*a,'' if ok is None else 'PASS' if ok else 'FAIL',f'[{time.time()-T0:.0f} s]',flush=True)
def free():
    if torch.cuda.is_available(): torch.cuda.empty_cache()
def ptx():
    from triton.backends.compiler import GPUTarget;from triton.compiler.compiler import ASTSource,compile as tc
    f,h,i='*fp32','*bf16','*i32';k=dict(NB=171,HK=2,Q_=6,Q2=8,D_=128,SEG_=128);one=lambda fn,sig:tc(ASTSource(fn,sig,k),target=GPUTarget('cuda',89,32))
    one(N4._score_x,dict(Q=f,K=h,NBR=i,S=f,base='i64',scaling='fp32'));one(N4._mix_x,dict(A=f,VX=h,NBR=i,O=f,base='i64'));say('KERNEL',True,'score_x and mix_x compile to PTX')
def kernel():
    torch.manual_seed(0);R,Hk,NB,Q,Dk=5,2,7,6,128;U=R*Hk;f=lambda *a:torch.randn(a,device='cuda');K=f(2*U*NB,128,Dk).bfloat16();nbr=torch.tensor([0,7,3,1,6],dtype=torch.int32,device='cuda');kw=dict(NB=NB,HK=Hk,Q_=Q,Q2=8,D_=Dk,SEG_=128);v=[]
    for role,x,n in((0,f(U,Q,Dk),128),(1,torch.rand(U,NB,Q,128,device='cuda'),Dk)):
        a,b=torch.empty(U,NB,Q,n,device='cuda'),torch.empty(U,NB,Q,n,device='cuda');N4.ref_x(role,x,K,nbr,b,U*NB,.0884,NB,Hk)
        if role: N4._mix_x[(U*NB,)](x,K,nbr,a,U*NB,**kw)
        else: N4._score_x[(U*NB,)](x,K,nbr,a,U*NB,.0884,**kw)
        m=b.isfinite();v.append(float((a[m]-b[m]).abs().max()/b[m].abs().max()) if torch.equal(m,a.isfinite()) else 9.)
    say('KERNEL',max(v)<1e-5,'score_x, mix_x against torch, largest difference / largest value',['%.1e'%x for x in v],'limit 1e-5')
def same(model,J,tmp,room,n,m):
    """J: a spec of 4 rows; every engine gets room for the same number of tokens, so that compiled functions are found again"""
    N4.room=lambda rows:room;J=dict(J,stop=[],slots=4,rows=[dict(x,max=n) for x in J['rows'][:4]]);rd=lambda f:{q['id']:q for q in map(json.loads,open(tmp+f))}
    D.serve(N3.Engine(model,J['model'],4,room,True),J,tmp+'/a',str);free();e=N4.run(dict(J,xstate=0,xkv=0),tmp+'/b',model,str);c=type(e) is N3.Engine;del e;free();a,b=rd('/a'),rd('/b')
    say('SAME',c and a==b and len(a)==4 and all(len(q['tokens'])==n for q in a.values()),'both 0 against eng323:',len(a),'rows x',n,'tokens, equal tokens',[sum(x==y for x,y in zip(a[i]['tokens'],b[i]['tokens'])) for i in a],'all fields equal',a==b)
    e=N4.run(dict(J,xstate=1,xkv=1,rows=[dict(x,max=m) for x in J['rows']]),tmp+'/c',model,str);c=rd('/c');P=len(J['rows'][0]['prompt_ids']);w=e.L*e.H*e.N*e.V*4+(P+m-1)*2*e.A*e.Hk*e.D*2
    say('SAME',len(c)==4 and all(q['n']==m and q['cap'] is None and q['bytes']<=w*1.001 for q in c.values()),'a spec with both 1 runs to its end; first tokens equal to the coded run',[next((i for i,(x,y) in enumerate(zip(c[k]['tokens'],a[k]['tokens'])) if x!=y),m) for k in c],'bytes',max(q['bytes'] for q in c.values()),'at the end',w);del e;free()
def fixed(g,T): return dict(state=[[l,h,8] for l in range(g['L']) for h in range(g['H'])],kv=[[a,k,h,4] for a in range(g['A']) for k in(0,1) for h in range(g['Hk'])],ev=[],reach=T)
def parity(model,path,rows,T,room):
    """rows: two texts with prompts of one length"""
    dev=model.device;P=len(rows[0]['prompt_ids']);ids=torch.tensor([x['prompt_ids']+x['gen'][:T-1] for x in rows],device=dev);full=torch.stack([model(input_ids=i[None],logits_to_keep=T).logits[0].float().cpu() for i in ids],1)
    o=model(input_ids=ids[:,:P],use_cache=True,logits_to_keep=1);c=o.past_key_values;st=[o.logits[:,-1].float().cpu()];S=c.get_recurrent_state(0,state_idx=0);d0=S.dtype
    for t in range(P,P+T-1): st.append(model(input_ids=ids[:,t:t+1],past_key_values=c,use_cache=True).logits[:,-1].float().cpu())
    y=c.layers[0];say('PARITY',d0==torch.float32,'reference cache: state',d0,'after the prompt,',c.get_recurrent_state(0,state_idx=0).dtype,'after',T-1,'steps; K, V',y.keys.dtype,y.values.dtype);del c,o;free();st=torch.stack(st)
    e=N4.make(model,path,4,room,True,1,1);got,_=forced(e,[(x,fixed(e.g,T)) for x in(rows*2)],T);twin=torch.equal(got[:,:2],got[:,2:]);got=got[:,:2].float();del e;free()
    def cmp(a,b):
        q=[((a[i:i+64].to(dev)-b[i:i+64].to(dev)).abs(),kl(a[i:i+64].to(dev),b[i:i+64].to(dev))) for i in range(0,T,64)];return max(float(x.max()) for x,_ in q),float(torch.stack([x.mean()*len(x)/T for x,_ in q]).sum()),torch.cat([k for _,k in q]).mean(0)
    f=lambda r:'largest |logit difference| %.3f, mean %.2e, KL a token %s'%(r[0],r[1],['%.1e'%float(x) for x in r[2]]);a,b=cmp(full,got),cmp(full,st);tk,tm=(2*b[2]).clamp_min(2e-3),2*b[1]
    say('PARITY',bool((a[2]<=tk).all()) and a[1]<=tm,f'uncompressed (both 1, compiled), 2 texts x {T} tokens after {P}: engine against the transformers forward:',f(a),'| transformers step path against its forward:',f(b),'| engine against the step path:',f(cmp(st,got)),'| logits std %.2f'%float(full[:64].std()),'| rows 3, 4 = rows 1, 2',twin,'| accepted: KL <=',['%.1e'%float(x) for x in tk],'and mean |difference| <= %.2e'%tm,"= twice transformers' own difference between its two paths, KL at least 2e-3 (eng323t's limit): in BF16 any other order of sums ends in this floor")
ST=((E,'encode'),(E,'fold'),(E,'decode'),(D,'enc8'),(D,'dec8'),(N3,'dec8'),(D,'read_ref'),(D,'put_ref'),(D,'_put'),(N3,'_read'));KV=((E,'kcode'),(E,'kval'),(E,'middle'),(D,'score_ref'),(D,'mix_ref'),(N3,'_score'),(N3,'_mix'))
def stores(model,path,rows,T,room,check):
    """plain functions (comp False), so that a call is a call"""
    cur=[None];N={}
    class Count:
        def __init__(s,f,n): s.f,s.k,s.__name__=f,n,n
        def hit(s): N[cur[0]][s.k]=N[cur[0]].get(s.k,0)+1
        def __call__(s,*a,**k): s.hit();return s.f(*a,**k)
        def __getitem__(s,g): s.hit();return s.f[g]
    old=[(m,n,getattr(m,n)) for m,n in ST+KV if hasattr(m,n)]
    for m,n,f in old: setattr(m,n,Count(f,n))
    en={};X={}
    try:
        for a in ARMS:
            N[a]={};cur[0]=a;e=en[a]=N4.make(model,path,len(rows),room,False,*a);g=e.f['lay_a'];i=[0]
            def lay_a(x,*p,g=g,i=i,lead=a==(1,1),L=e.L):
                l=i[0]%L;i[0]+=1
                if lead: X[l]=x
                return g(X[l],*p)
            e.f['lay_a']=lay_a;[e.admit(r,x['prompt_ids'],x['rid'],fixed(e.g,T)) for r,x in enumerate(rows)]
        cs=lambda e:dict(codes=e.S_,rows=e.R_,cols=e.sc,qu=e.qu,qus=e.qus,qd=e.qd,qb=e.qb,qbs=e.qbs);ck=lambda e:dict(K=e.K_[0],V=e.K_[1],Ks=e.ks[0],Vs=e.ks[1]);xs=lambda e:dict(X=e.X);xk=lambda e:dict(K=e.kx[0],V=e.kx[1]);win=lambda e:dict(ringK=e.ring[0],ringV=e.ring[1],**{f'conv{l}':c for l,c in enumerate(e.conv)})
        def look(t):
            r={}
            for a,b,f,n in(((1,0),(1,1),xs,'state of 1 0 = exact run'),((1,0),(0,0),ck,'KV of 1 0 = coded run'),((0,1),(1,1),xk,'KV of 0 1 = exact run'),((0,1),(0,0),cs,'state of 0 1 = coded run'),((1,0),(0,0),win,'windows'),((0,1),(0,0),win,'windows '),((1,1),(0,0),win,'windows  ')):
                p,q=f(en[a]),f(en[b]);r[n]=[k for k in p if not torch.equal(p[k],q[k])]
            e,c=en[1,1],en[0,0];i=torch.arange(e.H,device=e.dev);dS=(E.decode(c.sb[8][i],c.sr[8][i],c.sc[i],8)-e.X[0,:e.H]).norm()/e.X[0,:e.H].norm()
            say('STORES',not any(r.values()) and bool(e.X.any()) and bool(e.kx[1].any()),'after',t,'steps, bitwise:',{k.strip():'equal' if not v else v for k,v in r.items()},'| coded matrix against exact, layer 0, row 0: %.1e'%float(dS) if t%9==0 else '')
        cur[0]='look';N['look']={};look(0)
        for t in range(max(check)):
            for a in reversed(ARMS): cur[0]=a;en[a].step([x['gen'][t] for x in rows])
            if t+1 in check: cur[0]='look';look(t+1)
    finally: [setattr(m,n,f) for m,n,f in old]
    for a in ARMS:
        s,k=({n:N[a].get(n,0) for n in dict.fromkeys(n for _,n in w) if N[a].get(n,0)} for w in(ST,KV));say('CALLS',(not s if a[0] else bool(s)) and (not k if a[1] else bool(k)),nm(a),'| state codec',s or 0,'| KV codec',k or 0)
def speed(model,J,a,R,room):
    free();torch.cuda.reset_peak_memory_stats();b0=torch.cuda.memory_allocated();e=N4.make(model,J['model'],R,room,True,*a);rng=np.arange(R)
    for r in range(R): x=J['rows'][r];e.admit(r,x['prompt_ids'],x['id'],x['plan'])
    e.n[:]=14600+7*rng%128;e.pend[:]=0 if a[0] else rng%9;e.lists(True,True);tok=[100]*R;u=torch.rand(R,dtype=torch.float64,device='cuda')
    def go(n):
        torch.cuda.synchronize();t=time.time()
        for _ in range(n): N3.E.draw(e.step(tok),u,J['samp'])
        torch.cuda.synchronize();return n/(time.time()-t)
    go(18);v=go(45);p=torch.cuda.max_memory_allocated()/2**30;say('SPEED',None,nm(a),f'{R} rows at 14,600 cached tokens, room {room}: {v:.2f} steps/s with draw, {v*R:.0f} tok/s | torch peak {p:.1f} GB ({torch.cuda.get_device_properties(0).total_memory/2**30:.1f} on the card), model {b0/2**30:.1f}, a row {e.rowb/1e6:.0f} MB, outside model and rows {p-b0/2**30-e.rowb*R/2**30:.1f}');return v
@torch.no_grad()
def gpu(R):
    kernel();assert not bad;tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='test402_')
    try:
        sp=lambda n:json.load(open(E.A_+f'E-0191/specs/{n}.json'));Z,Q=sp('an400_Z0'),sp('eng323t_h1r7')['parity'];m=N3.load(Z['model']);P=min(len(x['prompt_ids']) for x in Q);Q=[dict(x,prompt_ids=x['prompt_ids'][-P:]) for x in Q];room=len(Z['rows'][0]['prompt_ids'])+300;full=E.room(Z['rows']);print(f'model loaded [{time.time()-T0:.0f} s]',flush=True)
        same(m,Z,tmp,room,300,40);parity(m,Z['model'],Q,min(len(x['gen']) for x in Q),room);free()
        stores(m,Z['model'],[dict(x,prompt_ids=x['prompt_ids'][:n]) for x,n in zip(Q*2,(300,420,500,640))],T=160,room=room,check=(1,9,54,153));free();v={}
        for a in((0,0),(1,1),(1,0),(0,1)):
            if len(v)>1 and time.time()-T0>480: say('SPEED',None,nm(a),'left out: 8 minutes are over');continue
            try: v[a]=speed(m,Z,a,R,full)
            except torch.cuda.OutOfMemoryError: say('SPEED',False,nm(a),R,'rows: out of memory')
        if (0,0) in v: say('SPEED',None,'steps/s over eng323 at the same slots',{nm(a):round(x/v[0,0],2) for a,x in v.items()},'aim >= .5')
    finally: shutil.rmtree(tmp)
@torch.no_grad()
def cpu(part='all'):
    import eng323t as Q3
    if part!='run': ptx()
    tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='test402_')
    try:
        path,geo=Q3.tiny(tmp,Q3.BIG);m=N3.load(path,'cpu');rg=np.random.default_rng(0);ids=lambda n:rg.integers(3,101,n).tolist();g=E.sol322.geo(geo);rows=[dict(id=f'q{i}',prompt_ids=ids(200),seed=i,max=90,cap=1e12,plan=fixed(g,90)) for i in range(4)];t=[dict(rid=f't{i}',prompt_ids=ids(150),gen=ids(200)) for i in range(2)]
        same(m,dict(model=geo,samp=dict(temperature=.6,top_p=.95),rows=rows),tmp,500,60,20);parity(m,geo,t,200,500);stores(m,geo,[dict(x,prompt_ids=x['prompt_ids'][:n]) for x,n in zip(t*2,(90,120,130,150))],160,500,(1,9,54,153))
    finally: shutil.rmtree(tmp)
if __name__=='__main__':
    a=sys.argv[1:]
    try: cpu(*a[1:]) if a[:1]==['cpu'] else gpu(int(a[0]) if a else 24)
    except Exception: import traceback;traceback.print_exc();bad.append('Error')
    print('failed:',bad) if bad else None;print('FAIL' if bad else 'PASS',flush=True)
