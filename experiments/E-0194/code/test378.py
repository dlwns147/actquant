"""test378.py (step 378): tests of nb378.py
 cpu         (container, no card; PYTHONPATH as in the runs + nb378/) copy helper with a DELAYED sender: the source is changed right after the call, the late copy must hold the old values; Store (t, _sync, token, ensure, lower, store) and cut346.encode with the layer = the files' own text, bytes
 gpu         (card, about 10 s) the same with real copies behind a long queue: the call returns while the card is busy, source changed at once, values right; Store and encode, bytes
 time SCRIPT SPEC   runs bash SCRIPT SPEC and samples nvidia-smi once a second, by phase of the run's log -> logs/SPEC.t378.json
 same A B    the output files of two runs of one spec, cmp
 speed A B   two such files -> the table and 'SPEED x'"""
import os,sys,json,re,time,subprocess,threading
A_='/SSD/actquant_rloop/';L=A_+'E-0191/logs/';O=A_+'E-0194/b/'
def unit(gpu):
    import numpy as np,torch,importlib.util as iu,types,inspect
    import engine98f,engine98i,engine98t,engine98j,engine93hq as Q      # the driver's order: they set the KV group of 128
    import pkv179k as PK,cut346 as C6,nb378 as NB;assert NB.DONE==['pkv179k','cut346'],NB.DONE;print('layer on',NB.DONE)
    dev=torch.device('cuda' if gpu else 'cpu');NB.FORCE[0]=True;PK.G.update(Q=Q);bad=[]
    def ok(n,v): print('  ','ok ' if v else 'BAD',n);v or bad.append(n)
    # 1 the helper: source changed right after the call
    rng=np.random.default_rng(378);late=[]
    if gpu:
        x=torch.randn(6000,6000,device=dev);torch.cuda.synchronize();NB.up(torch.zeros(4,dtype=torch.long),dev);torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(40): y=x@x
        out=[];ref=[]
        for k in range(300):
            v=rng.integers(-2**40,2**40,size=(int(rng.integers(1,900)),7));ref.append(v.copy());out.append(NB.longs(v,dev));v[:]=-1
        t1=time.perf_counter()-t;busy=not torch.cuda.current_stream().query();torch.cuda.synchronize();t2=time.perf_counter()-t;ok(f'300 uploads behind a queue of {t2*1e3:.0f} ms: python free after {t1*1e3:.0f} ms, card still busy',busy and t1<t2);ok('values = the source before it was changed',all(torch.equal(a.cpu(),torch.from_numpy(b)) for a,b in zip(out,ref)))
    else:
        real=NB.send
        def send(p,d): o=torch.full_like(p,-7);late.append((o,p));return o
        NB.send=send;out=[];ref=[]
        for dt in(np.int64,np.int32,bool):
            v=rng.integers(0,2,size=(5,9)).astype(dt) if dt is bool else rng.integers(-9999,9999,size=(5,9)).astype(dt);w=v[1:,::2];ref.append(np.array(w,dtype=np.int64));out.append(NB.longs(w,dev));v[:]=0
        h=torch.arange(12.).view(3,4);ref.append(h.numpy().copy());out.append(NB.up(h,dev));h.zero_()
        for o,p in late: o.copy_(p)      # the card gets there only now
        ok('late copy holds the values of the call, int64, int32, bool, float; slices with strides',all(np.array_equal(a.numpy(),b) for a,b in zip(out,ref)));ok('dtype long',all(a.dtype==torch.long for a in out[:3]));NB.send=real;v=np.arange(4);q=NB.longs(v,dev);v[:]=9;ok('no memory shared with the source',q.tolist()==[0,1,2,3])
    # 2 the store: with the layer against the file's own text
    m=iu.module_from_spec(s:=iu.spec_from_file_location('pkv179k_plain',PK.__file__));s.loader.exec_module(m);m.G.update(Q=Q);ok('two programs',m.Store.t is not PK.Store.t and m.Store.token is not PK.Store.token)
    def drive(P):
        g=torch.Generator(device=dev).manual_seed(1);rs=np.random.default_rng(1);st=P.Store([3,7,11],4,6,(3000,900),dev);H=P.H;Ys=[]
        for r in range(4):
            a,h=(v.ravel() for v in np.meshgrid(np.arange(3),np.arange(H),indexing='ij'))
            for ro in 'KV':
                n=3+r%2;st.ensure(r,ro,a,h,0,n,4);I=(np.repeat(a,n),np.repeat(h,n),np.tile(np.arange(n),len(a)));st.store(r,ro,I,4,*P.enc(torch.randn(len(I[0]),128,P.D,device=dev,generator=g).to(P.BF),ro,4))
            st._sync(r,0,st.NB);st.lower(r,'K',a[:5],h[:5],3);st.lower(r,'V',a[2:9],h[2:9],3);st.lower(r,'V',a[2:4],h[2:4],2)
        for t in(5,130,255): R=np.array([0,2,3]);Ys.append(st.token(R,np.array([t,t+1,t-3]),st.w[:,R][...,1],torch.randn(3,3,H,P.D,device=dev,generator=g).to(P.BF)))
        st.reset(1);st.audit();return [st.C,st.S,st.tab,st.wt,*Ys,*[st.pages(o,i,r,0,3) for o in 'KV' for i in st.layers for r in(0,2,3)]],[st.h,st.w,st.n,st.by,st.ver]
    n0=dict(NB.N);a,b=drive(m),drive(PK);bits=lambda x:x.contiguous().view(torch.uint8);ok(f'store: pages, tables, values of {len(a[0])} tensors, host tables; uploads by the layer {NB.N["uploads"]-n0["uploads"]}, constants {NB.N["off"]-n0["off"]}',all(torch.equal(bits(x),bits(y)) for x,y in zip(a[0],b[0])) and all(np.array_equal(x,y) for x,y in zip(a[1],b[1])) and NB.N['uploads']>n0['uploads'] and NB.N['off']>n0['off'])
    # 3 the encode of the cuts, with and without d371's plain levels
    c=iu.module_from_spec(s:=iu.spec_from_file_location('cut346_plain',C6.__file__));s.loader.exec_module(c);import ls126,d371
    if not gpu:      # the fit is a kernel; without a card a stand-in that takes the same arguments and shows them
        import ref163
        class Ker:
            seen=[]
            def __getitem__(k,sz):
                def f(x,rf,cc,zz,bits,w,*q,**kw): Ker.seen.append((sz,q,kw,bits.tolist(),w.clone()));rf.copy_(x.abs()+.1);cc.fill_(1.);zz.copy_((x*2).round().clamp(-1,1)*2-1 if bits[0]==2 else (x*2).round().clamp(-3,3))
                return f
        ref163._parts_kernel=Ker()
    ls126._plan=lambda s,j:(None,torch.rand(32,128,generator=torch.Generator().manual_seed(j),device='cpu').to(dev)+.5);stub=types.SimpleNamespace(base=types.SimpleNamespace(group=32));g=torch.Generator(device=dev).manual_seed(2)
    def enc(M,b,n): h=torch.arange(n,device=dev)%32;x=torch.randn(n,128,128,device=dev,generator=torch.Generator(device=dev).manual_seed(b*100+n));return M.encode(stub,4,b,x,h,torch.arange(n,device=dev)+5)
    k0=NB.N['known_widths'];r=[[bits(t) for b in(2,3,4,6) for n in(1,32,45) for t in enc(M,b,n)] for M in(c,C6)];ok(f'encode of cuts at 2, 3, 4, 6 bit, 1, 32, 45 heads; without asking the card {NB.N["known_widths"]-k0}',all(torch.equal(x,y) for x,y in zip(*r)) and NB.N['known_widths']-k0==12)
    if not gpu: S=Ker.seen;ok('kernel arguments the same',len(S)==24 and all(x[:4]==y[:4] and torch.equal(x[4],y[4]) and type(y[2]['HAS_TWO']) is bool for x,y in zip(S[:12],S[12:])))
    d371.cuts();c0=C6.encode;d=[bits(t) for t in enc(C6,2,45)];t=inspect.getsource(d371.KEEP['encode']);ok("d371.cuts() reads the layer's text; still without asking the card",'_nb378_fit' in t and NB.N['known_widths']-k0==13 and d371.N['cuts']==1)
    C6.encode=c.encode;d371.KEEP.pop('encode');d371.cuts();ok('plain levels: bytes of the old text',all(torch.equal(x,bits(y)) for x,y in zip(d,enc(C6,2,45))))
    print('test378',('gpu' if gpu else 'cpu'),'PASS' if not bad else f'FAIL {bad}');return not bad
def run(sh,j):
    g=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0];log=f'{L}{j}_pk.log';S=[];t0=time.time();p=subprocess.Popen(['bash',sh,j]);stop=threading.Event()
    def look():
        ph='load';at=0
        while not stop.is_set():
            q=subprocess.run(['nvidia-smi','-i',g,'--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
            if os.path.exists(log):
                with open(log,errors='replace') as f: f.seek(at);x=f.read();at=f.tell()
                for a,b in(('[br185] rows ','prompts'),('[br185] admitted','steps'),('[refill] ','' ),('[t346] ','end')):
                    if a in x and b: ph=b
            q.isdigit() and S.append((round(time.time()-t0,1),ph,int(q)));stop.wait(1)
    h=threading.Thread(target=look);h.start();r=p.wait();stop.set();h.join();t=time.time()-t0;T=[l for l in open(log,errors='replace') if l.startswith('[t346] ')] if os.path.exists(log) else []
    f=lambda k:[u for _,b,u in S if k in(None,b)];o=dict(spec=j,script=os.path.basename(sh),rc=r,seconds=round(t,1),busy={k or 'all':round(sum(f(k))/max(len(f(k)),1),1) for k in(None,'load','prompts','steps','end')},samples={k:len(f(k)) for k in('load','prompts','steps','end')},t346=json.loads(T[-1][7:]) if T else None)
    json.dump(dict(o,all=S),open(f'{L}{j}.t378.json','w'));print('[time]',json.dumps(o),flush=True);return r
def same(a,b):
    """the output files of two runs of ONE spec: cmp, byte for byte (.info.json, .p163.json hold times and memory: told, not judged)"""
    import glob,numpy as np;bad=[];F=[{f[len(O+n):] for f in glob.glob(O+n+'.jsonl*')} for n in(a,b)];F[0]==F[1] and '.jsonl' in F[0] or bad.append(('files',sorted(F[0]^F[1])));t=[]
    for x in sorted(F[0]&F[1]):
        if x.endswith(('.info.json','.p163.json')): continue
        r=subprocess.run(['cmp',O+a+x,O+b+x],capture_output=True,text=True);t.append(x)
        if r.returncode:
            bad.append(x);print('[cmp]',r.stdout.strip() or r.stderr.strip())
            if x.endswith('.npz'): p,q=(np.load(O+n+x,allow_pickle=True) for n in(a,b));print('[cmp]   arrays that differ',[k for k in sorted({*p.files,*q.files}) if k not in p.files or k not in q.files or p[k].tobytes()!=q[k].tobytes()])
    y=[[l for l in open(L+n+'_pk.log',errors='replace') if re.match(r'\[(s159|j149|d371|j107|two139u|br190)\]|\[c365\] cuts',l)] for n in(a,b)];d=[(u,v) for u,v in zip(*y) if u!=v];(d or len(y[0])!=len(y[1])) and bad.append(('log lines',len(y[0]),len(y[1]),d[:1]))
    at=[bool(re.search(r"^\[nb378\] end: changed \['pkv179k'.*uploads [1-9]",open(L+n+'_pk.log',errors='replace').read(),re.M)) for n in(a,b)];at==[False,True] or bad.append(('layer at work in',at));G=[json.loads(l) for l in open(O+a+'.jsonl')] if '.jsonl' in F[0] else [];m=[json.load(open(O+n+'.jsonl.p163.json')).get('peak') if os.path.exists(O+n+'.jsonl.p163.json') else None for n in(a,b)]
    print(f"[cmp] {a} {b}: {len(G)} rows, {sum(len(g['gen']) for g in G)} tokens, {len(t)} files {t}, {len(y[0])} log lines of cuts and checks: {'the same' if not bad else 'NOT the same '+str(bad)[:1500]}; peak memory {m}",flush=True);print(f'cmp378 {a} {b}','same' if not bad else 'DIFFERENT');return not bad
def speed(a,b):
    a,b=(json.load(open(f'{L}{j}.t378.json')) for j in(a,b));x,y=a['t346'],b['t346'];assert x['steps']==y['steps'],('other number of steps',x['steps'],y['steps']);n=x['steps']
    print(f"[speed] {'':24s}{'without':>10s}{'with':>10s}")
    for k in('prompt_s','state_cuts_s','kv_cuts_s','checks_s','leave_s','steps_s','rest_s','after_first_prompts_s','all_s'): print(f'[speed] {k:24s}{x[k]:10.1f}{y[k]:10.1f}')
    print(f"[speed] {'whole script, s':24s}{a['seconds']:10.1f}{b['seconds']:10.1f}")
    for k in('all','prompts','steps'): print(f"[speed] {'card busy %, '+k:24s}{a['busy'][k]:10.1f}{b['busy'][k]:10.1f}")
    u,v=x['after_first_prompts_s'],y['after_first_prompts_s'];print(f"SPEED x {x['all_s']/y['all_s']:.3f} (prompts and steps, model load left out); steps alone x {u/v:.3f}, {u/n*1e3:.1f} -> {v/n*1e3:.1f} ms a step over {n} steps");return True
if __name__=='__main__':
    m=sys.argv[1]
    if m in('cpu','gpu'): sys.exit(not unit(m=='gpu'))
    if m=='time': sys.exit(run(*sys.argv[2:4]))
    if m=='same': sys.exit(not same(*sys.argv[2:4]))
    if m=='speed': sys.exit(not speed(*sys.argv[2:4]))
    sys.exit(2)
