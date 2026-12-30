"""eng322ct.py cpu | comp | gpu: tests of eng322c.py against hy322c.py's one-text replay (its own text runs; only the logits are picked up on the way)
cpu   (gs14cpu.sh, small random model) 1 codes and scan: same inputs into both -> decoded states equal bit for bit; 2 whole path, FP32 and BF16 weights: three texts x (fixed widths, two changing plans) in ONE batch against the replay, and each row alone; ledger = sol322c.check; 3 serve: seeded texts the same in 1 and 3 rows, reasons, restart
comp  every compiled function against its plain text on random data (CPU here; gpu runs the same on the card first)
gpu   (container, one L40S) b parity on 2 given texts of 1,024 tokens, plan J of specs rr322_nemo4b_1 / _3; c speed, each twice (the second pass has nothing left to compile; read its last "tok/s now"): 48 rows x 512 new tokens, then 48 rows that start at about 5,000 cached tokens x 128 new. LAST LINE '[eng322t] DONE'"""
import json,os,shutil,sys,tempfile,time,types,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E,sol322c as S
from hyb322c import codec
def reference(path,tmp,dev,dt):
    """hy322c.py's module with its model loaded once; run(rows, arms, T) -> logits [text][token, arm, vocabulary], KL [text, arm, token], decoded states of the last text"""
    f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'hy322c.py');t=open(f).read()
    if dev=='cpu': t=t.replace("'cuda'","'cpu'")
    if dt==torch.float32: assert t.count('dtype=torch.bfloat16,device_map')==1;t=t.replace('dtype=torch.bfloat16,device_map','dtype=torch.float32,device_map')
    H=types.ModuleType('ref322');H.__file__=f;exec(compile(t,f,'exec'),H.__dict__);H.A_=tmp+'/';[os.makedirs(f'{tmp}/{d}',exist_ok=True) for d in('E-0191/specs','E-0194/b')];model=H.load(path);rec=[]
    def call(**k): o=model(**k);rec.append(o.logits[:,-1].cpu());return o
    H.load=lambda p:call
    def run(rows,arms,T):
        rec.clear();json.dump(dict(model=path,T=T,rows=rows,arms={x['rid']:a for x,a in zip(rows,arms)}),open(tmp+'/E-0191/specs/t.json','w'));H.replay('t');o=[];i=0
        for x,a in zip(rows,arms): n=min(T,len(x['gen']));o.append(torch.stack([rec[i].expand(len(a),-1)]+rec[i+1:i+n]));i+=n
        assert i==len(rec);return o,np.load(tmp+'/E-0194/b/t.jsonl.kl.npz')['kl'],{H.g.sl[j]:v for j,v in H.g.S.items()}
    return H,model,run
@torch.no_grad()
def forced(e,rows,T):
    """rows [(x, plan)], given tokens -> logits [token, row, vocabulary], largest ledger a row"""
    lg=[torch.stack([e.admit(r,x['prompt_ids'],x['rid'],p) for r,(x,p) in enumerate(rows)])];m=[0]*len(rows);b=[]
    for t in range(T):
        e.events([(r,*q[1:]) for r,(_,p) in enumerate(rows) for q in p['ev'] if q[0]==t]);m=[max(a,e.ledger(r)) for r,a in enumerate(m)];b.append(lg[-1].cpu())
        if t+1<T: lg=[e.step([x['gen'][t] for x,_ in rows])]
    return torch.stack(b),m
def state(e,r):
    o=torch.zeros(e.L*e.H,e.N,e.V)
    for w in E.SW: j=np.flatnonzero(e.sw[:,r]==w);i=torch.from_numpy((j//e.H*e.R+r)*e.H+j%e.H);o[torch.from_numpy(j)]=E.decode(e.sb[w][i],e.sr[w][i],e.sc[i],w)
    return o.view(e.L,e.H,e.N,e.V)
def codes(e,st,l):
    """share of codes of layer l that are not the replay's: its decoded state over the engine's scales, to the nearest level"""
    n=0
    for r in range(e.R):
        for h in range(e.H): i=torch.tensor([(l*e.R+r)*e.H+h]);w=int(e.sw[l,r,h]);one=E.decode(E.pack(torch.full((1,e.N,e.V),{2:2}.get(w,2**(w-1)),dtype=torch.uint8),w),e.sr[w][i],e.sc[i],w)[0];q=E.level(E.unpack(e.sb[w][i],w),w)[0];z=st[l][1+r,h]/one;n+=((z-q).abs()>(1. if w==2 else .5)).float().mean().item()
    return n/e.R/e.H
def kcode32(t,w,ax): L=2**w-1;lo,hi=t.amin(ax,keepdim=True),t.amax(ax,keepdim=True);d=((hi-lo)/L).clamp_min(1e-10);return E.pack(((t-lo)/d).round().clamp(0,L).to(torch.uint8),w),torch.stack([lo,d],-1)
def kl(a,b): a,b=a.float().log_softmax(-1),b.float().log_softmax(-1);return (a.exp()*(a-b)).sum(-1)
def cpu():
    from transformers import AutoConfig,AutoModelForCausalLM
    torch.manual_seed(0);tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng322_');C=dict(model_type='nemotron_h',hybrid_override_pattern='M-M*M-*M-',mamba_num_heads=8,mamba_head_dim=80,ssm_state_size=128,n_groups=2,num_attention_heads=6,num_key_value_heads=2,head_dim=64,hidden_size=96,intermediate_size=192,vocab_size=101,conv_kernel=4,expand=2,chunk_size=32,num_hidden_layers=9,use_mamba_kernels=False,layer_norm_epsilon=1e-5,eos_token_id=2)
    try:
        os.makedirs(tmp+'/g');json.dump(C,open(tmp+'/g/config.json','w'));k=dict(C);k.pop('model_type');m=AutoModelForCausalLM.from_config(AutoConfig.for_model('nemotron_h',**k));
        with torch.no_grad(): [p.mul_(4) for n,p in m.named_parameters() if n.endswith('proj.weight')];m.lm_head.weight.mul_(20)      # a flat random model would show no error at all
        m.save_pretrained(tmp+'/m');geo=tmp+'/g';g=S.geo(geo);rg=np.random.default_rng(0)
        # 1
        i=torch.randint(-2**31,2**31,(20000000,)).to(torch.int32);x=i.view(torch.float32);x=torch.cat([x[x.isfinite()&(x.abs()<3e38)],torch.randn(10**6)*1e-5,torch.arange(-4096,4097)*2.**-25,(torch.randn(10**6)*1024).round()/1024*(1+2.**-11),torch.zeros(2)]);assert torch.equal(E.hf(x),x.clamp(-65504,65504).half().float()) and torch.equal(E.bf(x),x.bfloat16().float())
        for w in E.SW:
            x=torch.randn(6,128,80)*torch.rand(6,1,1)*5;b,r,c=E.encode(x,w);assert b.shape[-1]==10*w and torch.equal(E.decode(b,r,c,w),codec(x,w)),w;q=torch.randint(0,2**w,(5,80),dtype=torch.uint8);assert torch.equal(E.unpack(E.pack(q,w),w),q.float())
        H,model,run=reference(tmp+'/m',tmp,'cpu',torch.float32);e=E.Engine(model,geo,3,1024,False,(5,3,4));R=3;e.on[:]=True;e.sw[:]=rg.choice(E.SW,e.sw.shape);e.tw[:]=e.sw;X=torch.randn(e.L,R,e.H,e.N,e.V);H.g.S={m.layer_idx:X[l].clone() for l,m in enumerate(H.g.M)};H.g.bits=[torch.from_numpy(e.sw[l]).clone() for l in range(e.L)];d=0
        for j in H.g.S: H.g.S[j]=H.codech(H.g.S[j],H.g.bits[H.g.sl[j]])
        for w in E.SW: j=np.flatnonzero(e.sw.reshape(-1)==w);e.put(w,torch.from_numpy(j),X.flatten(0,2)[torch.from_numpy(j)])
        e.lists(True,False)
        for t in range(36):
            if t in(4,20):
                for l,r,h in zip(*np.nonzero(rg.random(e.sw.shape)<.3)): w=int(rg.choice([w for w in E.SW if w<=e.tw[l,r,h]]));e.tw[l,r,h]=w;H.g.bits[l][r,h]=w
            e.mask=torch.arange(8)<torch.from_numpy(e.pend)[:,None,None];H.g.fold=(t+1)%9==0
            for l,m in enumerate(H.g.M): a=[torch.randn(R,z) for z in(e.H*e.V,e.Gr*e.N,e.Gr*e.N,e.H)];y=e.scan(l,m,*a);z=H.step_scan(m,a[0][:,None],a[1][:,None],a[2][:,None],a[3][:,None])[:,0];d=max(d,float((y-z).abs().max()/z.abs().max()))
            if e.queue(): e.lists(True,False)
            if H.g.fold: assert all(torch.equal(state(e,r)[l],H.g.S[m.layer_idx][r]) for r in range(R) for l,m in enumerate(H.g.M)),t
        print('1 codes = codec(); states of 3 rows, 4 layers equal bit for bit at 4 folds, widths of all kinds, 2 changes; outputs of a read: largest difference / largest value %.1e'%d,flush=True);assert d<1e-5
        # 2
        T=280;rows=[dict(rid=f't{i}',prompt_ids=rg.integers(3,101,P).tolist(),gen=rg.integers(3,101,T).tolist()) for i,P in enumerate((300,171,100))];sp=np.sort(rg.lognormal(-14,2,(g['L'],g['H'],5)),-1);kp=np.sort(rg.lognormal(-14,2,(g['A'],2,g['Hk'],3)),-1);O=S.queue(g,sp,kp);arms=[]
        fix=lambda a,b:dict(state=[[l,h,a] for l in range(g['L']) for h in range(g['H'])],kv=[[a_,r,h,b] for a_ in range(g['A']) for r in(0,1) for h in range(g['Hk'])],ev=[],reach=T)
        for x in rows: P=len(x['prompt_ids']);arms.append([dict(name='exact')]+[dict(p,name=n) for n,p in(('8/4',fix(8,4)),('4/3',fix(4,3)),('2/2',fix(2,2)),('A',S.plan(g,O,P,T,.62*S.full(g,P+T))),('B',S.plan(g,O,P,T,.5*S.full(g,P+T))))])
        print('plans: steps',[[len(a['ev']) for a in b[4:]] for b in arms],'reach',[[a['reach'] for a in b[4:]] for b in arms],'end',arms[0][4]['end'],arms[1][5]['end'],flush=True);assert all(a['ev'] for b in arms for a in b[4:])
        for dt in(torch.float32,torch.bfloat16):
            if dt!=torch.float32: H,model,run=reference(tmp+'/m',tmp,'cpu',dt)
            ref,_,_=run(rows,arms,T);J=[(x,a) for x,b in zip(rows,arms) for a in b[1:]];e=E.Engine(model,geo,len(J),1024,False,(7,5,6));got,mb=forced(e,J,T);R_=torch.cat([q[:,1:] for q in ref],1).float();X_=torch.cat([q[:,:1].expand(-1,5,-1) for q in ref],1).float();own=kl(X_,R_).mean(0);dif=kl(R_,got).mean(0);eng=kl(X_,got).mean(0)
            print('2',dt,'KL a token: replay arm against exact',own.numpy().round(5).tolist(),'\n   engine against exact',eng.numpy().round(5).tolist(),'\n   engine against the replay arm',[f'{v:.1e}' for v in dif],'\n   largest logit difference / std %.1e'%float((got-R_).abs().max()/R_.std()),'median %.1e'%float((got-R_).abs().median()/R_.std()),flush=True)
            for name,t in [('FP32',10),('FP32',19),('FP32',46),('FP32',271)]*(dt==torch.float32)+[('FP16',10),('FP16',271)]:       # FP32: the KV scales as the replay keeps them
                _,_,st=run(rows[-1:],arms[-1:],t);e2=E.Engine(model,geo,5,1024,False,(7,5,6));kc=E.kcode
                if name=='FP32': e2.ks=[z.float() for z in e2.ks];E.kcode=kcode32
                forced(e2,J[-5:],t);E.kcode=kc;print('   whole path, KV scales',name,'after',(t-1)//9,'folds: state codes that differ, by layer (attention comes after layers 2 and 3), 5 arms together',[f'{codes(e2,st,l):.1e}' for l in range(e2.L)],flush=True)
            al=[];
            for i in(3,8,12): e1=E.Engine(model,geo,1,1024,False,(7,5,6));o,_=forced(e1,[J[i]],T);al.append(float(kl(got[:,i:i+1],o).mean()))
            print('   row in the batch of 15 (three lengths) against the same row alone, KL a token',[f'{v:.1e}' for v in al],flush=True)
            for (x,a),b in zip(J,mb):
                if a['reach']==T: w=S.check(g,dict(a),len(x['prompt_ids']),T,0);assert abs(w-b)<1e-3,(a['name'],w,b)
            print('   ledger = sol322c.check for every plan that reaches the end',flush=True);assert (float((dif/own).max())<1e-3 and max(al)<1e-6) if dt==torch.float32 else float(dif.max())<2*max(al),'BF16: the last bits of the model itself move a row by max(al) when only its batch changes; the engine may be no further from the replay than twice that'
            if dt==torch.float32: E32=E.Engine(model,geo,3,1024,False,(7,5,6)),E.Engine(model,geo,1,1024,False,(7,5,6))
        # 3
        rw=[]
        for i in range(7): P=int(rg.integers(90,330));mx=[40,200,150,9,170,260,120][i];cap=(.55 if i%2 else .62)*S.full(g,P+mx);rw.append(dict(id=f'q{i}',prompt_ids=rg.integers(3,101,P).tolist(),seed=i,max=mx,cap=cap,plan=S.plan(g,O,P,mx,cap)))
        x=rw[4];P=len(x['prompt_ids']);x['cap']=g['L']*g['H']*g['sb'][2]+g['win']+P//128*g['A']*g['Hk']*sum(g['kb'][2])+1;x['plan']=S.plan(g,O,P,x['max'],x['cap']);print('3 reaches',[x['plan']['reach'] for x in rw],'of',[x['max'] for x in rw]);J=dict(stop=[2],samp=dict(temperature=1.,top_p=.95),rows=rw);o=[]
        for i,e in enumerate(E32): E.serve(e,J,f'{tmp}/o{i}',str);o.append({q['id']:q for q in map(json.loads,open(f'{tmp}/o{i}'))})
        b=open(tmp+'/o0','rb').read();k=b.index(b'\n')+1;open(tmp+'/o2','wb').write(b[:k+50]);E.serve(E32[0],J,tmp+'/o2',str);q2=[]
        for l in open(tmp+'/o2'):
            try: q2.append(json.loads(l))
            except ValueError: pass
        print('  ',{i:(q['n'],q['reason'],round(q['bytes']/q['cap'],3)) for i,q in o[0].items()});assert o[0]==o[1]=={q['id']:q for q in q2} and len(q2)==7 and any(q['reason']=='full' and 0<q['n']==x['plan']['reach']<x['max'] for q,x in((o[0][x['id']],x) for x in rw));print('   tokens and records the same in 3 rows, 1 row and after a restart with a cut line');print('TEST PASS',flush=True)
    finally: shutil.rmtree(tmp)
def comp(dev='cpu'):
    torch._dynamo.config.automatic_dynamic_shapes=False;torch.manual_seed(0);ok=True;R=lambda *a:torch.randn(a,device=dev);N,V,D,n=128,80,128,300;m=64;ix=lambda:torch.randint(0,n,(m,),device=dev);st=lambda w:E.encode(R(n,N,V)*3,w);kv=lambda k,w:E.kcode(R(n,128,D),w,k-2)
    A=[(f,w,mk) for w in E.SW for f,mk in((E.fold,lambda w:(*st(w),ix(),R(m,9,V),R(m,9,N),torch.rand(m,9,device=dev))),(E.encode,lambda w:(R(m,N,V)*3,)),(E.read,lambda w:(*st(w),ix(),R(m,N))))]+[(f,w,mk) for w in E.KW for f,mk in((E.score,lambda w:(*kv(0,w),ix(),R(m,5,D))),(E.mix,lambda w:(*kv(1,w),ix(),R(m,5,128))))]
    for f,w,mk in A:
        t=time.time();a=mk(w);h=E.own(f,w);x,y=torch.compile(h,fullgraph=True)(*a),h(*a);t=time.time()-t
        if f is E.encode: q=float((E.unpack(x[0],w)!=E.unpack(y[0],w)).float().mean());s=[float((p!=z).float().mean()) for p,z in zip(x[1:],y[1:])];g=q<1e-3 and max(s)<1e-2;d=f'codes that differ {q:.1e}, row / column scales {s[0]:.1e} {s[1]:.1e}'
        else: q=float((x-y).abs().max()/y.abs().max());g=q<1e-5;d=f'largest difference / largest value {q:.1e}'
        ok&=g;print('COMPILED',f.__name__,w,d,'' if g else 'FAIL',f'({t:.0f} s)',flush=True)
    print('COMPILED','PASS' if ok else 'FAIL',flush=True)
def gpu():
    comp('cuda');A=E.A_+'E-0191/specs/';tmp=tempfile.mkdtemp(dir='/dev/shm',prefix='eng322_')
    try:
        Q=[json.load(open(A+f'rr322_nemo4b_{i}.json')) for i in range(8)];path=Q[1]['model'];T=1024;pl=lambda q:dict([a for a in q['arms'] if a['name']=='J'][0],reach=q['T'])
        rows=[dict(q['rows'][0],gen=q['rows'][0]['gen'][:T]) for q in(Q[1],Q[3])];arms=[[dict(name='exact'),pl(q)] for q in(Q[1],Q[3])];H,model,run=reference(path,tmp,'cuda',torch.bfloat16);ref,_,_=run(rows,arms,T)
        for cp in(False,True):                          # plain torch on the card first, then the compiled functions
            t=time.time();e=E.Engine(model,path,2,2304,cp);got,mb=forced(e,[(x,a[1]) for x,a in zip(rows,arms)],T);f=lambda a,b:torch.cat([kl(a[i:i+128].cuda(),b[i:i+128].cuda()).cpu() for i in range(0,T,128)]);ok=True
            for i,x in enumerate(rows): a,b,c=f(ref[i][:,0],ref[i][:,1]),f(ref[i][:,0],got[:,i]),f(ref[i][:,1],got[:,i]);r=float(b.mean()/a.mean());ok&=.9<r<1.1;print('PARITY','compiled' if cp else 'plain',x['rid'],'KL a token against exact: replay arm %.5f, engine %.5f, ratio %.3f; engine against replay arm %.5f; first 64 tokens %.5f %.5f %.5f'%(a.mean(),b.mean(),r,c.mean(),a[:64].mean(),b[:64].mean(),c[:64].mean()),'ledger',mb[i],'sol322c',S.check(e.g,dict(arms[i][1],ev=[q for q in arms[i][1]['ev'] if q[0]<T],reach=T),len(x['prompt_ids']),T,0),round(time.time()-t),'s',flush=True)
            print('PARITY','compiled' if cp else 'plain','PASS' if ok else 'FAIL',flush=True);del e,got;torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for name,n,far in(('48 rows x 512 new tokens',512,0),('48 rows from about 5,000 cached tokens x 128 new',128,4096)):
            R=[];z=[Q[i] for i in(1,3,5,7)]
            for i in range(48):
                q=z[i%4];x=q['rows'][0];p=pl(q)
                if far:                                    # the widths the plan has reached at that token, and no step after it
                    sw={(l,h):w for l,h,w in p['state']};kw={(a,r,h):w for a,r,h,w in p['kv']}
                    for v in p['ev']: (sw if v[1]=='s' else kw)[tuple(v[2:-1])]=v[-1]
                    p=dict(state=[[*k,w] for k,w in sw.items()],kv=[[*k,w] for k,w in kw.items()],ev=[],reach=10**6)
                R.append(dict(id=f'{i}',group=x['rid'],prompt_ids=x['prompt_ids']+x['gen'][:far],seed=i,max=n,plan=p))
            e=E.Engine(model,path,48,E.room(R),True)
            for k in('first pass, with compiling','second pass'): t=time.time();E.serve(e,dict(stop=[],samp=dict(temperature=1.,top_p=.95),rows=R),f'{tmp}/s{far}{k[0]}',str,every=5.);print('SPEED',name,k,'| whole time with prompts',round(time.time()-t),'s | peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
            del e;torch.cuda.empty_cache()
        print('[eng322t] DONE',flush=True)
    finally: shutil.rmtree(tmp)
if __name__=='__main__': dict(cpu=cpu,comp=comp,gpu=gpu)[sys.argv[1]]()
