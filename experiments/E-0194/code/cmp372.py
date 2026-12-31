"""cmp372.py cpu | gpu (container; started by test372.sh): is hy372.py the replay of hy363q.py? Files go to E-0194/t372/ only. LAST LINE 'PASS ..' or 'FAIL ..'
cpu  tiny random Falcon-H1 and Nemotron-H (transformers' own classes, FP32), hy363q.py with 'cuda' read as 'cpu', invented arms that use every key; so a wrong place, mask, cut time or order cannot hide in rounding.
     BARS  safe, one text, old draws: equal bit for bit. fast / graph's lengths and masks (no graph on a CPU), one text and three texts of 300, 37, 150 tokens in one batch: v = mean |KL - old KL| / mean KL (floor 1e-4) of an arm; median arm <= 3e-3, worst arm <= .05
           Measured on a stand-in model (transformers 4 host, 12-31): the OLD program with its embedding changed by 1e-7: median 3e-4 to 9e-4, worst .002 to .02 (one state value rounded to the other side at a fold); hy372.py the same, 2e-4 to 6e-4, .002 to .02.
           Faults put in on purpose: a pad column seen, K block, V code, cuts or fold one token off, positions + 1: median .009 to .28. So the median tells noise from a fault; the card's BF16 noise could hide one, which is why this part comes first
gpu  Falcon-H1R-7B, one load for all runs
 (a) rq363q_h1r7_a0, 7 arms, 512 tokens, same seed. safe = old bit for bit (needed only if the old program repeats itself bit for bit, which is tried on 64 tokens). fast and graph with the old draws: size of the difference
 (b) nearest arms (exact, SP, P4, P5, P6) of texts 0, 1, 2 (prompts 7476, 795, 164), 384 tokens: hy372 graph with all three in one batch against hy363q.py one by one. YARDSTICK: hy363q.py with every arm twice in the batch (5 -> 10 rows): nothing but the batch size changes
 (c) seconds a token, whole loop unmeasured; then 99 tokens with a wait for the card around every phase (own time of each; the waits slow both)
 UNIT of a difference  s = mean |d| / mean sqrt(KL). KL is quadratic in the logit error e: noise f on top of e adds 2 e f + f^2, so |d| grows as sqrt(KL), and s compares arms of different KL
 BARS  yardstick and new are two draws of one kind of noise, so their sizes should agree up to the spread of a mean over 384 correlated tokens:
   sum of s over the 12 pairs (text, arm) new / yardstick <= 1.5; no pair above 3 x the larger of its own and the mean yardstick; signed: |sum d| / sum KL over all pairs <= max(1 %, 3 x yardstick's) (a systematic error, e.g. a cut one token off, does not average out)
   (a) fast, graph: mean s over the arms <= 1.5 x, no arm above 3 x the mean yardstick s of text 0 (a stochastic arm shares the old draws here)
   (c) recorded steps really played (> 90 %), and hy372 graph takes <= half the old time a token, else it is not worth the change
 The stochastic arms in a many-text batch have other draws: their KL sums are printed beside the old ones, no bar (law: same grid, same uniform numbers, test363 of hy363q.py)"""
import json,os,sys,time,types,importlib,numpy as np,torch
C=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,C);SEED=372;OK=[]
def bar(n,v,b,ok=None): ok=bool(v<=b) if ok is None else bool(ok);OK.append((n,ok));print(('  ok   ' if ok else '  MISS ')+n,v,'bar',b,flush=True)
def dirs(H,N,R):
    for d in('E-0191/specs','E-0194/b'): os.makedirs(R+d,exist_ok=True)
    H.A_=N.A_=R
def spec(R,n,J): json.dump(J,open(R+f'E-0191/specs/{n}.json','w'))
def out(R,n): return np.load(R+f'E-0194/b/{n}.jsonl.kl.npz')['kl']
def seeded(H):
    """hy363q.py sets no seed: set one after every prompt, where hy372.py sets its own; and note when the loop runs"""
    p,s=H.prompt,H.step_scan;H.n_=0;H.tt=[]
    def prompt(m,x): r=p(m,x);(torch.manual_seed(SEED+H.n_) if H.old else None);H.n_+=1;H.tt=[];return r
    def scan(m,*a):
        if m is H.g.M[0]: H.tt.append(time.time())
        return s(m,*a)
    H.prompt,H.step_scan,H.old=prompt,scan,False
def old(H,n): H.old=True;H.n_=0;H.replay(n);H.old=False;t=H.tt;return (t[-1]-t[0])/max(1,len(t)-1)
def new(N,*n,mode,texts=1,draw='',seed=SEED): os.environ.update(HY_MODE=mode,HY_TEXTS=str(texts),HY_DRAW=draw,HY_SEED=str(seed) if seed is not None else '');N.replay(*n,model=N.g.model);return N.g.sec
# ---------------------------------------------------------------- cpu
def cpuold():
    m=types.ModuleType('hy363q');m.__file__=C+'/hy363q.py';exec(compile(open(m.__file__).read().replace("'cuda'","'cpu'"),'hy363q_cpu','exec'),m.__dict__);sys.modules['hy363q']=m;return m
def tiny(kind):
    torch.manual_seed(5);mod=importlib.import_module(f'transformers.models.{kind}.modeling_{kind}')
    if kind=='falcon_h1':
        from transformers import FalconH1Config,FalconH1ForCausalLM as M;c=FalconH1Config(vocab_size=97,hidden_size=64,intermediate_size=96,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,mamba_d_ssm=64,mamba_n_heads=2,mamba_d_head=32,mamba_d_state=16,mamba_n_groups=1,mamba_chunk_size=16,mamba_rms_norm=True,mamba_norm_before_gate=False)
    else:
        from transformers import NemotronHConfig,NemotronHForCausalLM as M;c=NemotronHConfig(vocab_size=97,hidden_size=64,intermediate_size=96,layers_block_type=['linear_attention','mlp','full_attention','linear_attention','full_attention'],num_attention_heads=4,num_key_value_heads=2,head_dim=16,ssm_state_size=16,mamba_num_heads=4,mamba_head_dim=40,n_groups=2,chunk_size=16)
    c._attn_implementation='eager';m=M(c).eval().requires_grad_(False)
    for p in m.parameters():
        if p.dim()==2: p.normal_(0,1/p.shape[1]**.5)
    return m,mod
def hook(H,N,m,mod):
    for x in m.modules():
        if hasattr(x,'dt_bias'): x.dt_bias.fill_(-3.)
    H.patch(mod);M=[x for x in m.modules() if hasattr(x,'A_log') and hasattr(x,'dt_bias')];A=[x for x in m.modules() if hasattr(x,'k_proj') and hasattr(x,'layer_idx')];H.g.sl={x.layer_idx:i for i,x in enumerate(M)};H.g.al={x.layer_idx:i for i,x in enumerate(A)};H.g.M,H.g.A=M,A;H.load=lambda *a:m;N.attach(m,mod)
def arms(rng,L,h,A,hk,T,sto):
    """invented queues: start widths, random cuts of state and KV, some KV units exact until a late cut"""
    o=[dict(name='exact')]
    for a in range(4 if sto else 3):
        W=[8,6,4,3,2];q={(l,i):int(rng.integers(0,3)) for l in range(L) for i in range(h)};k={(z,r,i):int(rng.choice([4,3,16])) for z in range(A) for r in(0,1) for i in range(hk)};e=dict(name=f'q{a}',state=[[l,i,W[w]] for (l,i),w in q.items()],kv=[[*u,w] for u,w in k.items() if w<16 or rng.random()<.5]);ev=[]
        for t in sorted(rng.integers(0,T,14).tolist()):
            if rng.random()<.5:
                u=list(q)[rng.integers(len(q))]
                if q[u]<4: q[u]+=1;ev.append([t,'s',*u,W[q[u]]])
            else:
                u=list(k)[rng.integers(len(k))];w=4 if k[u]==16 else k[u]-1
                if w>=2: k[u]=w;ev.append([t,'k',*u,w])
        e['ev']=ev
        if sto: e['basis']=[None,1,[[l,i,[4,3,2]] for l in range(L) for i in range(0,h,2)],[[0,0]]][a]
        o.append(e)
    if not sto: o+=[dict(name='int',state=4,kv=3),dict(name='nx',state=3,nx=1,wq=['int8','fp8']),dict(name='rs',state=2,rs=3),dict(name='wq',state=16,wq='fp8')]
    return o
@torch.no_grad()
def cpucheck(H,N,m,mod,R,kind,T=230):
    hook(H,N,m,mod);dirs(H,N,R);seeded(H);x=H.g.M[0];hk=H.g.A[0].k_proj.out_features//H.g.A[0].head_dim;rng=np.random.default_rng(3);tk=lambda n:rng.integers(3,97,n).tolist();rows=[dict(rid=f't{i}',prompt_ids=tk(p),gen=tk(n)) for i,(p,n) in enumerate(((300,T),(37,T),(150,T-60)))];ar=lambda s:arms(rng,len(H.g.M),x.num_heads,len(H.g.A),hk,T,s);J=dict(model='tiny',T=T)
    def dif(a,b,n):
        assert (np.isnan(a)==np.isnan(b)).all(),n;v=[float(np.nanmean(np.abs(x-y))/max(np.nanmean(y),1e-4)) for x,y in zip(a.reshape(-1,a.shape[-1]),b.reshape(-1,b.shape[-1])) if np.nansum(y)>1e-6]
        if not v: print(f'  NOT TESTED {kind} {n}: no arm of this tiny model has a KL above 0 (its state hardly reaches the logits); the card part tests it on the real model',flush=True);return
        bar(f'{kind} {n}: median arm',float(f'{np.median(v):.1e}'),3e-3);bar(f'{kind} {n}: worst arm',float(f'{max(v):.1e}'),.05)
    for nm,sto in(('sto',True),('near',False)):
        spec(R,nm,dict(J,arms=ar(sto),rows=rows[:1]));old(H,nm);o=out(R,nm);print(kind,nm,'mean KL',np.nanmean(o,-1).round(4).tolist())
        new(N,nm,mode='safe',draw='old');bar(f'{kind} {nm}: safe = old bit for bit, largest |d|',float(np.nanmax(np.abs(out(R,nm)-o))),0.)
        for md in('fast','graph'): new(N,nm,mode=md,draw='old');dif(out(R,nm),o,f'{nm} {md} one text')
        if sto: new(N,nm,mode='graph');s=np.nansum(out(R,nm),-1)[0,1:]/np.nansum(o,-1)[0,1:];print('  other draws: KL sum new / old by arm',s.round(2).tolist())
    spec(R,'open',dict(J,arms=[dict(name='exact'),dict(name='a',state=3,al=.5),dict(name='b',state=3,open=1,fix=1)],rows=rows[1:2]))
    old(H,'open');o=out(R,'open');new(N,'open',mode='safe');bar(f'{kind} al, open, fix: safe = old, largest |d|',float(np.nanmax(np.abs(out(R,'open')-o))),0.);new(N,'open',mode='fast');dif(out(R,'open'),o,'al, open, fix fast');H.g.fx=None;H.g.amp=None
    sp=dict(J,arms={r['rid']:ar(False)[:6-i] for i,r in enumerate(rows)},rows=rows);spec(R,'many',sp);old(H,'many');o=out(R,'many')
    for i,r in enumerate(rows): spec(R,f'many{i}',dict(J,arms=sp['arms'][r['rid']],rows=[r]))
    for md in('safe','fast','graph'): new(N,'many',mode=md,texts=0);dif(out(R,'many'),o,f'three texts in one batch, {md}')
    new(N,*[f'many{i}' for i in range(3)],mode='graph',texts=2);z=np.full_like(o,np.nan)
    for i in range(3): y=out(R,f'many{i}')[0];z[i,:len(y)]=y
    dif(z,o,'three SPECs put together, two texts a batch')
def cpu():
    H=cpuold();import hy372 as N,tempfile;N.DEV='cpu'
    for kind in('falcon_h1','nemotron_h'):
        with tempfile.TemporaryDirectory() as d: cpucheck(H,N,*tiny(kind),d+'/',kind)
        H=cpuold();sys.modules.pop('hy372');import hy372 as N;N.DEV='cpu'
# ---------------------------------------------------------------- gpu
class Prof:
    """own time of each phase inside the token loop, the card waited for at both ends"""
    def __init__(s,M,names,model): s.M,s.t,s.st,s.sv=M,{},[],[];[s.wrap(M,n,n) for n in names];s.wrap(model,'forward','model, the rest')
    def wrap(s,o,n,k):
        f=getattr(o,n);s.sv.append((o,n,f,n in vars(o)))
        def w(*a,**kw):
            if s.M.g.mode!='step': return f(*a,**kw)
            torch.cuda.synchronize();t=time.time();s.st.append(0.);r=f(*a,**kw);torch.cuda.synchronize();d=time.time()-t;s.t[k]=s.t.get(k,0)+d-s.st.pop()
            if s.st: s.st[-1]+=d
            return r
        setattr(o,n,w)
    def end(s,n,tot):
        for o,k,f,own in s.sv: setattr(o,k,f) if own else delattr(o,k)
        print(f'{n}: {tot:.4f} s a token with waits; of it',{k:round(v/99,4) for k,v in sorted(s.t.items(),key=lambda u:-u[1])},'loop itself',round(tot-sum(s.t.values())/99,4),flush=True)
def gpu():
    import hy363q as H,hy372 as N;S='/SSD/actquant_rloop/';R=S+'E-0194/t372/';rd=lambda n:json.load(open(S+f'E-0191/specs/{n}.json'));t0=time.time();a0=rd('rq363q_h1r7_a0');model=N.load(a0['model'],torch.bfloat16);H.load=lambda *a:model;dirs(H,N,R);seeded(H);print('loaded',round(time.time()-t0),'s',torch.cuda.get_device_name(),'torch',torch.__version__,flush=True)
    cut=lambda J,T:dict(J,T=T);spec(R,'a512',cut(a0,512));spec(R,'a64',cut(a0,64));spec(R,'a99',cut(a0,99));dn=lambda d,k:np.abs(d).mean(-1)/np.maximum(np.sqrt(np.maximum(k,0)).mean(-1),1e-12)
    print('\n(a) one text, 512 tokens',flush=True);so=old(H,'a512');o=out(R,'a512')[0];old(H,'a64');same=np.array_equal(out(R,'a64')[0],o[:,:64]);print('old program repeats itself bit for bit on 64 tokens:',same)
    ss=new(N,'a512',mode='safe',draw='old');y=out(R,'a512')[0];d=np.abs(y-o);ne=np.argwhere(d>0);print('safe against old: largest |d| by arm',d.max(-1).tolist(),'first token that differs',int(ne[:,1].min()) if len(ne) else None)
    if same: bar('(a) safe = old bit for bit, largest |d|',float(d.max()),0.)
    else: print('  no bar on bits: the old program does not repeat itself')
    A={'safe':dn(y-o,o)[1:]} if not same else {}
    sf=new(N,'a512',mode='fast',draw='old');A['fast']=dn((yf:=out(R,'a512')[0])-o,o)[1:];sg=new(N,'a512',mode='graph',draw='old');pl=N.g.played/512;yg=out(R,'a512')[0];A['graph']=dn(yg-o,o)[1:];nm=[q['name'] for q in a0['arms'][1:]]
    for n,q in(('old',o),('fast',yf),('graph',yg)): print(f'  KL sum {n:6}',dict(zip(nm,q[1:].sum(-1).round(3).tolist())))
    print('\n(b) nearest arms, three texts, 384 tokens',flush=True);ar={};rows=[]
    for i in range(3): p,q=rd(f'rq363q_h1r7_a{i}'),rd(f'rq363q_h1r7_b{i}');ar[p['rows'][0]['rid']]=[u for u in p['arms']+q['arms'] if u['name'] in('SP','P4','P5','P6')];rows+=p['rows']
    ar={k:[dict(name='exact')]+v for k,v in ar.items()};assert not any(u.get('basis') for v in ar.values() for u in v);spec(R,'b1',dict(model=a0['model'],T=384,arms=ar,rows=rows));spec(R,'b2',dict(model=a0['model'],T=384,arms={k:v+v for k,v in ar.items()},rows=rows))
    old(H,'b1');o1=out(R,'b1')[:,1:];old(H,'b2');o2=out(R,'b2')[:,1:5];sm=new(N,'b1',mode='graph',texts=0);n1=out(R,'b1')[:,1:];plm=N.g.played/384;nt=len(N.g.tx);ys,ns=dn(o2-o1,o1),dn(n1-o1,o1);print('texts in the last batch',nt,'\n  mean KL old',o1.mean(-1).round(5).tolist(),'\n  s yardstick',ys.round(5).tolist(),'\n  s new      ',ns.round(5).tolist(),'\n  mean |d| yardstick',np.abs(o2-o1).mean(-1).round(6).tolist(),'new',np.abs(n1-o1).mean(-1).round(6).tolist())
    y=float(ys.mean());bar('(b) three texts really in one batch',nt,3,nt==3);bar('(b) s new / yardstick, all pairs',round(float(ns.sum()/ys.sum()),3),1.5);bar('(b) worst pair',round(float((ns/np.maximum(ys,y)).max()),3),3);sg_=lambda z:abs(float((z-o1).sum()))/float(o1.sum());bar('(b) signed difference of the KL sum',round(sg_(n1),5),max(.01,round(3*sg_(o2),5)))
    y0=float(ys[0].mean())
    for n,v in A.items(): print('  (a)',n,'s by arm',dict(zip(nm,v.round(5).tolist())),'yardstick text 0',round(y0,5));bar(f'(a) {n}: mean s / yardstick',round(float(v.mean()/y0),3),1.5);bar(f'(a) {n}: worst arm / yardstick',round(float(v.max()/y0),3),3)
    print('\n(c) time',flush=True);print(f'seconds a token: old one text {so:.4f} | safe {ss:.4f} | fast {sf:.4f} | graph {sg:.4f} (recording counted) | graph, three texts of 5 arms {sm:.4f} = {sm/3:.4f} a text')
    bar('(c) steps played as a graph, share',round(min(pl,plm),3),'> .9',min(pl,plm)>.9);bar('(c) graph / old, one text',round(sg/so,3),.5)
    p=Prof(H,['fold','step_scan','step_att','put','setkv'],model);t=old(H,'a99');p.end('old',t);p=Prof(N,['fold','step_scan','step_att','after','put','cuts','klrow'],model);t=new(N,'a99',mode='fast',draw='old');p.end('new, fast',t)
    print('\nstochastic arms, other draws (no bar)');new(N,'a512',mode='graph',seed=SEED+1);y=out(R,'a512')[0];print('  KL sum old / new by arm',{n:(round(float(a),2),round(float(b),2)) for n,a,b in zip(nm,o[1:].sum(-1),y[1:].sum(-1))})
if __name__=='__main__':
    dict(cpu=cpu,gpu=lambda:torch.no_grad()(gpu)())[sys.argv[1]]();bad=[n for n,k in OK if not k];print(f'PASS {sys.argv[1]}: {len(OK)} bars' if OK and not bad else f'FAIL {sys.argv[1]}: {bad}',flush=True);sys.exit(bool(bad) or not OK)
