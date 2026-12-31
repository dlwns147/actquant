"""test375.py (container, CPU, < 2 min): hy375.py on the tiny random Falcon-H1 of cmp372.py (FP32), 5 invented rows, K 2, plans with KV cuts before the fork, unlike state cuts from the fork on, one arm out of memory. LAST LINE 'PASS ..' or 'FAIL ..'
1 nothing compressed = the model's own whole pass   2 ARM' = ARM to the last token (a CPU row does not depend on its place)   3 all rows of a couple open with the trunk; the fork token is one draw from one set of logits
4 the same answers whatever the batch (6 rows with refills and shifts, 3 rows, 30 rows): tokens, and log p while the tokens agree   5 an ARM's whole text read by hy372.py's own replay (fast) under its plan, with the coupled draws put in: log p; the same with OTHER draws and with the fork cut one fold late must be far off (the test can see a fault)
6 a second run writes nothing; a run cut in the middle completes itself   7 a given text comes back unchanged with the log p of the sampled run"""
import json,os,sys,tempfile,types,zlib,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import cmp372 as Q
OK=[]
def bar(n,ok,v=''): OK.append((n,bool(ok)));print(('  ok   ' if ok else '  MISS ')+n,v,flush=True)
H=Q.cpuold();import hy372 as N;N.DEV='cpu';import hy375 as Y
torch.set_grad_enabled(False);m,mod=Q.tiny('falcon_h1');m.lm_head.weight.mul_(3);m.lm_head.weight[5]*=.3;[b.mamba.out_proj.weight.mul_(6) for b in m.model.layers];Q.hook(H,N,m,mod);g=N.g;d=tempfile.mkdtemp()+'/';Q.dirs(H,N,d);Y.A_=d
L,A,h,_,_,hk,_=Y.dims();rng=np.random.default_rng(1);F=[98,107,116,98,134];TM=420;rows=[]
for i,f in enumerate(F):
    st=[[l,a,8] for l in range(L) for a in range(h)];kv=[[z,r,a,4] for z in range(A) for r in(0,1) for a in range(hk)];com=[[40,'k',0,0,0,3],[71,'k',1,1,1,3]]
    late=[[f+27+5*j,'k',j%A,j%2,(j//2)%hk,3 if j>3 or (j%A,j%2,(j//2)%hk) not in((0,0,0),(1,1,1)) else 2] for j in range(4)];U=[(l,a) for l in range(L) for a in range(h)];o=lambda v:[[f+9*j,'s',*U[k],w] for j,(k,w) in enumerate(v)]
    mk=lambda v,re:dict(state=st,kv=kv,ev=sorted(com+o(v)+late,key=lambda e:e[0]),reach=re)
    rows.append(dict(id=f'r{i}',group=f'r{i}',prompt_ids=rng.integers(3,97,[300,137,150,200,131][i]).tolist(),seed=100+i,fork=f,max=TM,plan=dict(DS=mk([(0,3),(1,2),(2,2)],TM-30*(i==1)),CS=mk([(1,3),(0,2),(3,2)],TM-30*(i==1)))))
SP=dict(model='tiny',stop=[5],samp=dict(temperature=.6,top_p=.95),K=2,dup=2,check=150,rows=rows)
def go(n,b,**k): Q.spec(d,n,dict(SP,**k));os.environ['HY_ROWS']=str(b);Y.run(n,model=m);return [json.loads(l) for l in open(d+f'E-0194/b/{n}.jsonl')]
# how often are the columns moved?
sh=[0];f0=Y.shift
def cnt(x): a=g.n;f0(x);sh[0]+=g.n<a
Y.shift=cnt;a=go('t6',6);bar('1 loop = model (assert in run)',True);D={(q['id'],q['couple'],q['arm']):q for q in a if 'arm' in q};T={k[0]:q for k,q in D.items() if k[1]<0};C=[q for q in a if q.get('kind')]
print('  trunks',{k:(q['n'],q['reason']) for k,q in T.items()},'\n  branches',{k:(q['n'],q['reason']) for k,q in D.items() if k[1]>=0},'\n  first unlike',[(q['id'],q['couple'],q['first']) for q in C],'columns moved',sh[0],'times')
al=[k for k,q in T.items() if q['reason']=='fork'];bar('at least two trunks reach the fork, a row refilled, columns moved',len(al)>=2 and sh[0]>0,(len(al),sh[0]))
bar("2 DS' = DS to the end, log p too",all(D[k[0],k[1],"DS'"]['tokens']==q['tokens'] and D[k[0],k[1],"DS'"]['lp']==q['lp'] for k,q in D.items() if k[2]=='DS'));bar('CS parts from DS somewhere',any(q['first']['CS'] is not None for q in C))
bar('3 trunk opens every branch, fork token and its log p are common',all(q['tokens'][:q['fork']]==T[k[0]]['tokens'] and q['tokens'][q['fork']]==D[k[0],k[1],'DS']['tokens'][q['fork']] and q['lp'][0]==D[k[0],k[1],'DS']['lp'][0] for k,q in D.items() if k[1]>=0))
bar('couples of one row differ',any(D[k,0,'DS']['tokens']!=D[k,1,'DS']['tokens'] for k in al));bar('ends: reach respected, reasons told',all(q['n']<=q['reach'] and (q['tokens'][-1]==5)==(q['reason']=='eos') for k,q in D.items() if k[1]>=0),sorted({q['reason'] for q in D.values()}))
def same(n,E):
    w=[];e=0
    for k,q in D.items():
        if k[1]<0: continue
        p=E[k];j=next((i for i,(x,y) in enumerate(zip(p['tokens'],q['tokens'])) if x!=y),min(len(p['tokens']),len(q['tokens'])));e+=p['tokens']==q['tokens'];c=max(1,j-q['fork']);w.append(np.abs(np.array(p['lp'][:c])-np.array(q['lp'][:c])).max())
    nb=sum(k[1]>=0 for k in D);bar(f'4 {n}: log p while the tokens agree, largest |d| <= 2e-2',max(w)<=2e-2,(f'median {np.median(w):.1e} max {max(w):.1e}, texts the same {e} of {nb}'));bar(f'4 {n}: texts the same >= 80 %',e>=.8*nb)
for b in(3,30): same(f'{b} rows',{(q['id'],q['couple'],q['arm']):q for q in go(f't{b}',b,check=0) if 'arm' in q})
# ---- 5: hy372.py's own replay of the text
def rep(k,key=None,late=0):
    x=next(r for r in rows if r['id']==k[0]);q=D[k];f=x['fork'];y=N.G();y.x=dict(rid=x['group'],prompt_ids=x['prompt_ids'],gen=q['tokens']);p=x['plan'][k[2]];y.ar=[dict(name='exact'),dict(name='a',state=p['state'],kv=p['kv'],ev=[[e[0]+late*(e[1]=='s'),*e[1:]] for e in p['ev']])];y.P=len(x['prompt_ids']);y.n=q['n'];g.md='fast';g.draw=False;g.bk=512;g.chunk=2**28;lg=[]
    k0,f1=N.klrow,N.fold
    def fo(skip=None):
        t=-1 if skip is not None else g.n-y.P;r=Y.Row();r.i,r.t=1,max(t,0);g.rows=[None,r];g.grp=np.array([0,0]);g.key={0:key or (f"{k[0]}|trunk" if t<f else f'{k[0]}|{k[1]}')};g.UU=torch.zeros(1,L*h,*g.S.shape[:-3:-1]);g.gen=torch.Generator();Y.fold(-1 if t<0 else None)
    N.klrow=lambda:(lg.append(g.lg[1].clone()),k0());N.fold=fo
    try: N.run([y],0)
    finally: N.klrow,N.fold=k0,f1
    z=torch.stack(lg).log_softmax(-1).gather(1,torch.tensor(q['tokens'])[:,None])[:,0].numpy();return float(np.abs(z[f:q['n']]-np.array(q['lp'])).mean())
ks=[k for k in D if k[1]>=0 and k[2] in('DS','CS')];v=[rep(k) for k in ks];o=[rep(k,'other') for k in ks];w=[rep(k,None,9) for k in ks];bar('5 log p against hy372.py replay, mean |d|, worst text <= 3e-3',max(v)<=3e-3,f'{max(v):.1e} (median {np.median(v):.1e})');bar('5 other draws, cuts one fold late: seen (median > 5 x)',min(np.median(o),np.median(w))>5*np.median(v),f'{np.median(o):.1e} {np.median(w):.1e}')
# ---- 6
n0=len(a);bar('6 a second run writes nothing',len(go('t6',6,check=0))==n0);p=d+'E-0194/b/t6.jsonl';s=open(p).read().splitlines(True);c0=max(i for i,l in enumerate(s) if '"kind"' in l);open(p,'w').write(''.join(s[:c0-1])+s[c0-1][:40])
Q.spec(d,'t6',dict(SP,check=0));Y.run('t6',model=m);z=[];bad=0
for l in open(p):
    try: z.append(json.loads(l))
    except ValueError: bad+=1
bar('6 a cut run completes itself',{(q['id'],q['couple'],q.get('arm')) for q in z}=={(q['id'],q['couple'],q.get('arm')) for q in a} and bad==1,f'{bad} broken line')
# ---- 7
k=next(k for k in ks if k[1]==0 and k[2]=='DS');x=next(r for r in rows if r['id']==k[0]);G=go('tg',6,check=0,K=1,dup=1,rows=[dict(x,gen=D[k]['tokens'])]);q=next(q for q in G if q.get('arm')=='DS');e=np.abs(np.array(q['lp'])-np.array(D[k]['lp'])).max();bar('7 given text unchanged, log p of the sampled run <= 2e-2, own draws noted',q['tokens']==D[k]['tokens'] and e<=2e-2 and np.mean(np.array(q['dr'])==np.array(q['tokens'][q['fork']:]))>.98,f'{e:.1e}, reason {q["reason"]}')
b=[n for n,k in OK if not k];print(f'PASS test375: {len(OK)} bars' if not b else f'FAIL test375: {b}');sys.exit(bool(b))
