"""mk182.py (step 182): MEASURED damage of our paths on fresh fixed texts: texts, tables, specs, outside checks. The reader and its frozen questions: read182.py. Machinery: sched179.py (caps, prices, queue, tables), verify179.py (bytes), con178.py's constants as they are; nothing edited
TEXTS    every natural long answer on file (own_*.json: 80 non-benchmark prompts) with 5,120 new tokens whose prompt is not among the 32 price texts (p164h, p179h) and which no law or constants spec holds (s14*, s15*, s17*, s18*, lf_*, *law*), and not one of the 16 of f164f (they tested the price).
         Writer: HX1017's state (src RSR) as in every earlier fixed-text test; where that answer is shorter, the first long enough of W5S, DBR, W5E, HG7. One text a prompt; all that are left are taken, no draw
ROWS     9 a text, same prompt and tokens, one batch: REF nothing lowered (8-bit state with A2F's loss, KV 4 bit, window 128, KVSIGN 1) | for each cap r = .60, .50 of N4: F the floor = the heads that A2 keeps at 8 bit coded once more at that cap's first lowering, no byte freed | R today's method | Q the queue, served menu | A the queue, every head at every width
         A row ends where its memory is full (.50: R, Q, A at different tokens); REF holds all 5,120
TABLES   as sched179.py specs makes them (prices from all 32 texts; allowance of the prompt in the cap). Driver joint179w.py for all rows: its "s" steps are joint179.py's (test179w.py, part 1). cells182.npz = every cell allowed: for the driver it is only the permission and the list of heads whose loss x is read; R and Q never go to a cell outside their own menu (checked here)
usage    texts (host: own_*.json -> texts182.json) | spec (writes cells182.npz, f182_00.., s182, fore182.json) | check SPEC.. (bytes, ends, REF = path bit for bit before its first lowering) | law (use-weighted write law of the cells, from the runs on file) | power (host: half-widths from earlier fixed-text runs)"""
import os,sys,json,glob
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);TF=HERE+'/texts182.json';CF=HERE+'/cells182.npz';FF=HERE+'/fore182.json'
T=5120;K='N4';CAPS=(.6,.5);PATHS='RQA';FAR=1<<40;PER=5;ARMS=('REF',)+tuple(f'{a}{round(100*r)}' for r in CAPS for a in 'F'+PATHS)
def texts():
    R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';rd=lambda f:json.load(open(f))['rows'];b=lambda f:os.path.basename(f)[:-5];price={tuple(x['prompt_ids']) for i in(0,1) for x in rd(R+f'r104_{i}.json')};law=set();n=0
    for f in sorted(set(glob.glob(R+'s1[4578]*.json')+glob.glob(R+'lf*.json')+glob.glob(R+'*law*.json'))): z=json.load(open(f));n+=1;law|={x.get('group') for x in z.get('rows',[])} if isinstance(z,dict) else set()
    f16={x['group'] for i in range(4) for x in rd(R+f'f164f_{i:02d}.json')};G={}
    for f in sorted(glob.glob(R+'own_[0-9]*.json')):
        for x in rd(f): G.setdefault(x['group'],{})[x['meta']['src']]=x
    o=[];why=dict(price=0,law=0,f164f=0,short=0)
    for g in sorted(G):
        x=next((G[g][s] for s in('RSR','W5S','DBR','W5E','HG7') if s in G[g] and len(G[g][s]['hist'])>=T),None);p=tuple(next(iter(G[g].values()))['prompt_ids']);k='price' if p in price else 'law' if g in law else 'f164f' if g in f16 else 'short' if x is None else None
        if k: why[k]+=1;continue
        o.append(dict(group=g,prompt_ids=x['prompt_ids'],hist=x['hist'][:T],seed=x.get('seed',0),src=x['meta']['src']))
    assert len({tuple(x['prompt_ids']) for x in o})==len(o);put(TF,o);print(len(G),'prompts on file; left out',why,f'({n} law specs read); taken',len(o),'writers',{s:sum(x['src']==s for x in o) for s in('RSR','W5S','DBR','W5E','HG7')},'prompts',sorted(len(x['prompt_ids']) for x in o))
def put(f,d):
    t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,(f,'is on file with other content');open(f,'w').write(t)
def rate(f):
    """forecast nats at each new token, from its steps on file"""
    import numpy as np;i,v=zip(*f['rate']);return np.repeat(v,np.diff([*i,T]))
def setup():
    import numpy as np,sched179 as S;x,src=S.load(S.O+'p179h_k1');assert src['kvsign']==1;st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells178.npz',[]);return S,st,kv,m,np.ones((768,5),bool),src
def paths(S,st,kv,m,al,p,T_,M):
    """{arm: (events, last token held, table)} at the cap M"""
    import numpy as np;o={}
    for a in PATHS:
        E,e=S.solve('R' if a=='R' else 'Q',M,p,T_,st,kv,al if a=='A' else m,0);t=S.table(E,a);g=S.walk(t,p,p+T_,M,every=False);assert max(g)<=e and (e==p+T_ or e+1==128*(max(g)//128+1)),(a,p,e,max(g))
        if a!='R': u=al if a=='A' else m;assert all(u[h,S.W.index(w)] for _,q in t for w,s in q.get('m',[]) for h in s)
        o[a]=(E,e,t)
    assert len({v[0][0][0] for v in o.values()})==1,'the paths do not start together';return o
def row(x,a,tab,n,M): return dict(rid=f"{x['group']}_{a}",group=x['group'],prompt_ids=x['prompt_ids'],hist=x['hist'][:n],kind='Q',t_b=n,actions=[],sched=[[1,['rsr']]],after='forced',seed=x['seed'],n_end=n,klref=None,meta=dict(label='step182',arm=a,j='Tab',plan='A2',res='A2F',gate=1,tab=tab,M=M,last=len(x['prompt_ids'])+n,task='own',item=x['group'],src=x['src']))
def group(D,x,T_,cap):
    """9 rows of a text and the forecast of each"""
    import numpy as np;S,st,kv,m,al,_=D;p=len(x['prompt_ids']);A2=np.array(S.K9.W2);E8=[int(h) for h in np.flatnonzero(A2==8)];R=[row(x,'REF',[],T_,FAR)];f={}
    for r in CAPS:
        M=cap(r,p);P=paths(S,st,kv,m,al,p,T_,M);c=round(100*r);n0=int(P['R'][0][0][0]);R.append(row(x,f'F{c}',[[n0,dict(s=[E8])]],T_,FAR));f[f'F{c}']=dict(n0=n0,last=p+T_-1)
        for a,(E,e,t) in P.items():
            n=min(T_,e-p+1);R.append(row(x,f'{a}{c}',t,n,M));d=S.rates(E,p,T_,st,kv).sum(0);f[f'{a}{c}']=dict(n0=n0,last=p+n-1,reach=e-p,rate=[[int(i),float(d[i])] for i in range(len(d)) if i==0 or d[i]!=d[i-1]],state_first=int(min(z[0] for z in E if z[1]=='s')))
    return R,f
def spec():
    import numpy as np,mk179 as K9;D=setup();S=D[0];X=json.load(open(TF))
    if not os.path.exists(CF): np.savez(CF,**{f's{w}':np.ones(768,bool) for w in(6,4,3,2)})
    assert all(v.all() for v in np.load(CF).values());hd=dict(K9.HEAD['j'],driver='joint179w',mid=[[f'V178w{w}',f'V178cw{w}'] for w in(6,4,3,2)],cells='cells182.npz',drop=[],kvsign=1)
    X.sort(key=lambda x:(len(x['prompt_ids']),x['group']));F={};n=0;same=0
    for i in range(0,len(X),PER):
        R=[]
        for x in X[i:i+PER]: r,F[x['group']]=group(D,x,T,lambda c,p:S.cap(c,K,p));R+=r
        K9.put(f'f182_{i//PER:02d}',dict(hd,mf=len(R),rows=R));print(f'f182_{i//PER:02d}:',len(R),'rows; prompts',[len(x['prompt_ids']) for x in X[i:i+PER]]);n+=1
    for c,a in((c,a) for c in CAPS for a in 'RQ'):      # the accuracy arms' own tables, where a prompt of the same length and cap is on file
        f=f'{K9.SP}/q179a{round(100*c)}{a}0.json'
        if not os.path.exists(f): print('no',os.path.basename(f),'here: tables not compared');continue
        Y={(len(y['prompt_ids']),y['meta']['M']):y['meta']['tab'] for y in json.load(open(f))['rows']};k=0
        for x in X:
            p=len(x['prompt_ids']);q=(p,S.cap(c,K,p))
            if q in Y: P=paths(S,*D[1:5],p,T,q[1]);assert json.loads(json.dumps(P[a][2]))==Y[q],('not the table of the accuracy arm',a,p);k+=1
        print(f'arm {a} at {c}: table = that of {os.path.basename(f)} for {k} texts (the others have a prompt length that is not in it)')
    put(FF,dict(price=D[5]['sha'],texts=F));sm=[];Y=sorted(X,key=lambda x:len(x['prompt_ids']));Ts=1536
    Rs,_=group(D,dict(Y[0],hist=Y[0]['hist'][:Ts]),Ts,lambda c,p:small(S,c,p,Ts));sm+=Rs;Rs,_=group(D,dict(Y[-1],hist=Y[-1]['hist'][:Ts]),Ts,lambda c,p:small(S,c,p,Ts));sm+=Rs;K9.put('s182',dict(hd,mf=len(sm),rows=sm));see(S,sm,'s182')
    for i in range(n): see(S,json.load(open(f'{K9.SP}/f182_{i:02d}.json'))['rows'],f'f182_{i:02d}')
def small(S,c,p,Ts):
    """smoke: a cap under which 1,536 new tokens go through every width; the lower one ends rows by full memory"""
    return int(S.UB+S.WIN+dict([(.6,3.5),(.5,1.0)])[c]*S.B4)
def see(S,R,n):
    import collections;W=collections.Counter();e={}
    for x in R:
        for _,q in x['meta']['tab']:
            for w,s in q.get('m',[]): W[x['meta']['arm'][0],w]+=len(s)
            for s in q.get('s',[]): W[x['meta']['arm'][0],'A2']+=len(s)
        e.setdefault(x['meta']['arm'],[]).append(x['n_end'])
    print(n,'tokens held by arm',{a:(min(v),max(v)) for a,v in e.items()},'head steps',{f'{a} {w}':v for (a,w),v in sorted(W.items(),key=str)})
def check(names):
    import numpy as np,mk179 as K9,verify179 as V;w0=V.walk;bare=lambda t:[[n,dict(e,s=[[h for h in g if K9.W2[h]<8] for g in e['s']]) if 's' in e else e] for n,e in t]      # row F codes heads from 8 to 8 bit: no byte moves, and verify179's walk knows only heads that go down
    V.walk=lambda t,*a,**k:w0(bare(t),*a,**k)
    for n in names:
        o=f'{K9.OUT}/{n}.jsonl';V.main(n,o);X=json.load(open(f'{K9.SP}/{n}.json'))['rows'];z=np.load(o+'.r157.npz');k=z['kl'];ref={x['group']:r for r,x in enumerate(X) if x['meta']['arm']=='REF'};bad=[];lo=[];assert z['rids'].tolist()==[x['rid'] for x in X]
        for r,x in enumerate(X):
            p=len(x['prompt_ids']);la=p+x['n_end']-1;i=ref[x['group']];tab=x['meta']['tab'];c=tab[0][0] if tab else la      # first read under other bits
            if k[r,p-1:c].any() or any(not np.array_equal(z[v][r,p-1:c],z[v][i,p-1:c]) for v in('lp','lp1','top1','te')): bad.append((x['rid'],'differs from REF before anything is lowered',p-1+int((k[r,p-1:c]!=0).argmax()),c))
            if tab and x['meta']['arm'][0]!='F' and not k[r,c:la].max()>1e-9: bad.append((x['rid'],'is still REF at its end'))
            lo.append(c)
        print(f'[mk182] {n}: every path = REF bit for bit before its first lowering ({min(lo)} to {max(c for c,x in zip(lo,X) if x["meta"]["tab"])} cached tokens), off it afterwards:','FAIL '+str(bad[:5]) if bad else 'PASS');assert not bad
def cells(tab):
    """token at which each (head, width) of a table is entered, and how many tokens it is used"""
    o={}
    for n,e in tab:
        for w,s in e.get('m',[]):
            for h in s: o[h,w]=n
    return o
def law():
    """the write law of every cell a path uses (runs s178v* against s177lRv, 16 texts the constants never saw; uniform plans, so not after a real transition), weighted by tokens spent in it"""
    import numpy as np,con178 as C,mk179 as K9;h=C.fit('s177lRv');L={w:C.fit(f's178v{w}')-h for w in C.WS};s=np.load(HERE+'/cells178.npz');A2=np.array(K9.W2);X=[x for f in sorted(glob.glob(K9.SP+'/f182_[0-9][0-9].json')) for x in json.load(open(f))['rows']];print('write law off its target, |d| of a, b, c, weighted by tokens x heads in the cell; share off by more than .05 / .1 in b or c')
    for arm in ARMS:
        if arm[0] not in 'QA': continue
        D=[];u=[];sv=[]
        for x in X:
            if x['meta']['arm']!=arm: continue
            c=cells(x['meta']['tab']);end=len(x['prompt_ids'])+x['n_end'];by={}
            for (q,w),n in c.items(): by.setdefault(q,[]).append((n,w))
            for q,v in by.items():
                v.sort();
                for i,(n,w) in enumerate(v): D.append(L[w][q]);u.append((v[i+1][0] if i+1<len(v) else end)-n);sv.append(bool(s[f's{w}'][q]) or A2[q]==w)
        D,u,sv=np.abs(np.array(D)),np.array(u,float),np.array(sv);f=lambda k:f"{(D[k]*u[k,None]).sum(0)/u[k].sum()} off > .05 {100*(u[k]*(D[k,1:].max(1)>.05)).sum()/u[k].sum():.1f} %, > .1 {100*(u[k]*(D[k,1:].max(1)>.1)).sum()/u[k].sum():.1f} %" if k.any() else '-';np.set_printoptions(precision=4,suppress=True);print(f'  {arm}: all {f(np.ones(len(u),bool))}'+(f' | cells the menu refuses: {100*u[~sv].sum()/u.sum():.0f} % of the use, {f(~sv)}' if arm[0]=='A' else ''))
def power():
    """half-width of a paired difference as a share of the first path's own damage above REF, floor included: t(n - 1) x sd / sqrt(n) / mean"""
    import numpy as np;from scipy.stats import t as tq;D0='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';n=len(json.load(open(TF)));o=[]
    def load(ns):
        D={}
        for m in ns:
            z=np.load(f'{D0}E-0194/b/{m}.jsonl.r157.npz');kl=z['kl']
            for r,x in enumerate(json.load(open(f'{D0}E-0191/specs/{m}.json'))['rows']): k=x['meta'].get('fork') or {};p=len(x['prompt_ids']);t0=k.get('t',p);D.setdefault((x['group'],t0-p),{})[k.get('set',x['meta']['arm'])]=np.nan_to_num(kl[r,t0:p-1+x['n_end']].astype(float))
        return D
    for nm,ns,P,H in(('f164f, single cuts',[f'f164f_{i:02d}' for i in range(4)],(('C','C1'),('K.cheap.2','C'),('V.cheap.2','C'),('K.cheap.2','V.cheap.2'),('K.dear.3','K.cheap.3')),(256,2048,3000)),('f169, 90 heads',[f'f169_{i:02d}' for i in range(4)],(('X','Y'),),(256,2048,3000)),('157a, whole paths',[f'j157_{i}' for i in range(4)],(('JK','JL'),('JI','JS'),('JI','JK')),(5120,))):
        D=load(ns)
        for h in H:
            G=[g for g in D if min(len(v) for v in D[g].values())>=h]
            for a,b in P: A,B=(np.array([D[g][q][:h].sum() for g in G]) for q in(a,b));s=(B-A).std(ddof=1)/A.mean();o.append((h,s));w=tq.ppf(.975,n-1)*s/n**.5;print(f'{nm:20} {h:5} tokens  {b:9} - {a:9} {len(G)} texts: {a} {A.mean():6.2f} nats, sd of the difference {(B-A).std(ddof=1):5.2f} = {s:.2f} of it; {n} texts give +- {100*w:.0f} %, +- 15 % needs {next(k for k in range(3,999) if tq.ppf(.975,k-1)*s/k**.5<.15)}')
    for lo,hi in((256,256),(2048,9999)): v=[s for h,s in o if lo<=h<=hi];print(f'horizon {lo}{"+" if hi>lo else ""}: sd / damage median {np.median(v):.2f}, largest {max(v):.2f}; {n} texts: +- {100*tq.ppf(.975,n-1)*np.median(v)/n**.5:.0f} % in the median, {100*tq.ppf(.975,n-1)*max(v)/n**.5:.0f} % at worst')
if __name__=='__main__': w,*v=sys.argv[1:];check(v) if w=='check' else dict(texts=texts,spec=spec,law=law,power=power)[w]()
