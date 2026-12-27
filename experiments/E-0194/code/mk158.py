"""mk158.py (host or container; python3, torch free): step 158, tables for joint158.py (kind Tab): state heads and KV blocks go down one by one at given tokens. Bytes, prompts, records: mk157.py (imported, not edited)
A TABLE is {n: {'s': [[x ..] ..], 'k': [[b, w] ..], 'new': w}} (joint158.py says when each entry takes place; x = layer * 32 + head); js() gives the form of a spec row.
  c(w) = 2,048 w + 2,624 bytes a head at w bits (codes 128 x 128 w / 8, FP16 scales 512, queue 8 x 264 = 2,112), at 2 bit 7,488 (scales 1,280); + 96 for the row's counters. All in store 1: 768 x 19,008 + 96 = 14,598,240; all in store 2: 6,997,856. The 96 is the only byte not of a single head
SCHEDULES
  fill(order, p, end, cap)   the queue: a block comes in; while bytes > cap(n), the first unit of `order` that can go down does. cap = a number or a function of n. Units: ('s', [x ..]) heads at once | ('k', w, count or None) the oldest block at w + 1 bit goes to w, `count` times, None = for ever | ('b', b, w) that very block.
                             New blocks come in at 4 bit until a lowering leaves no 4-bit block, then at 3 (rule of JK). -> table, or ValueError with the token at which nothing is left. order JS / JK / JL below = the arms of the same name at every token (selftest)
  singles(heads)             one unit a head: with these the queue stops within one head (at most 11,520 B) of the cap while heads are next
  swap(table, seed)          the same table with the heads dealt anew AMONG HEADS OF THE SAME FINAL WIDTH: bytes equal to the byte at every token, same KV, same number of heads of each width at every token. The control 'random order' of a priority list
  deal(table, order)         the same table, its state part given to `order` (a list of all heads used, e.g. a random or another priority order): at every token as few heads as free at least the same bytes, so never above the table and less than one head (11,520 B) below it
  gap(A, B, p, end)          largest and mean difference of bytes between two tables over all tokens
  copy(arm, p, end, m)       table of JK, JS, JL, JI from mk157.sim (closed formula), not from fill
SPEC      s158: 2 texts x 8 rows (the second read as a prompt of 300 tokens, so that a KV block exists at the prompt's end); s158o: the same rows on joint157.py (its own JK / JL / JS in the places of the tables); c158: CPU test, 1 text
  spec | ledger (Row of joint158.py = walk() here = mk157.sim; fill = copy; swap, deal) | check SPEC.. | same"""
import json,os,sys,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk157 as MK
Z,E,rd,put,PB,UB,WIN,blk,FAR=MK.Z,MK.E,MK.rd,MK.put,MK.PB,MK.UB,MK.WIN,MK.blk,MK.FAR;HB={4:MK.b8,3:MK.b4,2:MK.b2}
W2=json.load(open(os.path.join(HERE,'wid158.json')))['HX1017'];c=lambda w:2048*w+2624 if w>2 else 7488;C1,C2=[c(8)]*768,[c(w) for w in W2];ALL=list(range(768));FREE=[a-b for a,b in zip(C1,C2)]
assert (96+sum(C1),96+sum(C2),len(W2))==(UB,PB,768)
JK=[('k',3,None),('s',ALL),('k',2,None)];JS=[('s',ALL),('k',3,None),('k',2,None)];JL=[('k',3,None),('k',2,None),('s',ALL)]
js=lambda T:[[n,T[n]] for n in sorted(T)]
heads=lambda T,n=1<<40:[x for m in sorted(T) if m<=n for g in T[m].get('s',[]) for x in g]
def tokens(p,end): return range(max(256,(p//128+1)*128),end+1,128)
def walk(T,p,end):
    """{n: ([blocks at 4, 3, 2 bit], bytes, whole state still in store 1)} for n = p + 1 .. end, straight from the table"""
    o={};b=[4]*blk(p);st=UB;gone=set();ph=4;left=dict(T)
    def go(n):
        nonlocal st
        e=left.pop(n,{})
        for x in(x for g in e.get('s',[]) for x in g): assert x not in gone,('twice',x);gone.add(x);st-=FREE[x]
        for z,w in e.get('k',[]): assert z<len(b) and w<b[z],('block',n,z,w);b[z]=w
    if p in left: go(p)
    for n in range(p+1,end+1):
        if blk(n)>len(b): ph=left.get(n,{}).get('new',ph);b.append(ph);go(n);assert len(b)==blk(n)
        w=[b.count(v) for v in(4,3,2)];o[n]=(w,st+WIN+sum(k*HB[v] for k,v in zip(w,(4,3,2))),not gone)
    assert not [n for n in left if n<=end],('entries at tokens that are no event',sorted(left));return o
def fill(order,p,end,cap,start=False):
    """start: the first look at the cap is at the prompt's end (else at the first multiple of 128 after it)"""
    cap_=cap if callable(cap) else lambda n:cap;Q=[[u[0],list(u[1]) if u[0]=='s' else u[1],u[2] if len(u)>2 else 1] for u in order];b=[4]*blk(p);st=UB;ph=4;said=True;T={}
    def down(n,e):
        """one unit; False = nothing left"""
        nonlocal st
        for u in Q:
            if u[2]==0: continue
            if u[0]=='s': e.setdefault('s',[]).append(u[1]);st-=sum(FREE[x] for x in u[1]);u[2]=0;return True
            if u[0]=='k': z=next((i for i,w in enumerate(b) if w==u[1]+1),None)
            else: z=u[1] if u[1]<len(b) and b[u[1]]>u[2] else None
            if z is None: continue
            w=u[1] if u[0]=='k' else u[2];b[z]=w;k=e.setdefault('k',[]);k[:]=[v for v in k if v[0]!=z]+[[z,w]]
            if u[0]=='k' and u[2] is not None: u[2]-=1
            elif u[0]=='b': u[2]=0
            return True
        return False
    for n in ([p] if start else [])+list(tokens(p,end)):
        e={}
        if n>p and blk(n)>len(b):
            b.append(ph)
            if not said: e['new']=ph;said=True
        while st+WIN+sum(HB[w] for w in b)>cap_(n):
            if not down(n,e): raise ValueError(f'nothing left to lower at {n} tokens, {st+WIN+sum(HB[w] for w in b)} B over the cap of {cap_(n)}')
        if e: T[n]=e
        if e.get('k') and 4 not in b and ph==4: ph=3;said=False
    return T
singles=lambda H:[('s',[x]) for x in H]
def swap(T,seed):
    r=random.Random(seed);to={}
    for w in sorted(set(W2)): a=[x for x in heads(T) if W2[x]==w];pool=[x for x in ALL if W2[x]==w];to.update(zip(a,r.sample(pool,len(a))))
    return {n:dict(e,**({'s':[sorted(to[x] for x in g) for g in e['s']]} if 's' in e else {})) for n,e in T.items()}
def deal(T,order):
    q=list(order);need=have=0;o={}
    for n in sorted(T):
        e={k:v for k,v in T[n].items() if k!='s'};need+=sum(FREE[x] for g in T[n].get('s',[]) for x in g);g=[]
        while have<need:
            if not q: raise ValueError(f'the order has too few heads at {n} tokens')
            x=q.pop(0);have+=FREE[x];g.append(x)
        if g: e['s']=[g]
        if e: o[n]=e
    return o
def gap(A,B,p,end): a,b=walk(A,p,end),walk(B,p,end);d=[a[n][1]-b[n][1] for n in a];return max(map(abs,d)),sum(d)/len(d)
def copy(a,p,end,m):
    """from the closed formula: blocks oldest first, the state at its token"""
    F=MK.sim(a,p,end,m);T={};b=[4]*blk(p);x=True;ph=4;said=True
    if None in F.values(): raise ValueError('does not fit')
    for n in tokens(p,end):
        w,_,y=F[n];e={};want=[2]*w[2]+[3]*w[1]+[4]*w[0];b.append(ph)
        if not said: e['new']=ph;said=True
        k=[[i,v] for i,v in enumerate(want) if v<b[i]];assert len(want)==len(b)==blk(n) and all(v<=u for u,v in zip(b,want)),(a,p,n,b,want);b=want
        if k: e['k']=k
        if k and 4 not in b and ph==4: ph=3;said=False
        if x and not y: e['s']=[ALL];x=False
        if e: T[n]=e
    return T
# ---------------------------------------------------------------- specs
def tab(x,name,T,end,m): r=MK.row(x,'R',end,m,'Tab',name);r['meta'].update(M=m,tab=js(T));walk(T,len(x['prompt_ids']),end);return r
G8=[[x for x in ALL if x%8==g] for g in range(8)]      # four heads a layer in every group
END=1800;CAP=UB+WIN+3*MK.b2+1000;ARM=('R','JK','JL','JS','G8','OO','F1','F0');OLD=dict(R='HkR',JK='HjK',JL='HjL',JS='HjS',G8='HkR',OO='HkR',F1='HkR',F0='HkR')
def smoke(x,end=END,m=CAP):
    p=len(x['prompt_ids']);jk=copy('JK',p,end,m);z=next(n for n in sorted(jk) if 's' in jk[n]);jk[z]['s']=G8      # the same 768 heads in 8 calls
    g=fill([u for i in range(8) for u in(('s',G8[i]),('k',3,1))]+[('k',3,None),('k',2,None)],p,end,m);t=list(tokens(p,end));b=blk(t[0])-1;at=lambda n:blk(n)-1
    L3=[32*q+h for q in(12,13,14) for h in range(32)]
    oo={t[1]:dict(k=[[at(t[1]),3]]),t[2]:dict(k=[[at(t[2])-1,2]]),t[4]:dict(k=[[at(t[4]),3],[b,3]]),t[5]:dict(new=3),t[6]:dict(k=[[at(t[6])-2,2]]),t[7]:dict(new=4,k=[[b,2]]),t[8]:dict(s=[L3])}
    T=dict(JK=jk,JL=copy('JL',p,end,m),JS=copy('JS',p,end,m),G8=g,OO=oo,F1={z:dict(s=[G8[0]])},F0={p:dict(s=[G8[0]],**({'k':[[0,3]]} if blk(p) else {}))})
    assert sum('s' in e for e in g.values())==8,('G8: 8 groups at 8 tokens',{n:list(e) for n,e in g.items()});assert max(v[1] for v in walk(g,p,end).values())<=m
    return [MK.row(x,'R',end,m)]+[tab(x,a,T[a],end,FAR if a in('OO','F1','F0') else m) for a in ARM[1:]]
def spec():
    X=MK.texts()[:2];h=X[1]['prompt_ids']+X[1]['hist'];X[1]=dict(X[1],prompt_ids=h[:300],hist=h[300:]);R=[r for x in X for r in smoke(x)];put('s158',R);put('c158',R[:len(ARM)]);put('s158o',[MK.row(x,'R',END,CAP,OLD[a],a) if OLD[a]=='HkR' else dict(MK.row(x,a,END,CAP,OLD[a],a)) for x in X for a in ARM])
    for r in R:
        if 'tab' in r['meta']: p=len(r['prompt_ids']);T=table(r);F=walk(T,p,END);print(f"  {r['rid']}: prompt {p}, bytes {min(v[1] for v in F.values())} to {max(v[1] for v in F.values())}, {len(T)} entries, state heads down at",{n:sum(map(len,e['s'])) for n,e in T.items() if 's' in e},'KV',{n:e['k'] for n,e in T.items() if 'k' in e} if r['meta']['arm'] in('OO','G8') else '')
def table(x): return {int(n):e for n,e in x['meta']['tab']}
def arm(x): return x['meta']['arm']
def simrow(x,end=None):
    p=len(x['prompt_ids']);end=end or p+x['n_end']-1;return walk(table(x) if 'tab' in x['meta'] else {},p,end) if x['meta']['j'] in('Tab','HkR') else MK.sim(arm(x),p,end,x['meta']['M'])
# ---------------------------------------------------------------- torch-free test
def ledger():
    import joint157 as J7,joint158 as J8;s=J8.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);a=s.index("HK=('HKs'");ns=dict(B2=MK.M.B2,B3=MK.K.B3,WIN=WIN,T1=MK.K.T1,LS=PB,XB=UB,PQB=MK.K.PQ);exec(s[a:s.index("LS=",a)],ns);exec(s[i:j].replace('_c=[None];TAB=lambda *a:_c[0](*a)',''),ns);Tab=J8.tabrow(ns['Row'],C1,C2,WIN,ns['HB']);N=dict(rows=0,tokens=0);far=0
    def drive(T,p,end,m):
        r=Tab(blk(p),m,p,js(T));F=walk(T,p,end)
        if p in r.tab: r.act(p)
        for n in range(p+1,end+1):
            if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
            assert ([r.b.count(w) for w in(4,3,2)],r.now(),not r.at)==F[n] and r.now()==96+sum(C2[x] if x in r.at else C1[x] for x in ALL)+WIN+sum(HB[w] for w in r.b) if n%128==0 or n==p+1 else r.now()==F[n][1],(p,n,F[n],r.b,r.now())
        N['rows']+=1;N['tokens']+=end-p;return F
    k={a:0 for a in('JK','JS','JL')}
    for p in(28,57,128,166,385,900):
        for l in(1500,5120,8192):
            end=p+l
            for x in(0,32768,1000000,3000000,9000000):
                m=PB+WIN+x+MK.b2*blk(end)
                for a,o in(('JK',JK),('JS',JS),('JL',JL)):
                    F=MK.sim(a,p,end,m)
                    if None in F.values(): continue
                    A,B=copy(a,p,end,m),fill(o,p,end,m);assert walk(B,p,end)==F==walk(A,p,end),(a,p,l,x);k[a]+=1
                    if l==1500: drive(A,p,end,m);assert drive(B,p,end,m)==F
                if None in MK.sim('JK',p,end,m).values(): continue
                for sd in(0,1):      # any priority list under the cap
                    r=random.Random(100*sd+p);H=ALL[:];r.shuffle(H);S=singles(H);o=[];
                    while S or r.random()<.5: o+=[('k',3,r.randrange(1,4))] if r.random()<.02 else S[:40];S=S[40:] if o[-1][0]=='s' else S
                    T=fill(o+[('k',3,None),('k',2,None)],p,end,m);F=walk(T,p,end);assert max(v[1] for v in F.values())<=m;U,D=swap(T,sd),deal(T,sorted(ALL,key=lambda x:(x*7919+sd)%768));assert walk(U,p,end)==F and (not heads(T) or p>800 or heads(U)!=heads(T) );G=walk(D,p,end)
                    assert all(0<=F[n][1]-G[n][1]<11520 and F[n][0]==G[n][0] for n in F);far+=1
                    if l==1500: drive(T,p,end,m);drive(U,p,end,m)
    print('fill = copy = the closed formulas of the arms at every token, cases',k,'; Row of joint158.py = walk() at every token',N,'; random priority lists of single heads and KV cuts:',far,'tables, never over the cap; swap() bytes equal to the byte, deal() less than one head below: PASS');assert min(k.values())>30 and far>30
# ---------------------------------------------------------------- checks of a run
def check(n):
    import numpy as np;d=rd(n);X=d['rows'];o=E+n+'.jsonl';q=dict(np.load(o+'.j107.npz').items());z=dict(np.load(o+'.r157.npz').items());s=dict(np.load(o+'.s158.npz').items());bad=[];say=lambda *a:print(n,*a);t=0;C=z['crc'];H=s['hcrc'];full=H.ndim==4
    assert s['bits'][:,1].ravel().tolist()==W2 and (s['bits'][:,0]==8).all(),'plans';ref={x['group']:r for r,x in enumerate(X) if arm(x)=='R'};first={};low={};n0={k:0 for k in('left','safe','same','moved')};W={}
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);la=int(q['last'][r]);assert z['rids'][r]==q['rids'][r]==x['rid'] and la==p+x['n_end']-1;F=simrow(x,la);T=table(x) if 'tab' in x['meta'] else {};c=slice(p+1,la+1);v=[F[m] for m in range(p+1,la+1)]
        if not ((q['ledger'][r,c]==[a[1] for a in v]).all() and (q['pw'][r,c,:3]==[a[0] for a in v]).all() and max(a[1] for a in v)<=x['meta']['M']): bad.append((x['rid'],'ledger or widths are not the formula at some token'))
        t+=len(v);ct=s['ct'][r].ravel();w=np.full(768,-1)
        for m,e in T.items():
            for g in e.get('s',[]): w[g]=m
        by=np.array([sum(np.where((w>=0)&(w<=m),C2,C1))+96 for m in sorted({p+1,la,*[a for a in T if a>p]})]);y=[int(q['ledger'][r,m])-WIN-sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2))) for m in sorted({p+1,la,*[a for a in T if a>p]})]
        if x['meta']['j'] in('Tab','HkR') and not((ct==w).all() and (by==y).all()): bad.append((x['rid'],'heads: token of the conversion or bytes'))
        ev=[m for m in T if 's' in T[m] or 'k' in T[m] or T[m].get('new',4)<4];first[r]=min(ev) if ev else 1<<30;low[r]=min([min(v)//32 for v in [sum(e['s'],[]) for e in T.values() if 's' in e]]+[2]*any('k' in e or 'new' in e for e in T.values()) or [99])
    say(f'ledger = formula at all {t} row-tokens; every head went down at its token; bytes of the state = 96 + sum over heads:','FAIL' if bad else 'PASS')
    b0=len(bad)
    for r,x in enumerate(X):
        i=ref.get(x['group'])
        if i is None or 'tab' not in x['meta']: continue
        p=len(x['prompt_ids']);e=p+x['n_end']-1;c=min(first[r],e);eq=lambda u,v:all(np.array_equal(z[k][r,u:v],z[k][i,u:v]) for k in('lp','lp1','top1','te'));k=z['kl'][r]
        if (k[p-1:c]!=0).any() or not eq(p-1,c): bad.append((x['rid'],'differs from R before its first event',c,p-1+int(np.argmax(k[p-1:c]!=0))))
        if c<e and not k[c:min(e,c+64)].max()>1e-9: bad.append((x['rid'],'is still R after its first event',c))
        W[x['rid']]=c
        if full:
            for m in range(blk(p)+1,blk(e)+1):
                n_=128*(m+1);dn=(s['ct'][r]>=0)&(s['ct'][r]<=n_);q_=H[r,m]==H[i,m];up=~dn
                if n_<=first[r]:
                    if not q_[up].all(): bad.append((x['rid'],'an untouched head has other codes than R at',n_))
                    if q_[dn&(s['bits'][:,1]<8)].any(): bad.append((x['rid'],'a converted head still has R\'s codes at',n_))
                    n0['left']+=int(up.sum());n0['moved']+=int(dn.sum())
                    if not any('k' in T_ or 'new' in T_ for a,T_ in table(x).items() if a<=n_) and C[r,m,1]!=C[i,m,1]: bad.append((x['rid'],'KV blocks differ from R at',n_))
                sf=up.copy();sf[low[r]+1:]=False
                if not q_[sf].all(): bad.append((x['rid'],'an untouched head at or below the first layer that was touched has other codes than R at',n_))
                n0['safe']+=int(sf.sum())
    say('row = R bit for bit before its first event, and not after it; first events',W,':','FAIL' if len(bad)>b0 else 'PASS');b1=len(bad)
    if full:      # a head of layer 0 reads nothing that any schedule changes: same token of conversion, same codes for ever, whoever else went down
        for r,x in enumerate(X):
            for u in range(r):
                if X[u]['group']!=x['group']: continue
                S=(s['ct'][r][0]==s['ct'][u][0])&(s['ct'][r][0]>=0);p=len(x['prompt_ids']);e=p+x['n_end']-1
                if S.any(): v=H[r,blk(p)+1:blk(e)+1,0][:,S]==H[u,blk(p)+1:blk(e)+1,0][:,S];n0['same']+=v.size;v.all() or bad.append((x['rid'],X[u]['rid'],'layer 0: heads that went down at the same token differ'))
        say('stored codes by head (crc):',n0['left'],'heads x blocks untouched at the token of another head\'s conversion = R;',n0['moved'],'converted heads differ from R;',n0['safe'],'untouched heads in layers that see no change = R to the end;',n0['same'],'heads of layer 0 lowered at the same token in two rows (alone, by groups or with all) have equal codes at every later block:','FAIL' if len(bad)>b1 else 'PASS')
        if n=='s158' and not min(n0.values())>0: bad.append(('a check of the codes was empty',n0))
    print(n,'CHECK','FAIL '+str(bad[:8]) if bad else 'PASS');assert not bad
def same(a='s158',b='s158o'):
    import numpy as np;g=lambda n,k:dict(np.load(E+n+'.jsonl.'+k+'.npz').items());q,Q,z,y=g(a,'j107'),g(b,'j107'),g(a,'r157'),g(b,'r157');X,V=rd(a)['rows'],rd(b)['rows'];bad=N=0
    for r,(x,v) in enumerate(zip(X,V)):
        if arm(x) not in('R','JK','JL','JS'): continue
        assert x['prompt_ids']==v['prompt_ids'] and x['hist']==v['hist'] and arm(x)==arm(v) and v['meta']['j']==OLD[arm(x)];p=len(x['prompt_ids']);e=p+x['n_end']-1;s=slice(p-1,e);c=slice(p+1,e+1);n=blk(e);o={}
        for k in('lp','lp1','top1','te','kl'): w=y[k][r,s]!=z[k][r,s];o[k]='same' if not w.any() else f'differs from {p-1+int(w.argmax())}, by at most {np.abs(y[k][r,s]-z[k][r,s]).max():.2e}'
        for k,i in(('state codes',0),('KV blocks',1)): w=y['crc'][r,:,i]!=z['crc'][r,:,i];o[k]='same' if not w.any() and (z['crc'][r,blk(p)+1:n+1,i]!=0).all() else f'differs from block {int(w.argmax())}'
        for k in('ledger','n2','pw'): o[k]='same' if (Q[k][r,c]==q[k][r,c]).all() else 'differs'
        o['conversion']='same' if Q['state'][r]==q['state'][r] else 'differs';ok=all(w.startswith('same') for w in o.values());bad+=not ok;N+=1;print(f"{x['rid']} by table = {v['meta']['j']} of joint157.py, {e-p+1} tokens:",o if not ok else 'log p, first choice, log-odds, KL, stored codes, bytes, widths, conversion the same bit for bit','PASS' if ok else 'FAIL')
    sys.exit(bool(bad) or not N)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        f=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',str(e)[:600]);f=1
        sys.exit(f)
    dict(spec=spec,ledger=ledger,same=same)[w]()
