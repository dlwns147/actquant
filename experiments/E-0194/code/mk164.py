"""mk164.py (host or container, torch free): step 164, tables for joint164.py: 64 KV units (the K or the V of one KV head of one attention layer) and 768 state heads go down one by one. Texts, bytes, records of mk158.py with A2 (as161.py; imported, not edited)
  A TABLE is {n: {'s': [[x ..] ..], 'l': [['K' | 'V', layer, head, width] ..], 'via3': 1}}; UN = names in the order of the unit numbers, UB4[w][u] = bytes of a finished block of unit u at w bits
  uwalk(T, p, end)   {n: ([units at 4, 3, 2 bit], bytes, whole state in store 1, bytes of the KV blocks, widths)}: own code, not the driver's
  spec     s164 (smoke, 2 texts x 8 rows to 1,800 tokens), s164o (the same batch on joint161.py, unit rows replaced by R), c164 (CPU test, 1 text)
  ledger   Row of joint164.py against uwalk on random tables       units   units164.json
  check S..  bytes and widths at every token, tokens of every unit and head, row = R bit for bit before its first event and not after, codes of units that see no change = R to the end, extra loss
  same     s164: all 64 units together = the block arm of joint158.py that converts all blocks at the same token, bit for bit; and that arm = s164o on joint161.py"""
import json,os,sys,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import as161
if 'mk158' not in sys.modules:
    as161.P['mk158']+=[("-WIN-sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2)))","-WIN-(F[m][3] if len(F[m])>3 else sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2))))",1),("if 's' in T[m] or 'k' in T[m] or","if 's' in T[m] or 'k' in T[m] or 'l' in T[m] or",1),
        ("for e in T.values() if 's' in e]]+","for e in T.values() if 's' in e]]+[3*v[1]+2 for e in T.values() for v in e.get('l',[])]+",1),("any('k' in T_ or 'new' in T_","any('k' in T_ or 'l' in T_ or 'new' in T_",1),("if c<e and not k[c:","if c<e and arm(x)!='F8' and not k[c:",1)]
M8=as161.load('mk158');MK=M8.MK;blk,WIN,UB,FAR,C1,C2,FREE,ALL,rd,put=M8.blk,M8.WIN,M8.UB,M8.FAR,M8.C1,M8.C2,M8.FREE,M8.ALL,M8.rd,M8.put
UN=[f'{r}{l}.{h}' for r in 'KV' for l in range(8) for h in range(4)];UB4={4:[17408]*64,3:[13312]*64,2:[9472]*32+[9216]*32};num=lambda role,l,h:32*(role=='V')+4*l+h;ev=lambda u,w:['KV'[u//32],u%32//4,u%4,w]
assert all(sum(UB4[w])==M8.HB[w] for w in(4,3,2)) and all(UN[num(*ev(u,2)[:3])]==n for u,n in enumerate(UN))
unit=lambda T:any('l' in e for e in T.values())
def uwalk(T,p,end):
    o={};u=[4]*64;st=UB;gone=set();k=blk(p);left=dict(T)
    def go(n):
        nonlocal st
        e=left.pop(n,{});assert set(e)<={'s','l','via3'},e
        for x in(x for g in e.get('s',[]) for x in g): assert x not in gone,('twice',x);gone.add(x);st-=FREE[x]
        for r,l,h,w in e.get('l',[]): i=num(r,l,h);assert w in(2,3) and w<u[i],('unit',n,r,l,h,w,u[i]);u[i]=w
    if p in left: go(p)
    for n in range(p+1,end+1):
        if blk(n)>k: k+=1;assert k==blk(n) and n%128==0;go(n)
        if n==p+1 or n%128==0: b=k*sum(UB4[w][i] for i,w in enumerate(u));e=([u.count(v) for v in(4,3,2)],st+WIN+b,not gone,b,tuple(u))
        o[n]=e
    assert not [n for n in left if n<=end],('entries at tokens that are no event',sorted(left));return o
_w=M8.walk;M8.walk=lambda T,p,end:uwalk(T,p,end) if unit(T) else _w(T,p,end);walk=M8.walk
END,CAP=1800,M8.CAP;ARM=('R','A','B','M','U1','LC','P0','N2')
def smoke(x,end=END):
    p=len(x['prompt_ids']);t=list(M8.tokens(p,end));r=random.Random(164);nb=lambda n:blk(n);al=lambda w:r.sample([ev(u,w) for u in range(64)],64)
    A={t[3]:dict(l=al(3),via3=1),t[4]:dict(s=[ALL]),t[6]:dict(l=al(2))};B={t[3]:dict(k=[[b,3] for b in range(nb(t[3]))]),t[4]:dict(new=3,s=[ALL]),t[6]:dict(k=[[b,2] for b in range(nb(t[6]))]),**{n:dict(k=[[nb(n)-1,2]]) for n in t if n>t[6]}}
    # one at a time under a cap: heads by 32, units in random order, each as soon as the bytes ask for it
    M={};q=[('l',u) for u in al(3)+al(2)];s=[('s',ALL[i::24]) for i in range(24)];o=[]
    while q or s: o.append(q.pop(0) if q and (not s or r.random()<.8) else s.pop(0))
    for n in t:
        while uwalk({k:v for k,v in M.items()},p,n)[n][1]>CAP: k,v=o.pop(0);M.setdefault(n,{}).setdefault(k,[]).append(v)
    T=dict(A=A,B=B,M=M,U1={t[4]:dict(l=[ev(num('V',3,1),2)])},LC={t[4]:dict(l=[['K',4,h,3] for h in range(4)])},P0={p:dict(l=[['K',2,3,3],['V',5,0,2]])},N2={p:dict(l=al(2))})
    assert unit(M) and any('s' in e for e in M.values()) and len(M)>3;return [MK.row(x,'R',end,FAR)]+[M8.tab(x,a,T[a],end,CAP if a=='M' else FAR) for a in ARM[1:]]
def spec():
    X=MK.texts()[:2];h=X[1]['prompt_ids']+X[1]['hist'];X[1]=dict(X[1],prompt_ids=h[:300],hist=h[300:]);R=[r for x in X for r in smoke(x)];put('s164',R);o=[]
    for r in R: y=json.loads(json.dumps(r));'tab' in y['meta'] and unit(M8.table(y)) and (y['meta'].pop('tab'),y['meta'].update(j='HkR'));o.append(y)
    put('s164o',o)
    for r in R:
        T=M8.table(r) if 'tab' in r['meta'] else {};p=len(r['prompt_ids']);F=walk(T,p,END);print(f"  {r['rid']}: prompt {p}, bytes {min(v[1] for v in F.values())} to {max(v[1] for v in F.values())}, {len(T)} entries, at the end {F[END][0]}")
    x=dict(MK.texts()[1]);TE=M8.Z.K.K7.TE;h=x['prompt_ids']+x['hist'];x.update(prompt_ids=h[:300],hist=h[300:]);x['hist'][899]=TE;put('c164',smoke(x))
def ledger():
    import joint164 as J4,joint158 as J8;s=J4.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);a=s.index("HK=('HKs'");ns=dict(B2=MK.M.B2,B3=MK.K.B3,WIN=WIN,T1=MK.K.T1,LS=M8.PB,XB=UB,PQB=MK.K.PQ);exec(s[a:s.index("LS=",a)],ns);exec(s[i:j].replace('_c=[None];TAB=lambda *a:_c[0](*a)',''),ns)
    U=J4.both(J8.tabrow(ns['Row'],C1,C2,WIN,ns['HB']),J4.unitrow(ns['Row'],C1,C2,WIN));r=random.Random(1);N=0
    for i in range(200):
        p=r.randrange(20,1500);end=p+r.randrange(300,5000);u=[4]*64;S=ALL[:];r.shuffle(S);T={}
        for n in [p]+list(M8.tokens(p,end)):
            e={}
            if r.random()<.4:
                for z in r.sample(range(64),r.choice((1,2,7,64))):
                    if u[z]>2: u[z]=r.randrange(2,u[z]);e.setdefault('l',[]).append(ev(z,u[z]))
            if r.random()<.2 and S: k=r.randrange(1,200);e['s']=[S[:k]];S=S[k:]
            if e: T[n]=e
        if not unit(T): continue
        L=U(blk(p),FAR,p,M8.js(T));F=walk(T,p,end);p in L.tab and L.act(p)
        for n in range(p+1,end+1):
            if blk(n)>len(L.b): L.add(1,n)
            assert (L.pws()[:3],L.now(),not L.at,tuple(L.u))==(F[n][0],F[n][1],F[n][2],F[n][4]),(i,n)
        N+=end-p
    x=U(3,FAR,500,[[512,dict(new=3)]]);assert not getattr(x,'unit',False);print('Row of joint164.py = uwalk at',N,'tokens of 200 random tables PASS')
def units():
    json.dump(dict(units=UN,bytes_per_block={str(w):UB4[w] for w in(4,3,2)},block_tokens=128,window_tokens=128,blocks='finished blocks at n cached tokens = (n - 128) // 128; an event at n (a multiple of 128) lowers the block completed at n too',
        table='meta.tab = [[n, {"l": [["K" | "V", attention layer 0..7, KV head 0..3, width 3 | 2], ..], "s": [[x, ..], ..]}], ..], x = 32 * state layer + head; from n on every stored and every later block of the unit has the width',
        fork='meta.fork = {role, h, t, u: [[name, width], ..] (width 0 = state heads: gNNlo / gNNhi of halves164.json, hX = head X, F8 = the ten 8-bit heads coded again), freed, freed_block: bytes freed at t / by each later block}'),open(os.path.join(HERE,'units164.json'),'w'));print('units164.json')
def check(n):
    import numpy as np;M8.check(n);d=rd(n);X=d['rows'];o=M8.E+n+'.jsonl';q=dict(np.load(o+'.u164.npz').items());la=np.load(o+'.j107.npz')['last'];ref={x['group']:r for r,x in enumerate(X) if M8.arm(x)=='R'};bad=[];C=q['ucrc'];assert q['units'].tolist()==UN;N=[0,0,0]
    for r,x in enumerate(X):
        T=M8.table(x) if 'tab' in x['meta'] else {};w=np.full((64,2),-1);u=[4]*64
        for m in sorted(T):
            for a,l,h,v in T[m].get('l',[]):
                i=num(a,l,h)
                for z in range(v,u[i]): w[i,3-z]=m
                u[i]=v
        if not (q['at'][r]==w).all(): bad.append((x['rid'],'a unit went down at another token'))
        if C.ndim!=3 or not unit(T): continue
        i=ref[x['group']];p=len(x['prompt_ids']);f=min(T);A=np.array([z%32//4 for z in range(64)]);lo=np.full(64,1<<40);t=np.where(w.min(1)<0,w.max(1),w.min(1));t[t<0]=1<<40;S=[v//32 for e in T.values() for g in e.get('s',[]) for v in g];K=[v[1] for e in T.values() for v in e.get('l',[])];see=np.array([(not S or 3*a+2<min(S)) and a<=min(K) for a in A])
        for m in range(blk(p)+1,blk(int(la[r]))+1):
            n_=128*(m+1);dn=t<=n_;eq=C[r,m]==C[i,m]
            if n_<=f: N[0]+=int((~dn).sum());N[1]+=int(dn.sum());(eq[~dn].all() and not eq[dn].any()) or bad.append((x['rid'],'units at the first event',n_))
            z=see&~dn;N[2]+=int(z.sum());eq[z].all() or bad.append((x['rid'],'an untouched unit that sees no change has other codes than R',n_))
    print(n,'units: every one at its token;',N[0],'untouched = R and',N[1],'lowered ones differ up to the first event;',N[2],'untouched units in layers that see no change = R to the end:','FAIL '+str(bad[:6]) if bad else 'PASS');assert not bad and (C.ndim!=3 or min(N)>0)
def same(test=None):
    import numpy as np;g=lambda n,k:dict(np.load(M8.E+n+'.jsonl.'+k+'.npz').items());X=rd(test or 's164')['rows'];bad=N=0
    def eq(what,a,r,b,s,x):
        nonlocal bad,N
        p=len(x['prompt_ids']);e=p+x['n_end']-1;c=slice(p-1,e);l=slice(p+1,e+1);o={}
        for k in('lp','lp1','top1','te','kl'): w=a['r157'][k][r,c]!=b['r157'][k][s,c];w.any() and o.update({k:f'differs from {p-1+int(w.argmax())}'})
        for z,k in enumerate(('state codes','KV blocks')): w=a['r157']['crc'][r,:,z]!=b['r157']['crc'][s,:,z];(w.any() or not a['r157']['crc'][r,blk(p)+1:blk(e)+1,z].all()) and o.update({k:f'differs from block {int(w.argmax())}'})
        (a['j107']['ledger'][r,l]!=b['j107']['ledger'][s,l]).any() and o.update(ledger='differs');bad+=bool(o);N+=1;print(what,x['group'],e-p+1,'tokens:',o or 'log p, first choice, KL, stored state and KV, bytes the same bit for bit','FAIL' if o else 'PASS')
    r={k:g(test or 's164',k) for k in('r157','j107')};i={(x['group'],M8.arm(x)):k for k,x in enumerate(X)}
    for x in X:
        if M8.arm(x)=='A': eq('all 64 units together = the block arm, all blocks at once',r,i[x['group'],'A'],r,i[x['group'],'B'],x)
    if not test:
        y={k:g('s164o',k) for k in('r157','j107')}
        for k,x in enumerate(X):
            if M8.arm(x) in('R','B'): eq(M8.arm(x)+' of joint164.py = joint161.py',r,k,y,k,x)
    assert N and not bad,'not the same'
def main(w,v):
    if w!='check': return dict(spec=spec,ledger=ledger,units=units,same=same)[w]()
    bad=0
    for n in v:
        try:
            if n=='s164o': M8.check(n)
            else: check(n)
            as161.loss(n)
        except (AssertionError,FileNotFoundError) as e: print(n,'CHECK FAIL',str(e)[:600]);bad=1
    sys.exit(bad)
if __name__=='__main__':
    sys.modules['mk164']=sys.modules['__main__']
    try: main(sys.argv[1],sys.argv[2:])
    except AssertionError as e: print('FAIL',str(e)[:600]);sys.exit(1)
