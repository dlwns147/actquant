"""mk159b.py (host or container; python3, torch free): step 159 B, tables with middle widths for joint159b.py. mk158.py is imported, not edited; its tables are tables here
  A TABLE is mk158's {n: {'s': .., 'k': .., 'new': ..}} + 'm': [[w, [x ..]] ..]: heads x go to the middle width w (6 or 4) at token n
  path(x)      widths head x may take on its way down, e.g. [6, 4, 3]: middle widths above its last one whose constants serve it (con159b.py 'use'), then the last. A width that does not serve a head is left out: the head STAYS AT THE WIDTH ABOVE until its next one
  c(w)         bytes of a head at w bits (mk158.c): 19,008 (8), 14,912 (6), 10,816 (4), 8,768 (3), 7,488 (2)
SCHEDULES      fill(order, p, end, cap, start): as mk158.fill, units ('s', heads) last width | ('m', w, heads) those of the heads that may have width w and are wider go there | ('k' ..), ('b' ..) as there. A unit with nothing left to do is passed over
               stairs(groups)   every group 8 > 6, then every group 6 > 4, then every group > last       ladder(groups)   group by group, each all the way down in three steps
               swap(table, seed)   heads dealt anew among heads of the same path: bytes equal to the byte at every token
SPEC           s159b: 2 texts x 8 rows, joint159b.py: R, JK, JL, G8, OO with tables WITHOUT middle widths, and ST (stairs of 8 groups, interleaved with KV cuts, under the cap), LA (ladder), MF (one group at 6 bit from an early token to the end, one from the prompt's end 8 > 4 where they may)
               s159bo: the same rows on joint158.py, R in the places of ST, LA, MF       c159b: CPU test, 1 text
  spec | ledger | check SPEC.. | same"""
import json,os,sys,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk158 as B
MK,E,rd,PB,UB,WIN,blk,FAR,HB,W2,c,C1,C2,ALL,js,tokens,JK,JL,copy,arm,table=B.MK,B.E,B.rd,B.PB,B.UB,B.WIN,B.blk,B.FAR,B.HB,B.W2,B.c,B.C1,B.C2,B.ALL,B.js,B.tokens,B.JK,B.JL,B.copy,B.arm,B.table
MID=[["U6","U6h"],["U4","U4h"]];WID=[6,4];USE=json.load(open(os.path.join(HERE,'use159b.json')));USE={6:USE['6'],4:USE['4']};assert all(len(u)==768 for u in USE.values()) and not any(USE[w][x] and W2[x]>=w for w in WID for x in ALL)
may=lambda x,w:bool(USE[w][x])
def path(x): return [w for w in WID if may(x,w)]+[W2[x]]
GONE='last'
class Heads:
    """widths and bytes of the state"""
    def __init__(s): s.w={};s.b=UB
    def width(s,x): return s.w.get(x,8) if s.w.get(x)!=GONE else W2[x]
    def can(s,x,w): return s.w.get(x)!=GONE and (w is None or (may(x,w) and w<s.w.get(x,8)))
    def go(s,x,w):
        assert s.can(x,w),('head cannot go there',x,s.w.get(x,8),w);s.b-=c(s.width(x));s.w[x]=GONE if w is None else w;s.b+=c(s.width(x))
def moves(e): return [(x,w) for w,g in e.get('m',[]) for x in g]+[(x,None) for g in e.get('s',[]) for x in g]
def walk(T,p,end):
    """{n: ([blocks at 4, 3, 2 bit], bytes, no head has moved)} n = p + 1 .. end"""
    o={};b=[4]*blk(p);H=Heads();ph=4;left=dict(T)
    def go(n):
        e=left.pop(n,{});m=moves(e);assert len({x for x,_ in m})==len(m),('a head twice at one token',n)
        for x,w in m: H.go(x,w)
        for z,w in e.get('k',[]): assert z<len(b) and w<b[z],('block',n,z,w);b[z]=w
    if p in left: go(p)
    for n in range(p+1,end+1):
        if blk(n)>len(b): ph=left.get(n,{}).get('new',ph);b.append(ph);go(n);assert len(b)==blk(n)
        w=[b.count(v) for v in(4,3,2)];o[n]=(w,H.b+WIN+sum(k*HB[v] for k,v in zip(w,(4,3,2))),not H.w)
    assert not [n for n in left if n<=end],('entries at tokens that are no event',sorted(left));return o
def fill(order,p,end,cap,start=False):
    cap_=cap if callable(cap) else lambda n:cap;Q=[[*u[:2],list(u[2])] if u[0]=='m' else [u[0],list(u[1]) if u[0]=='s' else u[1],u[2] if len(u)>2 else 1] for u in order];b=[4]*blk(p);H=Heads();ph=4;said=True;T={};used=lambda:H.b+WIN+sum(HB[w] for w in b)
    def down(n,e,seen):
        for u in Q:
            if u[2]==0: continue
            if u[0] in 'sm':
                w=u[1] if u[0]=='m' else None;g=[x for x in (u[2] if w else u[1]) if H.can(x,w)]
                if not g: u[2]=0;continue
                if seen&set(g): return None      # a head moves once a token: the next step of this group waits for the next event
                u[2]=0;seen|=set(g);[H.go(x,w) for x in g];e.setdefault('m' if w else 's',[]).append([w,g] if w else g);return True
            if u[0]=='k': z=next((i for i,w in enumerate(b) if w==u[1]+1),None)
            else: z=u[1] if u[1]<len(b) and b[u[1]]>u[2] else None
            if z is None: continue
            w=u[1] if u[0]=='k' else u[2];b[z]=w;k=e.setdefault('k',[]);k[:]=[v for v in k if v[0]!=z]+[[z,w]]
            if u[0]=='k' and u[2] is not None: u[2]-=1
            elif u[0]=='b': u[2]=0
            return True
        return False
    for n in ([p] if start else [])+list(tokens(p,end)):
        e={};seen=set()
        if n>p and blk(n)>len(b):
            b.append(ph)
            if not said: e['new']=ph;said=True
        while used()>cap_(n):
            r=down(n,e,seen)
            if r is None:      # merge: the group that already moved at this token goes further in one conversion
                for u in Q:
                    if u[2]==0: continue
                    w=u[1] if u[0]=='m' else None;g=[x for x in (u[2] if w else u[1]) if H.can(x,w)] if u[0] in 'sm' else []
                    if g and seen&set(g): break
                u[2]=0;gs=set(g);e['m']=[[v,[x for x in q if x not in gs]] for v,q in e.get('m',[])];e['m']=[v for v in e['m'] if v[1]];[H.go(x,w) for x in g];seen|=gs;e.setdefault('m' if w else 's',[]).append([w,g] if w else g)
                if not e['m']: del e['m']
            elif not r: raise ValueError(f'nothing left to lower at {n} tokens, {used()} B over the cap of {cap_(n)}')
        if e: T[n]=e
        if e.get('k') and 4 not in b and ph==4: ph=3;said=False
    return T
stairs=lambda G:[('m',6,g) for g in G]+[('m',4,g) for g in G]+[('s',g) for g in G]
ladder=lambda G:[u for g in G for u in(('m',6,g),('m',4,g),('s',g))]
def swap(T,seed):
    r=random.Random(seed);k=lambda x:tuple(path(x));to={};A=list(dict.fromkeys(x for n in sorted(T) for x,_ in moves(T[n])))
    for q in sorted(set(map(k,ALL))): a=[x for x in A if k(x)==q];to.update(zip(a,r.sample([x for x in ALL if k(x)==q],len(a))))
    return {n:dict(e,**({'s':[sorted(to[x] for x in g) for g in e['s']]} if 's' in e else {}),**({'m':[[w,sorted(to[x] for x in g)] for w,g in e['m']]} if 'm' in e else {})) for n,e in T.items()}
# ---------------------------------------------------------------- specs
def tab(x,name,T,end,m): r=MK.row(x,'R',end,m,'Tab',name);r['meta'].update(M=m,tab=js(T));walk(T,len(x['prompt_ids']),end);return r
def mix(units,every,k): return [v for i,u in enumerate(units) for v in([u]+([k] if i%every==every-1 else []))]
G8,END,CAP=B.G8,B.END,B.CAP;ARM=('R','JK','JL','G8','OO','ST','LA','MF');OLD=('R','JK','JL','G8','OO')
def smoke(x):
    p=len(x['prompt_ids']);O={r['meta']['arm']:r for r in B.smoke(x)};t=list(tokens(p,END));rest=[('k',3,None),('k',2,None)]
    # caps low enough that the last steps are reached before the end: all state in the last store + the KV of the end at mixed widths
    lo=PB+WIN+(blk(END)-3)*HB[3]+3*HB[2]+60000;T={'ST':fill(mix(stairs(G8),3,('k',3,1))+rest,p,END,lambda n:max(lo,UB+WIN+blk(p)*HB[4]-int((n-p)/(END-256-p)*(UB+WIN+blk(p)*HB[4]-lo)) if n<END-256 else lo)),'LA':fill(mix(ladder(G8),4,('k',3,1))+rest,p,END,lambda n:max(lo,UB+WIN+blk(p)*HB[4]-int((n-p)/(END-256-p)*(UB+WIN+blk(p)*HB[4]-lo)) if n<END-256 else lo))}
    six=[x_ for x_ in G8[0] if may(x_,6)];four=[x_ for x_ in G8[1] if may(x_,4)];T['MF']={p:{'m':[[4,four]]},t[1]:{'m':[[6,six]]},t[5]:{'m':[[4,[x_ for x_ in six[::2] if may(x_,4)]]],'s':[four[::2]]}}
    for a in('ST','LA'):
        v=[n for n in T[a] if 'm' in T[a][n] or 's' in T[a][n]];assert len(v)>=6 and any('s' in T[a][n] for n in v) and all(any(w==q for n in v for q,_ in T[a][n].get('m',[])) for w in WID),(a,p,{n:list(e) for n,e in T[a].items()})
    top={a:max(v[1] for v in walk(T[a],p,END).values()) for a in T};return [O['R'],*(O[a] for a in OLD[1:])]+[tab(x,a,T[a],END,FAR if a=='MF' else top[a]) for a in ARM[5:]]
def spec():
    X=MK.texts()[:2];h=X[1]['prompt_ids']+X[1]['hist'];X[1]=dict(X[1],prompt_ids=h[:300],hist=h[300:]);R=[r for x in X for r in smoke(x)];h=B.MK.Z.head();ref={r['group']:r for r in R if arm(r)=='R'}
    old=lambda r:r if arm(r) in OLD else dict(ref[r['group']],rid=r['rid'],meta=dict(ref[r['group']]['meta'],arm=arm(r)))
    for n,h_,q in(('s159b',dict(h,mid=MID),R),('c159b',dict(h,mid=MID),R[:len(ARM)]),('s159bo',h,[old(r) for r in R])): json.dump(dict(h_,rows=q),open(MK.R+n+'.json','w'))
    for r in R:
        if 'tab' in r['meta'] and arm(r) not in OLD: p=len(r['prompt_ids']);T=table(r);F=walk(T,p,END);print(f"  {r['rid']}: prompt {p}, bytes {min(v[1] for v in F.values())} to {max(v[1] for v in F.values())};",{n:[*(f'{len(g)}>{w}' for w,g in e.get('m',[])),*(f'{len(g)}>last' for g in e.get('s',[])),*(f'b{z}:{w}' for z,w in e.get('k',[]))] for n,e in sorted(T.items())})
    print('s159b, s159bo, c159b written:',len(R),'rows')
def simrow(x,end=None): p=len(x['prompt_ids']);return walk(table(x) if 'tab' in x['meta'] else {},p,end or p+x['n_end']-1)
def cost_at(T,n):
    H=Heads()
    for m in sorted(T):
        if m<=n: [H.go(x,w) for x,w in moves(T[m])]
    return H
# ---------------------------------------------------------------- torch-free test
def ledger():
    import joint157 as J7,joint159b as J9;s=J9.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);a=s.index("HK=('HKs'");ns=dict(B2=MK.M.B2,B3=MK.K.B3,WIN=WIN,T1=MK.K.T1,LS=PB,XB=UB,PQB=MK.K.PQ);exec(s[a:s.index("LS=",a)],ns);exec(s[i:j].replace('_c=[None];TAB=lambda *a:_c[0](*a)',''),ns);Tab=J9.tabrow(ns['Row'],[C1,C2,[c(6)]*768,[c(4)]*768],WIN,ns['HB'],WID,[USE[6],USE[4]],W2);n=old=mid=0
    def drive(T,p,end,m):
        nonlocal n
        r=Tab(blk(p),m,p,js(T));F=walk(T,p,end);p in r.tab and r.act(p)
        for q in range(p+1,end+1):
            if blk(q)-len(r.b): r.add(blk(q)-len(r.b),q)
            assert r.now()==F[q][1] and [r.b.count(w) for w in(4,3,2)]==F[q][0];n+=1
        H=cost_at(T,end);assert all({0:8,1:GONE,2:6,3:4}[k]==H.w.get(x,8) for x,k in enumerate(sum(r.where(),[])));return F
    for p in(28,128,166,385,900):
        for l in(1500,5120):
            end=p+l
            for x in(0,32768,1000000,3000000):
                m=PB+WIN+x+MK.b2*blk(end)
                for a,o in(('JK',JK),('JL',JL)):
                    try: T=B.fill(o,p,end,m)
                    except ValueError: continue
                    assert fill(o,p,end,m)==T and walk(T,p,end)==B.walk(T,p,end);old+=1
                if None in MK.sim('JK',p,end,m).values(): continue
                for sd in range(3):
                    r=random.Random(sd+7*p);H=ALL[:];r.shuffle(H);G=[H[i::15] for i in range(15)];o=(stairs if sd else ladder)(G)
                    if sd==2: o=[u for g in G for u in(('m',6,g),)]+r.sample([u for g in G for u in(('m',4,g),('s',g))],30)
                    o=mix(o,3,('k',3,1))+[('k',3,None),('k',2,None)]
                    T=fill(o,p,end,m);F=drive(T,p,end,m) if l==1500 else walk(T,p,end);assert max(v[1] for v in F.values())<=m;assert walk(swap(T,sd),p,end)==F;mid+=1
    print(f'tables without middle widths: fill and walk = mk158 in {old} cases; {mid} schedules with middle widths (groups in stairs, ladders, mixed orders) never over the cap, Row of joint159b.py = walk() at {n} tokens, swap() equal to the byte: PASS');assert old>30 and mid>30
# ---------------------------------------------------------------- checks of a run
def check(n):
    import numpy as np;d=rd(n);X=d['rows'];o=E+n+'.jsonl';L=lambda k:dict(np.load(o+k).items());q,z,s=L('.j107.npz'),L('.r157.npz'),L('.s159.npz');bad=[];say=lambda *a:print(n,*a);H=s['hcrc'];C=z['crc'];full=H.ndim==4;A=s['arr'];wid=[int(w) for w in s['wid']];t=0
    assert s['bits'][:,1].ravel().tolist()==W2 and wid==[int(p[0][1:]) for p in d.get('mid',[])],'plans'
    for k,w in enumerate(wid): assert (s['bits'][:,2+k]==w).all() and s['use'][k].ravel().astype(int).tolist()==[int(v) for v in USE[w]],'heads served'
    ref={x['group']:r for r,x in enumerate(X) if arm(x)=='R'};n0=dict(left=0,safe=0,same=0,moved=0);first={};low={};P={}
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);la=int(q['last'][r]);assert z['rids'][r]==q['rids'][r]==x['rid'] and la==p+x['n_end']-1;T=table(x) if 'tab' in x['meta'] else {};F=simrow(x,la);v=[F[m] for m in range(p+1,la+1)];c_=slice(p+1,la+1);t+=len(v)
        if not((q['ledger'][r,c_]==[a[1] for a in v]).all() and (q['pw'][r,c_,:3]==[a[0] for a in v]).all() and max(a[1] for a in v)<=x['meta']['M']): bad.append((x['rid'],'ledger or widths are not the formula at some token'))
        w=np.full((1+len(wid),768),-1)
        for m,e in T.items():
            for y,b in moves(e): w[0 if b is None else 1+wid.index(b),y]=m
        if not (A[1:,r].reshape(1+len(wid),-1)==w).all(): bad.append((x['rid'],'heads: token of a conversion'))
        P[r]=w;ev=[m for m in T if {'s','m','k'}&set(T[m]) or T[m].get('new',4)<4];first[r]=min(ev) if ev else 1<<30;low[r]=min([y//32 for e in T.values() for y,_ in moves(e)]+[2]*any('k' in e or 'new' in e for e in T.values()) or [99])
        for m in sorted(T):      # bytes of the state from the widths of the heads, apart from walk()
            if m<p+1 or m>la: continue
            st=np.where((w[0]>=0)&(w[0]<=m),C2,[min([wid[k] for k in range(len(wid)) if 0<=w[1+k,y]<=m] or [8]) for y in range(768)]);st=96+sum(int(a) if (w[0,y]>=0 and w[0,y]<=m) else c(int(a)) for y,a in enumerate(st))
            if int(q['ledger'][r,m])-WIN-sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2)))!=st: bad.append((x['rid'],'state bytes from the widths',m))
    say(f'ledger = formula at all {t} row-tokens; every head moved at its tokens; state bytes = 96 + sum over heads at their widths:','FAIL' if bad else 'PASS');b0=len(bad)
    for r,x in enumerate(X):
        i=ref.get(x['group'])
        if i is None or 'tab' not in x['meta']: continue
        p=len(x['prompt_ids']);e=p+x['n_end']-1;f=min(first[r],e);k=z['kl'][r];eq=all(np.array_equal(z[a][r,p-1:f],z[a][i,p-1:f]) for a in('lp','lp1','top1','te'))
        if (k[p-1:f]!=0).any() or not eq: bad.append((x['rid'],'differs from R before its first event',f))
        if f<e and not k[f:min(e,f+64)].max()>1e-9: bad.append((x['rid'],'is still R after its first event',f))
        if full:
            moved=lambda n_:((P[r]>=0)&(P[r]<=n_)).any(0).reshape(24,32)
            for m in range(blk(p)+1,blk(e)+1):
                n_=128*(m+1);dn=moved(n_);same=H[r,m]==H[i,m];only8=(np.array(W2).reshape(24,32)==8)
                if n_<=first[r]:
                    if not same[~dn].all(): bad.append((x['rid'],'an untouched head has other codes than R at',n_))
                    if same[dn&~only8].any(): bad.append((x['rid'],'a converted head still has R\'s codes at',n_))
                    n0['left']+=int((~dn).sum());n0['moved']+=int(dn.sum())
                sf=~dn;sf[low[r]+1:]=False
                if not same[sf].all(): bad.append((x['rid'],'an untouched head at or below the first layer that was touched differs from R at',n_))
                n0['safe']+=int(sf.sum())
            for u in range(r):
                if X[u]['group']!=x['group'] or u not in P: continue
                S=(P[r][:,:32]==P[u][:,:32]).all(0)&(P[r][:,:32]>=0).any(0)
                if S.any(): v=H[r,blk(p)+1:blk(e)+1,0][:,S]==H[u,blk(p)+1:blk(e)+1,0][:,S];n0['same']+=v.size;v.all() or bad.append((x['rid'],X[u]['rid'],'layer 0: heads with the same path at the same tokens differ'))
    say('row = R bit for bit before its first event, not after it; codes by head (crc):',n0,'FAIL' if len(bad)>b0 else 'PASS')
    a=[int(((A[1+k]>0).sum())) for k in range(1+len(wid))];e=s['err'];say('arrivals at',dict(zip(['last',*wid],a)),'; error of the encode, median by store',[round(float(np.nanmedian(v)),6) if np.isfinite(v).any() else None for v in e[1:]])
    if n=='s159b' and not(all(a) and (not full or min(n0.values())>0)): bad.append(('a check was empty',a,n0))
    print(n,'CHECK','FAIL '+str(bad[:8]) if bad else 'PASS');assert not bad
def same(a='s159b',b='s159bo'):
    """tables that use only 8 > last: joint159b.py (middle stores there, empty) = joint158.py"""
    import numpy as np;L=lambda n,k:dict(np.load(E+n+'.jsonl.'+k+'.npz').items());q,Q,z,y,s,S=L(a,'j107'),L(b,'j107'),L(a,'r157'),L(b,'r157'),L(a,'s159'),L(b,'s158');X,V=rd(a)['rows'],rd(b)['rows'];bad=N=0
    for r,(x,v) in enumerate(zip(X,V)):
        if arm(x) not in OLD: continue
        assert x==v;p=len(x['prompt_ids']);e=p+x['n_end']-1;w=slice(p-1,e);c_=slice(p+1,e+1);n=slice(blk(p)+1,blk(e)+1);o={}
        for k in('lp','lp1','top1','te','kl'): o[k]=np.array_equal(z[k][r,w],y[k][r,w])
        o['KV and state crc']=np.array_equal(z['crc'][r,n],y['crc'][r,n]) and bool((z['crc'][r,n]!=0).all());o['codes of every head']=np.array_equal(s['hcrc'][r,n],S['hcrc'][r,n]);o['conversions']=np.array_equal(s['ct'][r],S['ct'][r]) or arm(x)=='R' and (s['ct'][r]==S['ct'][r]).all()
        for k in('ledger','n2','pw'): o[k]=np.array_equal(q[k][r,c_],Q[k][r,c_])
        ok=all(o.values());bad+=not ok;N+=1;print(x['rid'],f'joint159b.py = joint158.py, {e-p+1} tokens:','log p, first choice, KL, codes of every head, KV, bytes, widths bit for bit PASS' if ok else f'FAIL {o}')
    sys.exit(bool(bad) or N!=2*len(OLD))
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        f=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',str(e)[:600]);f=1
        sys.exit(f)
    dict(spec=spec,ledger=ledger,same=same)[w]()
