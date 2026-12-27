"""sched179.py (host, numpy, no GPU; step 179): caps as a ratio of the memory with nothing lowered -> what goes down when, forecast damage, tables and specs for the drivers. Prices: half max(I, S) a token as priceR164.npz / path178.py; state ALWAYS p164h, KV from --kv
CAP    M = r (KV 4 bit x (T / 128 - 1) blocks + UB + WIN) + allowance; T = 5,120 | 12,288 | 24,576 new tokens (plan.md: 62.2 / 124.6 / 231.6 MB before r). Allowance = blocks the prompt adds, (p + T) // 128 - T // 128, at their 2-BIT size (589,824 B): plan.md says only 'the prompt's allowance'; 2 bit is what the caps of step 164 gave a
       prompt block, and it makes the reach of an all-2-bit arm the same for every prompt. The ledger charges T // 128 blocks at the end, one more than the plan's formula has: equal in all arms
ARMS   R  8 bit > A2 width in one step, with KV units in one queue (today's arm; joint179.py)      Q  step 178's queue: state heads step by step down their hull over the SERVED widths, no floor      F  Q with a floor: no step takes the state below --floor
       L  state last: the steps of Q only when all KV is at 2 bit      P  PM-KVQ 4 > 3 > 2, all layers, 8-bit state for ever
       Next step in R, Q, F, L: when the ledger asks, the least damage a token per byte freed NOW (the tokens left are the same for all candidates). Nothing left: the row ends there, memory full
MENU   --cells NPZ (s6 s4 s3 s2 [768]); --drop 6,3 = widths that failed: they leave the menu except in heads where A2 has them (step 178's rule)
DAMAGE nats a text = sum over new tokens t of S(t) rate(t), S = share of the class's originals longer than t, rate = prices of all that is down. Chosen on 16 texts, priced on the other 16, both ways, mean. An arm stops when full, so its own sum covers fewer tokens: arms are compared over the COMMON range (up to the shortest reach of the five), and
       reach + share of texts cut are told beside it. FORECAST only: one floor a memory (1.6 to 1.9 nats, once) not in it, additive prices
usage  sched179.py forecast [--kv PREFIX] [--cells F] [--drop w,w] [--floor B] [--r .6,.5,.7] [--k N4,N8,N16] [--json F]      PREFIX_*.npz = parts of price179h.py, any split of the 32 texts (default: signs on; O + 'p164h_s0' = old prices)
       sched179.py specs --out DIR --k N4 --r .6 [--arms R,P,G,U]     q179a60R0 .. : R = ours (joint179.py), Q F L (joint179w.py), P = PM-KVQ on 8 bit (joint179p.py), G = GGA + PW state filling what KV 2 bit leaves (joint179f.py; plan file: mkplan179.py), U = 2611.38968's least loss that fits (joint179u.py)
       sched179.py smoke --out DIR | check"""
import os,sys,glob,json,hashlib,argparse,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);import price164 as P4,mk179 as K9
F,PR=P4.F,P4.PR;O=F.D+'E-0191/out/f/';UB,WIN,PB,T1=K9.UB,K9.WIN,K9.PB,K9.T1;LIM=dict(N4=5120,N8=12288,N16=24576);CL=dict(N4='a',N8='b',N16='c');W=[2,3,4,6,8];B=np.array([K9.c(w) for w in W],float);A2=np.array(K9.W2);IA=np.array([W.index(w) for w in A2]);B4,B2=64*17408,64*9216;SV=np.repeat([4096.,4096.],64)      # a block of a unit frees 4,096 B in either step
ARMS='RQFLP';NAME=dict(R='R: 8 bit > A2 at once',Q='queue, no floor',F='queue, floor',L='state last, same menu',P='PM-KVQ, 8-bit state')
def cap(r,k,p): T=LIM[k];return int(r*((T//128-1)*B4+UB+WIN))+((p+T)//128-T//128)*B2
def load(kv):
    """per text: state I/2, S [32, 3, 768, 5]; KV [32, 3, 64 units, (4 > 3, 3 > 2)]"""
    z=[np.load(O+f'p164h_s0_{p}.npz') for p in P4.PARTS];g=lambda Z,k:np.concatenate([x[k] for x in Z]);rid=g(z,'rids').tolist();fs=sorted(glob.glob(kv+'_*-*.npz'));Z=[np.load(f) for f in fs];rk=g(Z,'rids').tolist();assert len(set(rk))==len(rk)==32 and set(rk)==set(rid),('KV prices: not the 32 texts of the state prices',len(rk),fs);i=[rk.index(x) for x in rid]
    U=lambda a:np.moveaxis(a[i][...,[1,0]],3,2).reshape(32,3,64,2);x=dict(sI=g(z,'st_I').sum(-1).reshape(32,3,768,5)/2,sS=g(z,'st_S1').reshape(32,3,768,5)**2/2,kI=U(g(Z,'kv_I').sum(-1))/2,kS=U(g(Z,'kv_S1'))**2/2);assert all(np.isfinite(v).all() for v in x.values());assert (Z[0]['s']==z[0]['s']).all()
    if 'kvsign' in Z[0].files: assert len({int(v['kvsign']) for v in Z})==1
    return x,dict(kv=[os.path.basename(f) for f in fs],kvsign=int(Z[0]['kvsign']) if 'kvsign' in Z[0].files else None,new='p179h' in os.path.basename(kv),sha=hashlib.sha256(b''.join(open(f,'rb').read() for f in fs)).hexdigest()[:16])
def prices(x,t):
    f=lambda a,b:np.maximum(x[a][t].mean((0,1)),x[b][t].mean((0,1)))/2048;s=f('sI','sS');s-=s[:,4:];return np.maximum(np.maximum.accumulate(s[:,::-1],1)[:,::-1],0),f('kI','kS')
def menu(cells,drop):
    z=np.load(cells);m=np.zeros((768,5),bool);m[:,4]=1
    for w in(6,4,3,2): i=W.index(w);m[:,i]=(z[f's{w}'] if w not in drop else False)|(A2==w)
    return m
def hull(c,ok):      # steps with rising damage a byte over the allowed widths
    o=[];i=4
    while 1:
        a=[j for j in range(i) if ok[j]]
        if not a: return o
        r=[(c[j]-c[i])/(B[i]-B[j]) for j in a];j=a[int(np.argmin(r))];o.append((i,j));i=j
from verify179 import walk,grid
def solve(arm,M,p,T,st,kv,m,floor):
    """-> events [(n, 's' | 'k', head | unit, width)], last token held"""
    H=[([(4,IA[i])] if IA[i]<4 else []) if arm=='R' else hull(st[i],m[i]) for i in range(768)];q=np.zeros(768,int);r=np.full(768,np.inf);f=np.zeros(768)
    def upd(i):
        r[i]=np.inf
        if q[i]<len(H[i]): a,b=H[i][q[i]];f[i]=B[a]-B[b];r[i]=(st[i,b]-st[i,a])/f[i]
    for i in range(768): upd(i)
    D=kv.T.ravel();cut=np.zeros(128,bool);S=float(UB);E=[]
    for n in grid(p,p+T):
        b=n//128
        while S+WIN+b*(B4-(SV*cut).sum())>M:
            a=~cut;a[64:]&=cut[:64];x=np.where(a,D/(SV*b),np.inf) if b else np.full(128,np.inf);j=int(x.argmin());y=r if arm!='F' else np.where(S-f>=floor,r,np.inf);i=int(y.argmin());free=arm!='L' or cut.all()
            if x[j]==np.inf and (y[i]==np.inf or not free): return [e for e in E if e[0]<n],n-1
            if free and y[i]<=x[j]: E.append((n,'s',i,W[H[i][q[i]][1]]));S-=f[i];q[i]+=1;upd(i)
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def pmk(M,p,T):
    nb=K9.nbp(M);E=[];c=4
    for n in grid(p,p+T):
        w=next((w for w in(4,3,2) if n//128*K9.PQ[w]<=nb*K9.PQ[2]),0)
        if not w: return E,n-1
        while c>w: c-=1;E+=[(n,'k',u,c) for u in range(64)]
    return E,p+T
def rates(E,p,T,st,kv):
    """[2, T] damage a token of state and KV at new token t = 1 .. T"""
    d=np.zeros((2,T+1));cur=np.full(768,4)
    for n,k,i,w in E:
        if k=='s': j=W.index(w);d[0,n-p]+=st[i,j]-st[i,cur[i]];cur[i]=j
        else: d[1,n-p]+=kv[i,3-w]
    return np.cumsum(d,1)[:,:T]
def table(E,arm):
    T={}
    for n,k,i,w in E: e=T.setdefault(n,dict(s={},k={}));e[k][i]=w      # several steps at one token: the last one, coded once
    o=[]
    for n,e in T.items():
        x={}
        if e['s'] and arm=='R': x['s']=[sorted(int(i) for i in e['s'])]
        elif e['s']: x['m']=[[w,sorted(int(i) for i,v in e['s'].items() if v==w)] for w in sorted(set(e['s'].values()),reverse=True)]
        if e['k']: x['l']=[['KV'[u//32],u%32//4,u%4,int(w)] for u,w in sorted(e['k'].items())]
        o.append([n,x])
    return o
def prompts(k):
    G={}
    for f in sorted(glob.glob(K9.SP+f'/bd64{CL[k]}R_[0-9][0-9].json')):
        for x in json.load(open(f))['rows']: p=len(x['prompt_ids']);G.setdefault((p//128,(p+LIM[k])//128),[]).append(p)
    assert sum(map(len,G.values()))==400;return [(int(np.sort(v)[len(v)//2]),len(v)) for v in G.values()]
def forecast(a):
    x,src=load(a.kv);R=np.random.default_rng(0).permutation(32);h=[prices(x,R[:16]),prices(x,R[16:])];m=menu(a.cells,a.drop);J=[];print('KV prices',src,'| state prices p164h | widths left out',a.drop or 'none','| floor',a.floor);print('KV a token, sum over units, 4>3, 3>2:',prices(x,np.arange(32))[1].sum(0).round(6))
    for k in a.k:
        T=LIM[k];SU=PR.surv(k,T);Q=prompts(k)
        for r in a.r:
            o={c:[] for c in ARMS}
            for p,wt in Q:
                M=cap(r,k,p)
                for z in(0,1):
                    y={}
                    for c in ARMS: E,e=pmk(M,p,T) if c=='P' else solve(c,M,p,T,*h[z],m,a.floor);y[c]=(rates(E,p,T,*h[1-z])*SU,e-p,E)
                    cm=min(v[1] for v in y.values())
                    for c,(d,e,E) in y.items():
                        s=np.full(768,8);u=np.full(64,4);t=[n-p for n,q,*_ in E if q=='s']
                        for n,q,i,w in E: (s if q=='s' else u)[i]=w
                        o[c].append((wt,e,*d[:,:cm].sum(1),*d[:,:e].sum(1),SU[e-1] if e<T else 0.,s.mean(),u.mean(),96+sum(K9.c(int(v)) for v in s),t[0] if t else T,np.median(t) if t else T,cm))
            print(f'\n{k} r {r:.2f}: cap {r*((T//128-1)*B4+UB+WIN)/1e6:.1f} MB + prompt; nats a text over the common range | whole own range | tokens held of {T:,}, texts cut % | at the end: mean code bits of state, KV; state bytes | first, median state step')
            for c in ARMS:
                v=np.array(o[c]);w=v[:,0]/v[:,0].sum();v=(v*w[:,None]).sum(0);J.append(dict(k=k,r=r,arm=c,common=v[2]+v[3],common_state=v[2],common_kv=v[3],own=v[4]+v[5],reach=v[1],cut=v[6],state_bits=v[7],kv_bits=v[8],state_bytes=v[9],common_to=v[12]))
                print(f'  {c} {NAME[c]:24s} {v[2]+v[3]:7.2f} = state {v[2]:5.2f} + KV {v[3]:6.2f} to {v[12]:6.0f} | {v[4]+v[5]:7.2f} | {v[1]:6.0f} {100*v[6]:5.1f} | {v[7]:.2f} {v[8]:.2f} {v[9]/1e6:5.2f} MB | {v[10]:.0f} {v[11]:.0f}',flush=True)
    if a.json: json.dump(dict(src=src,drop=a.drop,floor=a.floor,rows=J),open(a.json,'w'),indent=0,default=float)
def gga(budget):
    """the published gradient plan (GGA + PW costs, DP; E-0128 p52, step 156's dp) at another number of bytes, widths 2 3 4 6 8; at 6,998,368 B it is DB7, head for head"""
    X=os.path.join(HERE,'../..');t=open(X+'/E-0156/code/mkplans156.py').read();g=dict(np=np);exec(t[t.index('D = 128;'):t.index('cal, stepf')],g);Z=np.load(X+'/E-0128/results/p52/calib152.npz');V=[int(v) for v in Z['widths']];c=Z['cost'].astype(float)[:,[V.index(w) for w in W]];u=[g['hb'](w)//128 for w in W]
    if budget>=UB: return np.full(768,8)
    for d in range(80):
        b=np.array([W[v] for v in g['dp'](c,u,(budget-g['FIX'])//128-d)])
        if g['by'](b)<=budget: return b
LOSS={8:.274,6:.394,4:1.452,3:2.254,2:3.017}      # 2611.38968's own grid on our menu at KV 2 bit, nats a token (grid173.py, r2501 to r2503); KV 3 or 4 bit fits no cap of this step beside any state
def static(r,k):
    """-> (state plan of GGA + PW that fills the cap beside KV 2 bit, its bytes), (uniform state width of 2611.38968: least loss that fits)"""
    q=LIM[k]//128;M=cap(r,k,0);lo=96+768*K9.c(2);assert lo+WIN+q*64*13312>M,'KV 3 bit fits: not looked at here';room=M-WIN-q*B2;w=gga(room) if room>=lo else np.full(768,2);by=96+sum(K9.c(int(v)) for v in w)
    ok=[b for b in LOSS if K9.US(b)+WIN+q*B2<=M];b=min(ok,key=LOSS.get) if ok else 2      # q = every block of the target length (partner p93, 12-28; before: q - 1). The specs q179a60U were written before: state 6 bit, up to 128 tokens short; the 4 bit this gives is arm V (mkV179.py)
    if room<lo or not ok: print(f'{k} r {r}: no static split holds the target length; taken: the one that reaches farthest')
    return w,by,b,(M-WIN-K9.US(b))//B2>=q
def specs(a):
    """q179<class><100 r><arm>0 | 1: seed 1 | seed 2, 200 rows each in the slots of steps 164, 166; longest original first (len0)"""
    out=os.path.abspath(a.out);k=a.k[0];T=LIM[k];assert len(a.k)==1;tabs=[c for c in a.arms if c in 'RQFL'];src=None;os.makedirs(out,exist_ok=True)
    if tabs: x,src=load(a.kv);assert src['new'] or os.path.realpath(out)!=os.path.realpath(BASE),'old KV prices: a dry run does not go to the live folder';assert not src['new'] or src['kvsign']==a.kvsign,('prices of the other KV code',src['kvsign'],a.kvsign);st,kv=prices(x,np.arange(32));m=menu(a.cells,a.drop)
    K9.SP=out;fs=sorted(glob.glob(BASE+f'/bd64{CL[k]}R_[0-9][0-9].json'));X=[json.load(open(f)) for f in fs];mf=len(X[0]['rows']);X=[y for d in X for y in d['rows']];assert len(X)==400;mid=[[f'V178w{w}',f'V178cw{w}'] for w in(6,4,3,2)]
    for r in a.r:
        gw,gb,ub,full=static(r,k) if set(a.arms)&set('GU') else (None,)*4
        for c in a.arms:
            done={};seen={};R=[];tag=f'{CL[k]}{round(100*r)}{c}';H=K9.HEAD;fit=[]
            hd=dict(H['j']) if c=='R' else dict(H['j'],driver='joint179w',mid=mid,cells=os.path.basename(a.cells),drop=a.drop) if c in 'QFL' else dict(H['p']) if c=='P' else dict(H['s'],plan=f'G79{tag[:-1]}',pb=gb,codec='nearest',driver='joint179f') if c=='G' else dict(H['u'],uni=dict(b=ub,kv=2,ef=0))
            for y in X:
                p=len(y['prompt_ids']);M=cap(r,k,p);q={v:z for v,z in y['meta'].items() if v not in('tab','by','price','res','gate','pmk')};assert y['n_end']==T
                if c=='P': z=dict(j='PMK',plan='U8',pmk=dict(fin=[2]*8,nb=K9.nbp(M)))
                elif c=='G': z=dict(j='SPs',kvw=2,plan=hd['plan'],state=gb,res='NONE',gate=1)
                elif c=='U': z=dict(j='SPs',kvw=2,plan='uniform',x=1,state=K9.US(ub),res='NONE',gate=1)
                else:
                    if p not in done: E,e=solve(c,M,p,T,st,kv,m,a.floor);t=table(E,c);g=walk(t,p,p+T,M,every=False);assert (len(g)==len(grid(p,p+T)) if e==p+T else max(g)<=e<128*(max(g)//128+1)==e+1),(c,p,e,max(g));seen[p,M]=e-p;assert any('l' in v for _,v in t),'no KV unit goes down: not a unit row';done[p]=t
                    z=dict(j='Tab',plan='A2',res='A2F',gate=1,tab=done[p],by=NAME[c],price=src['sha'])
                n=dict(y,rid=f"{y['group']}_79{tag}{y['rid'][-1]}",meta=dict(q,label='step179',arm='d79'+tag,M=M,last=p+T,len0=min(T,(q['len1']+q['len2'])/2),**z))
                if c=='U': n['sched']=[[1,['exact']]]
                R.append(n)
                if (p,M) not in seen: seen[p,M]=min(p+T,128*(K9.nbp(M) if c=='P' else (M-WIN-z['state'])//B2)+127)-p      # static and PM-KVQ rows: the last block that fits at 2 bit; = mk179.walk (seen on N4, N8)
                fit.append(seen[p,M])
            for i in '12': S=[x for x in R if x['rid'][-1]==i];assert len(S)==200==len({x['group'] for x in S});K9.put(f'q179{tag}{int(i)-1}',dict(hd,kvsign=a.kvsign,mf=mf,rows=S))
            if c=='G': f=os.path.join(HERE,'wid179g.json');Z=json.load(open(f)) if os.path.exists(f) else {};assert Z.get(hd['plan'],gw.tolist())==gw.tolist(),'other widths on file';Z[hd['plan']]=gw.tolist();json.dump(Z,open(f,'w'))
            what=f"{len(done)} tables" if done else f'state {gb} B, mean {gw.mean():.2f} code bits, widths {dict(zip(*[v.tolist() for v in np.unique(gw,return_counts=True)]))}' if c=='G' else f'uniform state {ub} bit = {K9.US(ub)} B, loss +{LOSS[ub]} a token' if c=='U' else f'{len(set(x["meta"]["pmk"]["nb"] for x in R))} numbers of blocks'
            print(f'q179{tag}0, 1: 2 x 200 rows, {mf} slots, {hd["driver"]}, KVSIGN {a.kvsign}; {what}; new tokens a row can hold: {min(fit)} to {max(fit)} of {T}',flush=True)
BASE=K9.SP
def smoke(a):
    """s179w: mk179.py smoke's 16 texts and small caps, tables of arm Q (state path); s179f: the same texts with the GGA + PW plan of N4 at .60, KV 2 bit. Into --out"""
    out=os.path.abspath(a.out);os.makedirs(out,exist_ok=True);src=[json.load(open(f'{BASE}/s179{c}.json'))['rows'] for c in 'js'] if os.path.exists(BASE+'/s179j.json') else None
    if not src:
        t={};K9.put=lambda n,d:t.update({n:d});K9.smoke();src=[t['s179j']['rows'],t['s179s']['rows']]
    x,_=load(a.kv);st,kv=prices(x,np.arange(32));m=menu(a.cells,a.drop);R=[];V=set()
    for y in src[0]:
        p=len(y['prompt_ids']);M=y['meta']['M'];E,e=solve('Q',M,p,y['n_end'],st,kv,m,0);t=table(E,'Q');g=walk(t,p,p+y['n_end'],M,every=False);V|={w for _,v in t for w,_ in v.get('m',[])};R.append(dict(y,rid=y['rid'].replace('_79j','_79w'),meta=dict(y['meta'],arm='s179w',tab=t,by=NAME['Q'])))
    gw,gb,*_=static(.6,'N4');F_=[dict(y,rid=y['rid'].replace('_79s','_79f'),meta=dict(y['meta'],arm='s179f',plan='G79a60',state=gb,M=y['meta']['M']-PB+gb)) for y in src[1]];K9.SP=out;j=dict(K9.HEAD['j'],driver='joint179w',mid=[[f'V178w{w}',f'V178cw{w}'] for w in(6,4,3,2)],cells=os.path.basename(a.cells),drop=a.drop,kvsign=a.kvsign,mf=8)
    put('s179w',dict(j,rows=R),out);put('s179f',dict(K9.HEAD['s'],plan='G79a60',pb=gb,codec='nearest',driver='joint179f',kvsign=a.kvsign,mf=8,rows=F_),out);print('s179w, s179f:',len(R),'rows; widths the paths visit',sorted(V,reverse=True))
def put(n,d,out):
    f=f'{out}/{n}.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,(f,'other content');open(f,'w').write(t)
def check(a):
    """own bookkeeping of solve = walk = mk179.walk (R), never over the cap, full exactly where nothing more goes down"""
    x,_=load(a.kv);st,kv=prices(x,np.arange(32));m=menu(a.cells,a.drop);n=full=0
    for k in LIM:
        for r in(.5,.6,.7):
            for p in(37,127,128,300,1024):
                M=cap(r,k,p);T=LIM[k]
                for c in 'RQFL':
                    E,e=solve(c,M,p,T,st,kv,m,a.floor);t=table(E,c);g=walk(t,p,p+T,M);assert max(g)==e and list(g)==list(range(p,e+1));n+=len(g)
                    if c=='F': assert min(v[1] for v in g.values())>=a.floor
                    if c!='R': assert all(m[h,W.index(w)] for _,q in t for w,s in q.get('m',[]) for h in s)
                    if c=='R': y=K9.walk(dict(prompt_ids=[0]*p,meta=dict(j='Tab',tab=t,M=M)),p+T);assert {i:(v[0],v[2]) for i,v in g.items()}==y
                    low=PB if c=='R' else 96+sum(K9.c(W[int(np.flatnonzero(m[h])[0])]) for h in range(768)); full+=e<p+T
                    if c!='F' and e<p+T: assert low+WIN+(e+1)//128*B2>M,(c,k,r,p,e)      # the block that ended it does not fit with everything at its lowest width
                E,e=pmk(M,p,T);y=K9.walk(dict(prompt_ids=[0]*p,meta=dict(j='PMK',M=M,pmk=dict(nb=K9.nbp(M)))),p+T);assert max(y)==e;u=[4]*64;z=dict()
                for i,_,j,w in E: z.setdefault(i,[]).append((j,w))
                for i in y:
                    for j,w in z.get(i,[]): u[j]=w
                    assert set(u)==set(y[i][1])
                n+=len(y)
    print(f'sched179 check: bytes and widths of every arm = outside formula at {n} row-tokens, three classes, three ratios, five prompts; never over the cap, floor kept, menu kept, {full} arms ended by full memory, each where the next block does not fit at the lowest widths; lowest state of the menu {low} B: PASS')
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('mode',choices=('forecast','specs','check','smoke'));L=lambda t:lambda s:[t(v) for v in s.split(',') if v];q.add_argument('--kv',default=O+'p179h_k1');q.add_argument('--cells',default=os.path.join(HERE,'cells178.npz'));q.add_argument('--drop',type=L(int),default=[]);q.add_argument('--floor',type=int,default=PB);q.add_argument('--r',type=L(float),default=[.6,.5,.7]);q.add_argument('--k',type=L(str),default=['N4','N8','N16']);q.add_argument('--json');q.add_argument('--out');q.add_argument('--arms',default=['R','P','G','U'],type=L(str));q.add_argument('--kvsign',type=int,default=1)
    a=q.parse_args();globals()[a.mode](a)
