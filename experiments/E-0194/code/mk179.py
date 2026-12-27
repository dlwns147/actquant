"""mk179.py (host or container; python3, numpy): tables, specs and outside checks for the window of win179.py (step 179). Bytes here are written down again from the rule, not taken from the driver
  walk(x, end)          {n: (bytes, KV widths)} of a row at every number of cached tokens after the prompt; stops before the first token that does not fit
  fit(steps, p, end, M) RE-TIMES a table: its steps in their old order, each as soon as the bytes ask for it (a step = one KV unit one width down, or one state head to its last width). Steps used up: the text ends where the memory is full. steps(tab): the order of a table on file
                        Only old order, new times. The order itself rests on prices measured with 256 exact tokens and the signed 2-bit code and has to be solved again (solve164r.py with this ledger)
  smoke                 specs s179j (our tables), s179p (PM-KVQ, 8-bit state), s179s (GGA + PW, KV 2 bit fixed), s179u (2611.38968's cell, uniform 8-bit state + KV 2 bit): the same 16 texts of N4 in 8 slots, 600 to 1,000 new tokens, small caps so that everything is lowered; rows 0 and 1 are one text; row 2 has a table cut short (or a smaller cap) and must end by full memory
  static8               the KVSIGN check pair: KV 2 bit from the start on the 8-bit state with queue, no cap, class N8, 200 items x 2 seeds: q179bN0, q179bN1 (KVSIGN 0; seeds 1, 2), q179bG0, q179bG1 (KVSIGN 1), 50 slots; driver joint179p, rows SPs; same items, seeds, limits, order
  check SPEC [OUT]      bytes, widths = walk() at every token, never over the cap; ends by full memory exactly where the next block does not fit
  sign OUT OUT2         KVSIGN 0 against 1 where KV is still exact (prompt under 128 tokens, up to 128 cached): a wrong sign anywhere breaks the text at once, a right one only rounds differently
  same OUT OUT2         two runs of one spec: tokens, bytes, widths the same in every row"""
import json,os,sys,math
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
UB,PB,WIN,T1=14598240,6998368,4194304,32768;PQ={4:139264,3:106496,2:73728};KV={4:17408,3:13312,2:9216}      # a block of one head's K or V; x 64 = 1,114,112 | 851,968 | 589,824
c=lambda w:2048*w+2624 if w>2 else 7488      # bytes of a state head, w bit
W2=json.load(open(os.path.join(HERE,'wid161.json')))['A2'];FREE=[c(8)-c(w) for w in W2];assert UB-sum(FREE)==PB
num=lambda r,l,h:32*(r=='V')+4*l+h
kvb=lambda q,u:q*sum(KV[w] for w in u)
def walk(x,end):
    m=x['meta'];p=len(x['prompt_ids']);o={};j=m['j'];st=UB;u=[4]*64 if j=='Tab' else [m.get('kvw',2)]*64;T={n:e for n,e in m.get('tab',[])} if j=='Tab' else {}
    for n in range(p,end+1):
        e=T.pop(n,{});st-=sum(FREE[h] for g in e.get('s',[]) for h in g);q=n//128
        for r,l,h,w in e.get('l',[]): assert w<u[num(r,l,h)];u[num(r,l,h)]=w
        if j=='PMK':
            w=next((w for w in(4,3,2) if q*PQ[w]<=m['pmk']['nb']*PQ[2]),0)
            if not w: break
            b=UB+WIN+T1+8*q*PQ[w];k=[w]*8
        elif j=='SPs': b=m.get('state',PB)+WIN+kvb(q,u);k=None
        else: b=st+WIN+kvb(q,u);k=[u.count(w) for w in(4,3,2)]
        if b>m['M']: break
        o[n]=(b,k)
    return o
def steps(tab): return [z for _,e in tab for z in [('s',h) for g in e.get('s',[]) for h in g]+[('l',v) for v in e.get('l',[])]]
def fit(S,p,end,M):
    S=list(S);u=[4]*64;st=UB;T=[]
    for n in [p]+[n for n in range(128,end+1,128) if n>p]:
        e={}
        while S and st+WIN+kvb(n//128,u)>M:
            if n!=p and n<256: raise SystemExit('nothing can go down at 128 tokens: cap too small')
            k,v=S.pop(0)
            if k=='s': e.setdefault('s',[[]])[0].append(v);st-=FREE[v]
            else: e.setdefault('l',[]).append(list(v));u[num(*v[:3])]=v[3]
        if e: T.append([n,e])
    if T and not any('l' in e for _,e in T): raise SystemExit('no KV unit goes down: not a unit row of joint164.py')
    return T
nbp=lambda M:(M-UB-WIN-T1)//(8*PQ[2])      # PM-KVQ: blocks that fit with every layer at 2 bit
SP=os.environ.get('MK179_SPECS') or next(d for d in('/SSD/actquant_rloop/E-0191/specs','/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs') if os.path.isdir(d))
OUT='/SSD/actquant_rloop/E-0194/b';rd=lambda n:json.load(open(f'{SP}/{n}.json'))
HEAD=dict(j=dict(plan='U8',cmp='U8a',ub=UB,plan2='A2',cmp2='A2',pb=PB,mode='gen',kv2='signed',cvt='slope',driver='joint179'),p=dict(plan='U8',cmp='U8h',mode='gen',pb=6997856,ledger_state=UB,real=UB,kv2='signed',cvt='slope',driver='joint179p'),s=dict(plan='DB7',cmp='NONE',codec='nearest',mode='gen',pb=PB,kv2='signed',cvt='slope',driver='joint179s'),u=dict(plan='HX1017',cmp='HX1017_u2',uni=dict(b=8,kv=2,ef=0),mode='gen',pb=6997856,ledger_state=6997856,kv2='signed',cvt='slope',driver='joint179u'))      # kv2, cvt: words the old drivers ask for; no signed code is used
US=lambda b,ef=0:12582912*b//8+393216+25165824*ef      # uniform state, mk166u.py
def smoke():
    src=[x for i in range(8) for x in rd(f'bd64aR_{i:02d}')['rows']];src=[x for x in src if min(x['meta']['len1'],x['meta']['len2'])>=1100];L=sorted(src,key=lambda x:(len(x['prompt_ids']),x['rid']));seen=set();L=[x for x in L if not(x['group'] in seen or seen.add(x['group']))];L=[L[round(i*(len(L)-1)/14)] for i in range(15)];L=[L[7],L[7]]+L[:7]+L[8:];o={k:[] for k in 'jpsu'}
    for i,x in enumerate(L):
        p=len(x['prompt_ids']);n=1000 if i<2 else (600,700,800,900,1000)[i%5];q=(p+n)//128;m={k:v for k,v in x['meta'].items() if k not in('tab','by','price','res','gate','pmk')};a=p//128;b0=x['rid'].rsplit('_',1)[0]
        M=UB+WIN+kvb(max(a,1)+2,[4]*64)+5000;S=steps(x['meta']['tab'])
        if i==2: S=S[:next(z for z,s in enumerate(S) if s[0]=='l')+1]
        T=fit(S,p,p+n,M);assert T,(i,p)
        def row(k,j,M,**y): return dict(x,rid=f'{b0}_79{k}{i:02d}',n_end=n,meta=dict(m,label='smoke179',arm='s179'+k,j=j,M=M,last=p+n,**y))
        o['j'].append(row('j','Tab',M,plan='A2',res='A2F',gate=1,tab=T,by='old order, fit179'))
        nb=max(math.ceil(a*PQ[4]/PQ[2]),q-(i==2)*2);o['p'].append(row('p','PMK',UB+WIN+T1+8*nb*PQ[2],plan='U8',pmk=dict(fin=[2]*8,nb=nb)));o['s'].append(row('s','SPs',PB+WIN+kvb(q-(i==2)*2,[2]*64),plan='DB7',res='NONE',gate=1));o['u'].append(dict(row('u','SPs',US(8)+WIN+kvb(q-(i==2)*2,[2]*64),plan='uniform',x=1,state=US(8),res='NONE',gate=1),sched=[[1,['exact']]]))
    for k,R in o.items():
        put('s179'+k,dict(HEAD[k],mf=8,rows=R));print('s179'+k,len(R),'rows in 8 slots; prompts',[len(x['prompt_ids']) for x in R],'new tokens',[x['n_end'] for x in R],'; can hold',[max(walk(x,len(x['prompt_ids'])+x['n_end']))-len(x['prompt_ids']) for x in R],'; widths at the end',[(lambda w:w[max(w)][1])(walk(x,len(x['prompt_ids'])+x['n_end'])) for x in R][:6])
def static8():
    X=[x for i in range(8) for x in rd(f'bd64bR_{i:02d}')['rows']];assert len(X)==400 and len({(x['group'],x['rid'][-1]) for x in X})==400
    for a,s in(('N',0),('G',1)):
        for k in(0,1):
            R=[]
            for x in X:
                if x['rid'][-1]!=str(k+1): continue
                m={q:v for q,v in x['meta'].items() if q not in('tab','by','price','res','gate')};R.append(dict(x,rid=f"{x['group']}_79b{a}{k+1}",meta=dict(m,label='step179',plan='U8',arm='d79b'+a,j='SPs',kvw=2,state=UB,M=1<<40,len0=min(x['n_end'],(m['len1']+m['len2'])/2))))
            assert len(R)==200;put(f'q179b{a}{k}',dict(HEAD['p'],kvsign=s,mf=50,rows=R));print(f'q179b{a}{k}: 200 rows, KVSIGN {s}, seed {k+1}')
def put(n,d):
    f=f'{SP}/{n}.json';t=json.dumps(d)
    if os.path.exists(f) and open(f).read()!=t: sys.exit(f+' is on file with other content: not replaced')
    open(f,'w').write(t)
def check(spec,out):
    import numpy as np;D=json.load(open(spec));X=D['rows'];q=dict(np.load(out+'.j107.npz').items());z=np.load(out+'.w179.npz');G=[json.loads(l) for l in open(out)];t=f=0;assert int(z['kvsign'])==int(os.environ.get('KVSIGN') or D.get('kvsign',0));assert q['rids'].tolist()==[x['rid'] for x in X]==[a['rid'] for a in G]==z['rids'].tolist()
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);la=int(q['last'][r]);W=walk(x,p+x['n_end']);full=int(z['full'][r]);assert la in W or la==p,(x['rid'],'over the cap',la);assert len(G[r]['gen'])==la-p+1,(x['rid'],'tokens',len(G[r]['gen']),la-p)
        for n in range(p+1,la+1):
            b,k=W[n];assert q['ledger'][r,n]==b<=x['meta']['M'],(x['rid'],n,int(q['ledger'][r,n]),b);t+=1
            if k: assert q['pw'][r,n,:len(k)].tolist()==k,(x['rid'],n,q['pw'][r,n].tolist(),k)
        e=G[r]['stopped'] or len(G[r]['gen'])==x['n_end'];assert bool(full)==(not e) and (not full or full==la==max(W)),(x['rid'],'end',full,la,max(W),e);f+=bool(full)
    print(f'[mk179] {os.path.basename(out)}: bytes and widths = the formula at all {t} row-tokens, never over the cap; {f} of {len(X)} rows ended by full memory, each at the last token that fits: PASS')
def same(a,b,tell=False):
    import numpy as np;A,B=({x['rid']:x for x in map(json.loads,open(f))} for f in(a,b));p,q=(np.load(f+'.j107.npz') for f in(a,b));d=[r for r in A if A[r]['gen']!=B[r]['gen'] or A[r]['st']!=B[r]['st']];d+=[k for k in('ledger','pw','last','n2') if not np.array_equal(p[k],q[k])];assert set(A)==set(B) and not d,('the two runs differ',d[:6])
    L=list(A.values());u,v=L[0]['gen'],L[1]['gen'];n=next((i for i,(x,y) in enumerate(zip(u,v)) if x!=y),min(len(u),len(v)));print(f'[mk179] run twice: the same tokens, bytes and widths in all {len(A)} rows ({sum(len(x["gen"]) for x in L)} tokens): PASS. Told only: rows 0 and 1, one text in two slots of one batch, share their first {n} of {len(u)} tokens')
def sign(a,b):
    A,B=({x['rid']:x for x in map(json.loads,open(f))} for f in(a,b));P={x['rid']:len(x['prompt_ids']) for x in rd('s179j')['rows']};o=[]
    for r in A:
        if P[r]<128: u,v=A[r]['gen'],B[r]['gen'];k=min(128-P[r],len(u),len(v));o.append((next((i for i in range(k) if u[i]!=v[i]),k),k))
    assert o and max(x for x,_ in o)>=20,('KVSIGN changes the text where KV is exact',o);print(f'[mk179] KVSIGN 1 against 0, tokens in common while KV is exact, of those possible: {o}: PASS')
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w in('smoke','static8'): globals()[w]()
    elif w=='check': check(f'{SP}/{v[0]}.json',v[1] if len(v)>1 else f'{OUT}/{v[0]}.jsonl')
    elif w=='same': same(*v)
    elif w=='sign': sign(*v)
    else: sys.exit(__doc__)
