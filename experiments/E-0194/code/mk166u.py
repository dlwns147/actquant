"""mk166u.py = mk166.py (commands go, smoke, check, split, end, grade as there) for the static cell of 2611.38968, driver joint166u.py: one state width and one KV width for the whole text
  an arm is named by its widths: U<state 8 6 4 3 2>[k<KV 3 4>][e] (no k: KV 2 bit; e: with error feedback): U8, U6, U2k3. Its specs are written on request (go), refused when a text would not fit. Smoke, over the cap: U8k4, U8k4e (the paper's lossless cell)
  go a|b|c [ARM..]   from bd40<c>S. Bytes by the paper's count + 16-bit scales and zero points: |S| b / 8 + 393,216 for the state, 4,608 a cached token for KV; no exact window, no queue"""
import json,os,sys,glob
import mk140 as M
K,R,E=M.K,M.R,M.E;HERE=os.path.dirname(os.path.abspath(__file__));A=E[:-len('E-0194/b/')];TE=K.K7.TE;PH,PB=M.PB,6998368;assert PH==6997856
rd=lambda n:json.load(open(R+n+'.json'));fn=lambda n:E+(n[1:] if n[0]=='b' else n)+'.jsonl';FAR=1<<40
HD={f'U{b}'+(f'k{v}' if v>2 else '')+'e'*e:dict(plan='HX1017',cmp='HX1017_u2',uni=dict(b=b,kv=v,ef=e)) for b in(8,6,4,3,2) for v in(2,3,4) for e in(0,1)};UK=lambda a:64*(32*HD[a]['uni']['kv']+8);US=lambda a:12582912*HD[a]['uni']['b']//8+393216+25165824*HD[a]['uni']['ef']
head=lambda a,mf:dict(HD[a],mode='gen',pb=PH,ledger_state=PH,kv2='signed',cvt='slope',driver='joint166u',mf=mf)
def sim(p,end): return {n:(K.blk(n),PB+M.WIN+M.B2*K.blk(n)) for n in range(p+1,end+1)}
def simx(x,end,a): p=len(x['prompt_ids']);return {n:(K.blk(n),US(a)+UK(a)*n,None) for n in range(p+1,end+1)}
def put(n,d):
    t=json.dumps(d);f=R+n+'.json'
    if os.path.exists(f): assert open(f).read()==t,(f,'is on file with other content: not replaced')
    else: open(f,'w').write(t)
def go(c='c',*v):
    """class a (N4) | b (N8) | c (N16); then arms (none: U8)"""
    V=v or ('U8',);n,L,mf=next((n,L,mf) for n,(k,L,mf) in M.CL.items() if k==c);[print(a,US(a),'B of state,',UK(a),'B a cached token') for a in V];NP=400//mf;key=lambda x:(x['group'],x['rid'][-1],x['seed'],x['prompt_ids'],x['n_end'],x['meta']['M'])
    for a in V:
        P=[];sl=[];SR,J='S','SPs';assert len(glob.glob(R+f'bd40{c}{SR}_[0-9][0-9].json'))==NP
        for k in range(NP):
            d=rd(f'bd40{c}{SR}_{k:02d}')['rows'];O=[];assert len(d)==mf
            for o in(f'bd40{c}S',f'bd40{c}K',f'bd40{c}P',f'bd44{c}JK'): assert [key(x) for x in rd(f'{o}_{k:02d}')['rows']]==[key(x) for x in d],(o,k,'has other rows')
            for x in d:
                p=len(x['prompt_ids']);W=simx(x,p+x['n_end'],a);assert x['n_end']==L and x['meta']['bin']==n and x['meta']['j']==J and x['rid'][:-1]==x['group']+f'_40{c}'+SR and not x['hist'];t=x['meta']['M']-max(v[1] for v in W.values());assert t>=0,(x['rid'],t);sl.append(t)
                O.append(dict(x,sched=[[1,['exact']]],rid=f"{x['group']}_66{c}{a}{x['rid'][-1]}",meta=dict(x['meta'],label='step166',x=1,arm=f'd66{c}{a}',res='NONE',gate=1)))
            put(f'bd66{c}{a}_{k:02d}',dict(head(a,mf),rows=O));P.append(O)
        assert sum(map(len,P))==400==len({x['rid'] for O in P for x in O})
        for i in(0,1):
            h=NP//2;Q=[dict(x,meta=dict(x['meta'],part=f'bd66{c}{a}_{k:02d}',len0=min(x['n_end'],(x['meta']['len1']+x['meta']['len2'])/2))) for k in range(h*i,h*i+h) for x in P[k]];assert {x['rid'][-1] for x in Q}=={str(i+1)};put(f'q66{c}{a}{i}',dict(head(a,mf),rows=Q))
        print(f'{n}: bd66{c}{a}_00..{NP-1:02d} ({mf} rows a part), q66{c}{a}0 q66{c}{a}1 (200 rows in {mf} slots): items, order, seeds, limits = S, K, P, JK; every text fits at every token to {L} new ones, at the fullest token {min(sl)} to {max(sl)} B left under the cap')
def smoke():
    B=rd('s149')['rows'];a,b,c=B[0],B[4],B[5]
    for n,h,l in(('s166v8','U8','U8'),('s166v4','U4','U4'),('s166vk','U8k4','UK'),('s166ve','U8k4e','UE')):
        X=[dict(x,rid=f'{i}_{l}',n_end=e,seed=166+i,sched=[[1,['exact']]],meta=dict(x['meta'],arm='s166',j='SPs',x=1,M=US(h)+UK(h)*(len(x['prompt_ids'])+e),last=len(x['prompt_ids'])+e,res='NONE',gate=1)) for i,(x,e) in enumerate(((a,a['n_end']),(b,1500),(c,1500)))];put(n,dict(head(h,3),rows=X))
def check(q,d,G=None):
    a=next(k for k in HD if HD[k]['uni']==d['uni']);w=u=0
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);assert q['rids'][r]==x['rid'] and q['plen'][r]==p and q['M'][r]==x['meta']['M'] and int(q['state'][r])==p;st=x['meta']['j']=='SPs';F=simx(x,la,a)
        for n,(b,c,h) in F.items(): assert q['ledger'][r,n]==c<=x['meta']['M'] and q['n2'][r,n]==b and (h is None or q['pw'][r,n].tolist()==h),(x['rid'],n,int(q['ledger'][r,n]),c,h)
        w+=len(F);u+=st
        if G is not None: assert la==p+len(G[x['rid']])-1,(x['rid'],'last token',la,p+len(G[x['rid']])-1)
    print(f'   bytes, 2-bit blocks and layer widths = the formula at every one of {w} tokens, never over the limit; {u} of {len(d["rows"])} rows all KV 2 bit from the start PASS')
def checks(*v):
    import numpy as np;bad=0
    for n in v:
        try:
            d=rd(n);print(n,d['uni']);G={r['rid']:list(r['gen']) for r in map(json.loads,open(fn(n)))};assert set(G)=={x['rid'] for x in d['rows']};check(dict(np.load(fn(n)+'.j107.npz').items()),d,G);0
        except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
    sys.exit(bad)
def show(*v):
    from transformers import AutoTokenizer as T;t=T.from_pretrained(os.environ.get('TOK166','/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'))
    for n in v:
        for r in map(json.loads,open(fn(n))): g=list(r['gen']);print(f"[text] {n} {r['rid']}: {len(g)} tokens, ended {r['stopped']}, </think> {TE in g}, different tokens in the last 200: {len(set(g[-200:]))}\n   first: {t.decode(g[:60])!r}\n   last: {t.decode(g[-90:])!r}")
def end(a):
    o=[];N=0
    for f in sorted(glob.glob(R+f'bd66{a}_[0-9][0-9].json')):
        n=os.path.basename(f)[:-5];d=json.load(open(f));open(fn(n)+'.info.json');S={x['rid']:x for x in d['rows']};Z={r['rid']:r for r in K.K7.slim(fn(n))};assert set(Z)==set(S)
        for g,x in S.items():
            h=list(Z[g]['gen']);N+=1;assert Z[g]['stopped'] or len(h)==x['n_end']
            if not Z[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    assert N==400;print(a,len(o),'of',N,'ended inside the thinking');o and put(f'e35_d66{a}',dict(head(a[1:],len(o)),rows=o))
def grade(a):
    s=open(os.path.join(HERE,'grade140.py')).read()
    for x,y in(("f'bd40{a}_","f'bd66{a}_"),("N='d40'+a","N='d66'+a"),('mk140.py end','mk166u.py end'),('run140.sh','run166u.sh')): assert s.count(x)==1,x;s=s.replace(x,y)
    M.check=lambda q,d:check(q,d);sys.argv=['grade140.py',a];sys.modules['mk140']=M;exec(compile(s,'grade140.py for step 166','exec'),dict(__name__='__main__',__file__=os.path.join(HERE,'grade140.py')))
def split(n): import mk162b;mk162b.split(n)
if __name__=='__main__':
    w,*v=sys.argv[1:];assert w not in('end','grade') or v[0][0] in 'abc' and v[0][1:] in HD,v
    dict(go=go,smoke=smoke,check=checks,end=end,grade=grade,split=split,show=show)[w](*v)
