"""mk409.py [write] (host: bash alloc368.sh mk409.py [write]): step 409, KOR-BENCH LOGIC UNDER THE ENGINE NOW IN USE (user 01-01 18:03: the task set is maths, puzzles, KOR logic; the recent steps left KOR out). The rows on file (steps 306, 310) read the prompt on coded KV and rounded the prompt's state every 128 tokens, and the method itself (Og) was never run there
 q179kp{4,6,8}ARM = .50 from kl, q179kq{4,6,8}ARM = .60 from km: same 208 items (67 / 32 / 109), caps, target lengths; TWO draws an item in one spec (seed on file, and + 5,000,000), 60 slots in every arm
 Og  the method: X's table with the plain state code (mk376) and the heads in GGA+PW's order (mk384.follow)
 N A H I  PM-KVQ on a plain 8-bit state and on GGA+PW mean 4 / 5 / 6 bit; T F E W = the same with the public integer program's widths, wherever it has a solution (mk368.form)
 Oz  nothing lowered (one head to 2 bit at Og's first step), above the cap; one spec a class (kp), serves both caps
FROZEN 2027-01-01 18:1x before any output. Right = KOR's own grader AND the text ended; item bootstrap, an item's two draws together
 LEAD at a cap: Og above all four rivals, each lower end above 0 at 98.75 %. Beside: ended, right among texts both end, by class, texts cut by full memory
 ROOM FOR A SCORE at a cap: Oz - Og >= 3 above 0 (95 %) = room; upper end < 3 = none; else open
 With maths and puzzles: the three tasks are told side by side, and pooled with equal weight a task
Forecast (lead): .50 Og 54, N 48, A 48, H 51, I 50, Oz 57: no lead over H, I; .60 Og 57, Oz 57, level with H"""
import sys,json,os,copy,hashlib
AV,sys.argv=sys.argv,sys.argv[:1]
import numpy as np,mkw322 as W,mk179 as K9,verify179 as V,mk391c as B,mk368 as Z,room368 as R,ledger368 as L,alloc368 as A
SP=K9.SP+'/';big=1<<28;MID=[['V178w6','U6o'],['V178w4','U4o'],['V178w3','U3o'],['V178w2','U2o']]
src=open('mk384.py').read();ns=dict(np=np,K9=K9,W=W,O=W.gga_queue(),by=lambda v:sum(K9.c(int(x)) for x in v));exec(src[src.index('def follow('):src.index("for c in('r50'")],ns)
sens='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/sens368b.jsonl';f=A.orig();S=A.load(sens);al=dict(by='allocate_memory_budget c8a2bff',sens='sens368b.jsonl',sha=hashlib.sha256(open(sens,'rb').read()).hexdigest()[:16],pair='paper')
H=json.load(open(SP+'q179u50Og0.json'));assert H['driver']=='joint371' and H['mid']==MID and H['cmp']=='U8o';SHA=set()
def two(D,n,g):
    """both draws of every row, new names"""
    Q=[]
    for k in(0,1):
        for x in D['rows']:
            y=copy.deepcopy(x);assert x['rid'].startswith(x['group']+'_');y['rid']=f"{x['group']}{'' if k==0 else 'b'}_79{n}";y['seed']+=5000000*k;y['meta'].update(arm='d79'+n,label='step409',draw=k);g(y);Q.append(y)
    assert len({y['rid'] for y in Q})==len(Q);return Q
def put(n,D,Q):
    print(n,len(Q),'rows, driver',D['driver'])
    if 'write' in AV: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=Q),open(f'{SP}q179{n}.json','x'))
for c,old in(('kp','kl'),('kq','km')):
    for t in '468':
        D=json.load(open(f'{SP}q179{old}{t}X.json'));assert D['driver']=='joint187' and {k for k in D}=={k for k in H};D.update({k:H[k] for k in('driver','mid','cmp')});assert all(D[k]==H[k] for k in D if k!='rows'),t;memo={};wall={}
        def og(y):
            m=y['meta'];p,l=len(y['prompt_ids']),y['n_end'];q=(json.dumps(m['tab']),p,m['M'])
            if q not in memo:
                T,d=ns['follow'](m['tab']);a,w=(V.walk(u,p,p+l,m['M'],False,False) for u in(m['tab'],T));assert max(w)==max(a) and all(w[n][0]<=a[n][0]<=m['M'] and w[n][2]==a[n][2] for n in a);memo[q]=T,w[max(w)];wall[p]=max(w)-p
            m.update(tab=memo[q][0],by="step 409: X's KV cuts and state bytes, heads in GGA+PW's own order, plain code")
        Q=two(D,f'{c}{t}Og',og);put(f'{c}{t}Og',D,Q);print('   reach',min(wall.values()),max(wall.values()),'of',Q[0]['n_end'],'KV units at 2, 3, 4 bit at the end',sorted({str(v[1][2]) for v in memo.values()}))
        if 'write' in AV: json.dump({str(p):v for p,v in wall.items()},open(f'wall409_{c}{t}.json','x'))
        if c=='kp':
            zm={}
            def oz(y):
                og(y);m=y['meta'];p,l=len(y['prompt_ids']),y['n_end']
                if p not in zm:
                    h0=next(h for n,e in m['tab'] for w,g in e.get('m',[]) if w==2 for h in g);n0=next(n for n,e in m['tab'] if 'm' in e);u=B.J(B.S.table([(n0,'s',h0,2)],'Q'));w=V.walk(u,p,p+l,big,False,False);e=max(w);assert e>=p+l-128 and w[e][2]==[64,0,0];zm[p]=u
                m.update(tab=zm[p],M=big,by='step 409: nothing lowered, above the cap')
            put(f'{c}{t}Oz',D,two(D,f'{c}{t}Oz',oz))
        for a in 'NAHI':
            D=json.load(open(f'{SP}q179{old}{t}{a}.json'));z={}
            for x in D['rows']: b,q=R.room(x,R.ST[a])[:2];z.setdefault((b,q),None)
            for k in z: z[k]=A.solve(S,*k,f)
            ok={v is not None for v in z.values()};assert len(ok)==1,(old,t,a,'mixed');ok=ok.pop();n=f'{c}{t}{Z.NEW[a] if ok else a}'
            def rv(y):
                assert y['meta']['pmk']['fin']==[2]*8
                if ok:
                    b,q=R.room(y,R.ST[a])[:2];F=z[b,q][0];m=y['meta'];p=len(y['prompt_ids']);arm=m['arm'];Z.form(y,a,F,q,None,**al);m.update(label='step409',arm=arm);full=R.ST[a]+L.WIN+L.T1+q*sum(L.PQ[w] for w in F);assert full<=m['M']
                m=y['meta'];p=len(y['prompt_ids']);k=(p,m['M'],json.dumps(m['pmk']))
                if k not in wm: w=L.walk(y,p+y['n_end']);assert max(v for v,_ in w.values())<=m['M'];wm[k]=max(w)-p
                rch.add(wm[k])
            rch=set();wm={};Q=two(D,n,rv);put(n,D,Q);print('   ',a,'program' if ok else 'no solution, all at 2 bit',sorted({str(y['meta']['pmk']['fin']) for y in Q}),'reach',min(rch),max(rch))
