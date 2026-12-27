"""mk166.py (host or container; python3): step 166, static rivals on N16 = arm S of step 140 (kind SPs: all stored KV at signed 2 bit from the start), driver joint166.py; items, order, seeds, limits of bd40cS (= K, P, JK). The state's real bytes are charged: 6,998,368 (HX1017 + 512)
  SG   GGA + PW (2610.39931): widths DB7, its 8-write FP8 queue, nearest rounding, no constants, no RSR, no quad phase (= arm n-DB7 of E-0189)
  PG   PM-KVQ (2505.18610) as arm P of step 140 (kind PMK, 16 > 8 > 4 > 2, meta.pmk of bd40cP) on the state of SG: the rival of published parts only
  SA   our automatic plan A2, extra loss A2F while thinking, constants A2r2 while it is on, A2 after </think> (= the state of arm KAr of steps 153 / 156); `go c SB` writes bd66cSB: constants A2 throughout (= last stage of JKA)
  go [a|b|c ARM..]   a = N4, b = N8 (50 rows a part, 8 parts), c = N16; for c: bd66cSG_00..15, bd66cPG_00..15, bd66cSA_00..15 (25 rows a part), every ledger walked first; queues q66cSG0 (parts 00-07 = seed 1), q66cSG1 (08-15 = seed 2), q66cPG0, q66cPG1, q66cSA0, q66cSA1: 200 rows each in 25 slots, longest original first (refill166.py)
  smoke          s166pub: s166g + s166gr (ref166.py = E-0189's own driver), s166p (PMK, all halvings), s166own: s166a, s166z + s166r (rcmp78.py)      same pub | own    their verdict
  check SPEC..   ledger, 2-bit blocks against the formula at every token; charged bytes counted anew from the plan file; the extra loss against the row's own tokens
  split QUEUE    outputs of a queue under the names of its parts (mk162b.split), then check them
  end | grade ARM (cSG | cPG | cSA)      e35_d66ARM; results/pu_d66ARM_{math,zebra}.jsonl. Prints no score. N16: then score24.py d66ARM -> pu24_"""
import json,os,sys,glob
import mk140 as M
K,R,E=M.K,M.R,M.E;HERE=os.path.dirname(os.path.abspath(__file__));A=E[:-len('E-0194/b/')];TE=K.K7.TE;PH,PB=M.PB,6998368;assert PH==6997856
rd=lambda n:json.load(open(R+n+'.json'));fn=lambda n:E+(n[1:] if n[0]=='b' else n)+'.jsonl';FAR=1<<40
HD=dict(SG=dict(plan='DB7',cmp='NONE',codec='nearest'),PG=dict(plan='DB7',cmp='NONE',codec='nearest'),SA=dict(plan='A2',cmp='A2',cmp2r='A2r2',codec='comp'),SB=dict(plan='A2',cmp='A2',codec='comp'))
head=lambda a,mf:dict(HD[a],mode='gen',pb=PB,kv2='signed',cvt='slope',driver='joint166',mf=mf)
def sim(p,end): return {n:(K.blk(n),PB+M.WIN+M.B2*K.blk(n)) for n in range(p+1,end+1)}
def simx(x,end):
    """{cached tokens: (2-bit blocks, bytes, widths of the 8 layers or None)}"""
    p=len(x['prompt_ids']);j=x['meta']['j']
    if j=='SPs': return {n:(b,c,None) for n,(b,c) in sim(p,end).items()}
    if j=='LzO': return {n:(0,PB+M.WIN+K.B3*K.blk(n),None) for n in range(p+1,end+1)}
    F=K.simP(p,end,x['meta']['pmk']['fin'],x['meta']['pmk']['nb']);assert None not in F.values(),(x['rid'],'does not fit');return {n:(K.blk(n) if max(w)==2 else 0,c+PB-PH,w) for n,(w,c) in F.items()}
def planbytes(p):
    import torch,numpy as np;f=dict(DB7='E-0189/plans/DB7.pt',A2='E-0194/A2.pt')[p];z=torch.load(A+f,weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(z[k][0]) for k in sorted(z)]).astype(int);assert w.shape==(24,32) and set(w.ravel().tolist())<={2,3,4,6,8}
    c=int(sum(b*2048+256+(1024 if b==2 else 256) for b in w.ravel())+8*264*768+96);u,n=np.unique(w,return_counts=True);assert c==PB,(p,c);return f'{p}: {c} B, widths {dict(zip(u.tolist(),n.tolist()))}, {8*c/12582912:.3f} bit a value with the queue'
def put(n,d):
    t=json.dumps(d);f=R+n+'.json'
    if os.path.exists(f): assert open(f).read()==t,(f,'is on file with other content: not replaced')
    else: open(f,'w').write(t)
def go(c='c',*v):
    """class a (N4) | b (N8) | c (N16); then arms (none: SG PG, and SA for c)"""
    V=v or (('SG','PG','SA') if c=='c' else ('SG','PG'));n,L,mf=next((n,L,mf) for n,(k,L,mf) in M.CL.items() if k==c);[print(planbytes(HD[a]['plan'])) for a in V];NP=400//mf;key=lambda x:(x['group'],x['rid'][-1],x['seed'],x['prompt_ids'],x['n_end'],x['meta']['M'])
    for a in V:
        P=[];sl=[];SR,J=('P','PMK') if a=='PG' else ('S','SPs');assert len(glob.glob(R+f'bd40{c}{SR}_[0-9][0-9].json'))==NP
        for k in range(NP):
            d=rd(f'bd40{c}{SR}_{k:02d}')['rows'];O=[];assert len(d)==mf
            for o in(f'bd40{c}S',f'bd40{c}K',f'bd40{c}P',f'bd44{c}JK'): assert [key(x) for x in rd(f'{o}_{k:02d}')['rows']]==[key(x) for x in d],(o,k,'has other rows')
            for x in d:
                p=len(x['prompt_ids']);W=simx(x,p+x['n_end']);assert x['n_end']==L and x['meta']['bin']==n and x['meta']['j']==J and x['rid'][:-1]==x['group']+f'_40{c}'+SR and not x['hist'];t=x['meta']['M']-max(v[1] for v in W.values());assert t>=0,(x['rid'],t);sl.append(t)
                O.append(dict(x,rid=f"{x['group']}_66{c}{a}{x['rid'][-1]}",meta=dict(x['meta'],label='step166',plan=HD[a]['plan'],arm=f'd66{c}{a}',res='NONE' if a in('SG','PG') else 'A2F',gate=1)))
            put(f'bd66{c}{a}_{k:02d}',dict(head(a,mf),rows=O));P.append(O)
        assert sum(map(len,P))==400==len({x['rid'] for O in P for x in O})
        for i in(0,1):
            h=NP//2;Q=[dict(x,meta=dict(x['meta'],part=f'bd66{c}{a}_{k:02d}',len0=min(x['n_end'],(x['meta']['len1']+x['meta']['len2'])/2))) for k in range(h*i,h*i+h) for x in P[k]];assert {x['rid'][-1] for x in Q}=={str(i+1)};put(f'q66{c}{a}{i}',dict(head(a,mf),rows=Q))
        print(f'{n}: bd66{c}{a}_00..{NP-1:02d} ({mf} rows a part), q66{c}{a}0 q66{c}{a}1 (200 rows in {mf} slots): items, order, seeds, limits = S, K, P, JK; every text fits at every token to {L} new ones, at the fullest token {min(sl)} to {max(sl)} B left under the cap')
def smoke():
    B=rd('s149')['rows'];a,b,c=B[0],B[4],B[5]
    def g(i,x,j,n,sp): r=dict(x,rid=f'{i}_{j}',n_end=n,seed=166+i,meta=dict(x['meta'],arm='s166',j=j,M=FAR,last=len(x['prompt_ids'])+n));return r
    S=[g(0,a,'LzO',a['n_end'],0),g(1,b,'LzO',700,0),g(2,c,'LzO',1200,0),g(3,a,'SPs',a['n_end'],0),g(4,b,'SPs',700,0),g(5,c,'SPs',1200,0)];S[3]['meta']['M']=PB+M.WIN+M.B2*K.blk(len(a['prompt_ids'])+a['n_end'])
    w=lambda n,h,res,**k:put(n,dict(h,rows=[dict(x,meta=dict(x['meta'],res=res,gate=1),**k) for x in S]));w('s166g',head('SG',6),'NONE');w('s166gr',dict(plan='DB7'),'NONE',sched=[]);w('s166a',head('SA',6),'A2F');w('s166z',head('SB',6),'A2F');w('s166r',dict(plan='A2',cmp='A2'),'A2F')
    X=[]
    for i,(x,nb,n) in enumerate(((a,8,a['n_end']),(b,40,700),(c,16,1200))): X.append(dict(x,rid=f'{i}_PMK',n_end=n,seed=166+i,meta=dict(x['meta'],arm='s166',j='PMK',M=PB+M.WIN+M.T1+8*nb*K.PQ[2],last=len(x['prompt_ids'])+n,pmk=dict(fin=[2]*8,nb=nb),res='NONE',gate=1)));F=simx(X[-1],len(x['prompt_ids'])+n);assert max(v[1] for v in F.values())<=X[-1]['meta']['M'];print(X[-1]['rid'],'widths reached',sorted({v[2][0] for v in F.values()}))
    put('s166p',dict(head('PG',3),rows=X));print('s166g s166gr s166a s166z s166r: 6 rows each; </think> is given token',a['hist'].index(TE)+1,'of rows 0 and 3')
def lossck(n,d,G):
    import numpy as np;l=dict(np.load(fn(n)+'.loss.npz').items());c=t=0;assert l['rids'].tolist()==[x['rid'] for x in d['rows']] and (l['want']==l['acc']).all()
    for r,x in enumerate(d['rows']):
        g=G[x['rid']];y=g.index(TE)+1 if TE in g[:-1] else -1;on=(y if y>0 else len(g))-1;assert int(l['off'][r])==y and l['want'][:,r].tolist()==[on,on] and str(l['res'][r])=='A2F',(x['rid'],int(l['off'][r]),y,l['want'][:,r].tolist(),on);c+=y>0;t+=on
    print(f'   extra loss and its constants on in all {t} writes before the row\'s own </think>, off from its write on in {c} of {len(d["rows"])} rows PASS')
def check(q,d,G=None):
    assert d['pb']==PB;w=u=0
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);assert q['rids'][r]==x['rid'] and q['plen'][r]==p and q['M'][r]==x['meta']['M'] and int(q['state'][r])==p;st=x['meta']['j']=='SPs';F=simx(x,la)
        for n,(b,c,h) in F.items(): assert q['ledger'][r,n]==c<=x['meta']['M'] and q['n2'][r,n]==b and (h is None or q['pw'][r,n].tolist()==h),(x['rid'],n,int(q['ledger'][r,n]),c,h)
        w+=len(F);u+=st
        if G is not None: assert la==p+len(G[x['rid']])-1,(x['rid'],'last token',la,p+len(G[x['rid']])-1)
    print(f'   bytes, 2-bit blocks and layer widths = the formula at every one of {w} tokens, never over the limit; {u} of {len(d["rows"])} rows all KV 2 bit from the start PASS')
def checks(*v):
    import numpy as np;bad=0
    for n in v:
        try:
            d=rd(n);print(n,planbytes(d['plan']));G={r['rid']:list(r['gen']) for r in map(json.loads,open(fn(n)))};assert set(G)=={x['rid'] for x in d['rows']};check(dict(np.load(fn(n)+'.j107.npz').items()),d,G);d['codec']=='comp' and lossck(n,d,G)
            assert (d['codec']=='comp')==os.path.exists(fn(n)+'.loss.npz')
        except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
    sys.exit(bad)
def same(w):
    bad=0;L=dict(pub=('s166g','s166gr'),own=('s166z','s166r','s166a'))[w];G={n:[json.loads(l) for l in open(fn(n))] for n in L};n,o=L[:2];t=dict(pub='codec nearest = the driver of E-0189 (KV 3 bit)',own='codec comp with constants A2 = rcmp78.py (KV 3 bit)')[w]
    def say(w,ok):
        nonlocal bad
        bad+=not ok;print(w,'PASS' if ok else 'FAIL')
    for r in range(3): a,b=G[n][r],G[o][r];say(f"{n} row {a['rid']}: {t}: {len(a['gen'])} / {len(b['gen'])} tokens, {len(a['st'])} step records",a['gen']==b['gen'] and a['st']==b['st'] and len(a['st'])==len(a['gen'])-1>100)
    say('KV 2 bit acts: the given text is read differently in rows 0 and 3',G[n][0]['st']!=G[n][3]['st'])
    if w=='own': say("constants A2r2 act: step records differ from A2's in rows 0 and 3",all(G['s166a'][r]['st']!=G[n][r]['st'] for r in(0,3)))
    sys.exit(bool(bad))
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
    for x,y in(("f'bd40{a}_","f'bd66{a}_"),("N='d40'+a","N='d66'+a"),('mk140.py end','mk166.py end'),('run140.sh','run166.sh')): assert s.count(x)==1,x;s=s.replace(x,y)
    M.check=lambda q,d:check(q,d);sys.argv=['grade140.py',a];sys.modules['mk140']=M;exec(compile(s,'grade140.py for step 166','exec'),dict(__name__='__main__',__file__=os.path.join(HERE,'grade140.py')))
def split(n): import mk162b;mk162b.split(n)
if __name__=='__main__':
    w,*v=sys.argv[1:];assert w not in('end','grade') or v[0][0] in 'abc' and v[0][1:] in HD,v
    dict(go=go,smoke=smoke,check=checks,same=same,end=end,grade=grade,split=split)[w](*v)
