"""mk159.py (go: numpy + scipy; the rest host or container): step 159, tables per item for joint159.py on N8 (items, seeds, order, parts, caps of bd44bJK_00..07). Prices, plans, ledgers: price159, solve158, forks158, mk158 (imported, not edited)
  go [--price F] [--out DIR] [--tl S] [--jobs N]   (go159.sh runs it) price158.npz -> tab159.json (plans) -> specs bd59bG_00..07 (GRAD = exact plan), bd59bL_00..07 (JLg), bd59bT_00 (JK by table, the batch of bd44bJK_00: optional check at full length)
      PLANS. Prompts with the same finished blocks at their end and at the limit (and so the same cap and the same bytes to free at every token) share one integer program, solved at their median length; the shortest and the longest length are solved too, only to tell what sharing costs.
      HALVES. bd59b{G,L}_NNa, _NNb = every second row of part NN (25 rows, order kept): same tables, seeds, caps and arena length a row; for cards shared with another job. A row's TEXT DEPENDS ON THE NUMBER OF ROWS in the batch (steps 85, 119: last digits of BF16; another draw of the same rate, no bias), so both arms
             of an item must run in the same split, and a text from a half parts from JK's (batches of 50) before any lowering. split() takes a part whole if both arms ran it whole, else in halves if both arms ran both; once chosen it is kept in results/split_d59b.jsonl and an item counts once
      A table runs to prompt + 12,288 whatever the answer does. Plans on file for the same prices are used again (the solver stops by the clock, so a second run could differ); other prices or other specs on file: refused
  smoke     s159 (joint159.py) and s159o (joint144.py, every row HjK): 10 rows of own writing, limit 2,048, tight caps, synthetic prices; c159: CPU test, 4 rows
  check SPEC..   at every token bytes and widths = mk158.walk of the table, never over the cap; every head down at its token and no other; real parts: tokens against JK as it ran up to the first lowering (told)
  same      s159 against s159o: JK by table = JK of joint144.py bit for bit; GRAD, JLg = JK up to their first event
  end bG|bL    texts that ended inside the thinking -> e35_d59ARM        grade bG|bL   container, CPU: grade140.py's grading -> results/pu_d59ARM_{math,zebra}.jsonl. Prints no score
18 heads of width 8 in HX1017 free nothing and are in no group: in GRAD and JLg they stay in store 1 (8 bit there too, same law; JK moves them along)"""
import json,os,sys,glob,hashlib
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk158 as M8
Z=M8.Z;M,K,R,E,rd,UB,WIN,blk=Z.M,Z.K,Z.R,Z.E,Z.rd,M8.UB,M8.WIN,M8.blk;H=12288;NM=dict(T='JK by table',G='GRAD',L='JLg');sha=lambda b:hashlib.sha256(b).hexdigest()[:16]
def key(p,h,m): return blk(p),blk(p+h),m
def plan(a):
    """one integer program -> exact plan, gradual state last, costs"""
    f,p,h,m,tl,c0=a;import numpy as np,solve158 as S;PR=S.PR
    P=S.synthetic(0) if f is None else PR.prices(np.load(f));c=S.Case(PR.Price(P,p,PR.surv('N8',h,H)),p,h,m);x,i=S.exact(c,tl);o=dict(G=x,L=S.queue(c,S.ranked([4,3,'g'],np.argsort(c.cs[:,0]/c.B))),JK=S.queue(c,S.ranked([4,'all',3])),JL=S.queue(c,S.ranked([4,3,'all'])),greedy=S.greedy(c))
    return dict(p=p,h=h,m=m,x={k:[[int(v) for v in u] for u in o[k]] for k in('G','L')},cost={k:float(c.cost(v)) for k,v in o.items()},gap=float(i['gap']),sec=float(i['seconds']),rev=[(a,n,int(u),int(v)) for a,n,u,v in c.reversals(x)])
def tables(f,q,p,h,m):
    """plan q of the prompt's class at prompt p, all bytes by two ledgers -> {arm: table}, cost of plan G at p"""
    import numpy as np,solve158 as S;PR=S.PR
    P=S.synthetic(0) if f is None else PR.prices(np.load(f));c=S.Case(PR.Price(P,p,PR.surv('N8',h,H)),p,h,m);U=S.F.units();X={k:tuple(np.array(u) for u in q['x'][k]) for k in('G','L')};return {k:S.F.to158(S.verify(c,x,U,M8),p,p+h) for k,x in X.items()},float(c.cost(X['G']))
def job(a): return tables(*a)
def jkt(p,h,m): return M8.js(M8.copy('JK',p,p+h,m))
def new(x,a,tab,**k): n=x['rid'][-1];return dict(x,rid=f"{x['group']}_59b{a}{n}",meta=dict(x['meta'],label='step159',arm=f'd59b{a}',j='Tab',tab=tab,**k))
def go(f,out,tl,jobs):
    import statistics,multiprocessing as mp,numpy as np
    b=open(f,'rb').read();z=np.load(f);assert all(np.isfinite(z[k]).all() for k in('pool','kv','ages','t','bytes','iso')),'prices are not finite';h=sha(b);TF=os.path.join(out,'tab159.json');D={os.path.basename(g)[-7:-5]:json.load(open(g)) for g in sorted(glob.glob(R+'bd44bJK_[0-9][0-9].json'))};assert len(D)==8
    G={}
    for d in D.values():
        for x in d['rows']: p=len(x['prompt_ids']);m=x['meta']['M'];assert m==M.cap(p,H) and x['n_end']==H and not x['hist'] and Z.kd(x)=='HjK' and x['rid'][:-1]==x['group']+'_44bJK';G.setdefault(key(p,H,m),set()).add(p)
    pool=mp.get_context('fork').Pool(jobs)
    if os.path.exists(TF): T=json.load(open(TF));assert T['price']==h,('plans on file are of other prices',TF,T['price'],h);print('plans on file are used again',TF)
    else:
        J=[];
        for k,v in sorted(G.items()): v=sorted(v);J+=[(k,q) for q in dict.fromkeys((statistics.median_low(v),v[0],v[-1]))]
        A=pool.map(plan,[(f,p,H,k[2],tl,None) for k,p in J],1);T=dict(price=h,file=f,tl=tl,plans=[]);S={}
        for (k,p),a in zip(J,A): S.setdefault(k,[]).append(a)
        T['plans']=[dict(key=list(k),main=v[0],ends=[dict(p=e['p'],cost=e['cost']['G']) for e in v[1:]]) for k,v in S.items()];json.dump(T,open(TF+'.new','w'));os.replace(TF+'.new',TF)
    Q={tuple(q['key']):q for q in T['plans']};assert set(Q)==set(G);W=[(k,p) for k,v in sorted(G.items()) for p in sorted(v)];O=dict(zip([p for _,p in W],pool.map(job,[(f,Q[k]['main'],p,H,k[2]) for k,p in W],2)));pool.close();names=[g['name'] for g in json.load(open(os.path.join(HERE,'forks158.json')))['groups']]
    for k,q in sorted(Q.items()):
        a=q['main'];e=a['cost']['G'];t,_=O[a['p']];ev=lambda t:{n:sum(map(len,e['s'])) for n,e in t if 's' in e};first=lambda t:t[0][0];jt=jkt(a['p'],H,k[2]);own=[round(100*(O[y['p']][1]/y['cost']-1),3) for y in q['ends']]
        print(f"blocks {k[0]} -> {k[1]}, cap {k[2]}, {len(G[k])} prompt lengths {min(G[k])} to {max(G[k])}, solved at {a['p']}: cost {e:.4g} nats a text, gap {a['gap']:.0e}, {a['sec']:.0f} s; over it, %: "+' '.join(f"{n} {100*(v/e-1):.1f}" for n,v in a['cost'].items() if n!='G')+f"; the shared plan over the own plan of the shortest / longest, %: {own}\n   first event GRAD {first(t['G'])} JLg {first(t['L'])} JK {first(jt)}; state heads down GRAD {ev(t['G'])}\n   JLg {ev(t['L'])} JK {ev(jt)}; GRAD groups before a later 4>3 cut {sum(r[2]>0 for r in a['rev'])}, 3>2 cut {sum(r[3]>0 for r in a['rev'])}: {', '.join(names[r[0]]+' @ '+str(r[1]) for r in sorted(a['rev'],key=lambda r:r[1]))}")
    head=Z.head()
    for a in 'GLT':
        N=[]
        for n,d in D.items():
            if a=='T' and n!='00': continue
            rows=[]
            for x in d['rows']:
                p=len(x['prompt_ids']);m=x['meta']['M'];t=jkt(p,H,m) if a=='T' else O[p][0][a];F=M8.walk(dict((n_,e) for n_,e in t),p,p+H);assert len(F)==H and max(v[1] for v in F.values())<=m,(x['rid'],'over the cap');rows.append(new(x,a,t))
            top=lambda q:(lambda e:(-(-128*blk(e)//1024),-(-e//1024)))(max(len(x['prompt_ids'])+x['n_end'] for x in q)+1);H2=[('a',rows[::2]),('b',rows[1::2])] if a!='T' else [];assert all(len(q)==25 and top(q)==top(rows) for _,q in H2),('a half has shorter arenas',n)
            for t,q in [('',rows)]+H2: g=os.path.join(out,f'bd59b{a}_{n}{t}.json');s=json.dumps(dict(head,rows=q));assert not os.path.exists(g) or open(g).read()==s,(g,'is on file with other content');open(g,'w').write(s)
            N.append(len(rows))
        print(f'bd59b{a}_00..{len(N)-1:02d} ({NM[a]}) rows',N,'; every table to the limit, never over the cap at any token, two ledgers equal'+('; halves a, b of every part: 25 rows, arenas as long as the whole part\'s' if a!='T' else ''))
def smoke():
    J=[x for i in range(8) for x in rd(f'bd44bJK_{i:02d}')['rows']];L={}
    for t in('math','zebra'):
        for l in open(E+f'results/pu_d44bJK_{t}.jsonl'): y=json.loads(l);L[y['id']]=(y['n_gen'],t)
    i=lambda x:x['group']+'#'+x['rid'][-1];S=sorted(J,key=lambda x:L[i(x)][0]);A=S[0];O=S[1];g=lambda t:next(x for x in S if L[i(x)]>(4000,'') and L[i(x)][1]==t);B,C=g('zebra'),g('math');h=2048;cap=lambda p,h:max(M.cap(p,h),UB+WIN+(blk(p)+2)*M8.HB[4]+1000);X=[];V=[]
    for a,x in [('T',A),('T',B),('T',C),('G',A),('G',B),('G',C),('L',A),('L',B),('L',C),('T',O)]:
        l=900 if x is O else h;p=len(x['prompt_ids']);m=cap(p,l);t=jkt(p,l,m) if a=='T' else tables(None,PL.setdefault((p,m),None) or PL.update({(p,m):plan((None,p,l,m,60,None))}) or PL[p,m],p,l,m)[0][a];y=dict(x,rid=f'{len(X)}_{a}_{x["group"]}',n_end=l);me=dict(x['meta'],M=m,last=p+l,label='smoke159')
        X.append(dict(y,meta=dict(me,arm='s'+a,j='Tab',tab=t)));V.append(dict(y,meta=dict(me,arm='sJK',j='HjK')));F=M8.walk(dict((n,e) for n,e in t),p,p+l);assert max(v[1] for v in F.values())<=m
        print(X[-1]['rid'],'prompt',p,'limit',l,'cap',m,'JK wrote',L[i(x)][0],'| state heads down',{n:sum(map(len,e['s'])) for n,e in t if 's' in e},'| first KV cut',next((n for n,e in t if 'k' in e),None),'| blocks 4 / 3 / 2 at the limit',F[p+l][0])
    w=lambda n,r:(json.dump(dict(Z.head(),rows=r),open(R+n+'.json','w')),print(n,len(r),'rows'));w('s159',X);w('s159o',V);c=[X[0],V[0],X[3],X[6]];w('c159',[dict(x,n_end=n) for x,n in zip(c,(2048,2048,2048,1300))])
PL={}
def check(n):
    import numpy as np;d=rd(n);f=E+(n[1:] if n[0]=='b' else n)+'.jsonl';q=np.load(f+'.j107.npz');q={k:q[k] for k in('ledger','pw','n2','last','M','plen','rids')};s=np.load(f+'.s158.npz');ct=s['ct'];t=hd=ev=0;assert s['bits'][:,1].ravel().tolist()==M8.W2 and q['rids'].tolist()==[x['rid'] for x in d['rows']]
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);m=x['meta']['M'];assert q['plen'][r]==p and q['M'][r]==m and p<la<=p+x['n_end'],(x['rid'],p,la)
        if x['meta']['j']!='Tab': continue
        T=M8.table(x);F=M8.walk(T,p,la);v=[F[k] for k in range(p+1,la+1)];c=slice(p+1,la+1);b=np.array([a[1] for a in v]);w=np.array([a[0] for a in v]);assert (q['ledger'][r,c]==b).all() and b.max()<=m,(x['rid'],'bytes are not the formula at some token, or over the cap');assert (q['pw'][r,c,:3]==w).all() and not q['pw'][r,c,3:].any() and (q['n2'][r,c]==w[:,2]).all(),(x['rid'],'block widths')
        z=np.full(768,-1);[z.__setitem__(g,k) for k,e in T.items() if k<=la for g in e.get('s',[])];assert (ct[r].ravel()==z).all(),(x['rid'],'a head did not go down at its token',np.nonzero(ct[r].ravel()!=z)[0][:5].tolist());hd+=int((z>=0).sum());ev+=sum(k<=la for k in T);t+=len(v)
    assert t;print(n,f'bytes and block widths = the table at all {t} row-tokens, never over the cap; {hd} state heads down at their token and no other; {ev} table entries done PASS')
def told(n):
    """tokens of a part against JK's of the same items up to the first lowering of either: the same on one card kind"""
    import numpy as np;o=E+'d44bJK_'+n.split('_')[1][:2]+'.jsonl'
    if not os.path.exists(o+'.info.json'): return
    A={r['rid']:r['gen'] for r in K.K7.slim(E+n[1:]+'.jsonl')};B={r['rid']:r['gen'] for r in K.K7.slim(o)};k=w=0;X=rd(n)['rows']
    for x in X: a,b=list(A[x['rid']]),list(B[f"{x['group']}_44bJK{x['rid'][-1]}"]);p=len(x['prompt_ids']);y=min(min(M8.table(x)),first(p,x['meta']['M']))-p;k+=a[:y]==b[:y];w+=a==b
    print(f"   tokens before the first lowering the same as JK's in {k} of {len(X)} texts, the whole text in {w}; cards {[json.load(open(f+'.info.json')).get('gpu') for f in(E+n[1:]+'.jsonl',o)]}"+('; a half: another batch size than JK, so other texts are expected' if n[-1] in 'ab' else ''))
def first(p,m,h=H): return next((n for n in M8.tokens(p,p+h) if UB+WIN+blk(n)*M8.HB[4]>m),1<<30)      # JK's first lowering
def same():
    import numpy as np;X=rd('s159')['rows'];G={n:{r['rid']:r for r in map(json.loads,open(E+n+'.jsonl'))} for n in('s159','s159o')};q,Q=(dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in('s159','s159o'));bad=0;full=0
    for r,x in enumerate(X):
        a,b=G['s159'][x['rid']],G['s159o'][x['rid']];g,o=list(a['gen']),list(b['gen']);p=len(x['prompt_ids']);k=next((i for i in range(min(len(g),len(o))) if g[i]!=o[i]),min(len(g),len(o)));u,v=a['st'],b['st'];l=next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)))
        if x['meta']['arm']=='sT':
            e=int(q['last'][r])+1;ok=g==o and u==v and all((q[c][r,:e]==Q[c][r,:e]).all() for c in('ledger','pw','n2')) and q['last'][r]==Q['last'][r] and max(Q['state'][r],-1)==max(q['state'][r],-1);t=sorted(M8.table(x));full+=bool(t) and len(g)+p>t[0];w='JK by table = JK of joint144.py: tokens, step records, bytes, widths, conversion'
        else: z=min(min(M8.table(x)),first(p,x['meta']['M'],2048))-p;ok=k>=min(z,len(g)) and l>=min(z,len(u)) and z>0 and (k<len(g) or len(g)<=z+1);w=f'= JK up to the first event ({z} written tokens), other text after it'
        bad+=not ok;print(x['rid'],w,f': the same {k} tokens, {l} step records of {len(g)} / {len(o)}','PASS' if ok else 'FAIL')
    bad+=full<3;print('rows by table with an event inside the text:',full);sys.exit(bool(bad))
def split():
    """[(part, names)] = how each of the 8 parts is taken, the same for both arms; kept on file once all parts are there"""
    f=E+'results/split_d59b.jsonl'
    if os.path.exists(f): return [(r['part'],r['tags']) for r in map(json.loads,open(f))]
    ok=lambda a,t:all(os.path.exists(E+f'd59b{a}_{t}.jsonl'+q) for q in('.info.json','.j107.npz','.s158.npz'));o=[];miss=[]
    for i in range(8):
        n=f'{i:02d}';c=next((t for t in([n],[n+'a',n+'b']) if all(ok(a,u) for a in 'GL' for u in t)),None)
        if c: o.append((n,c))
        else: miss.append((n,'on file: '+(' '.join(a+u for a in 'GL' for u in('','a','b') if ok(a,n+u)) or 'nothing')))
    if miss: sys.exit(f'NOT COMPLETE, nothing is done: a part needs both arms whole or both arms in both halves: {miss}')
    open(f,'w').writelines(json.dumps(dict(part=n,tags=t))+'\n' for n,t in o);return o
def files(a): return [R+f'bd59{a}_{t}.json' for _,T in split() for t in T]
def end(a):
    o=[];N=0;TE=K.K7.TE;seen=set()
    for f in files(a):
        n=os.path.basename(f)[1:-5];d=json.load(open(f));open(E+n+'.jsonl.info.json');S={x['rid']:x for x in d['rows']};G={r['rid']:r for r in K.K7.slim(E+n+'.jsonl')};assert set(G)==set(S)
        for g,x in S.items():
            h=list(G[g]['gen']);N+=1;assert g not in seen;seen.add(g);assert G[g]['stopped'] or len(h)==x['n_end']
            if not G[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    assert N==400,N;print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict(Z.head(),rows=o),open(R+f'e35_d59{a}.json','w'))
def grade(a):
    f=os.path.join(HERE,'grade140.py');s=open(f).read()
    for x,y in(("sorted(glob.glob(R+f'bd40{a}_[0-9][0-9].json'))","M.files(a)"),("N='d40'+a","N='d59'+a"),("M.check(dict(np.load(E+n+'.jsonl.j107.npz').items()),d)","M.check('b'+n)")): assert s.count(x)==1,x;s=s.replace(x,y)
    s=s.replace('mk140.py end','mk159.py end').replace('run140.sh','run159.sh');M.check=check;M.files=files;sys.argv=['grade140.py',a];sys.modules['mk140']=M;exec(compile(s,'grade140.py','exec'),dict(__name__='__main__',__file__=f))
if __name__=='__main__':
    w,*v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if w=='check':
        bad=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'against the table FAIL',str(e)[:500]);bad=1;continue
            n[:4]=='bd59' and told(n)
        sys.exit(bad)
    if w=='go': go(g('--price','/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/price158.npz'),g('--out',R),float(g('--tl',120)),int(g('--jobs',os.environ.get('SLURM_CPUS_PER_TASK',8))))
    elif w in('end','grade'): assert v[0] in('bG','bL');globals()[w](v[0])
    else: dict(smoke=smoke,same=same)[w]()
