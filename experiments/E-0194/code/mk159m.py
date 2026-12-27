"""mk159m.py (go, smoke: numpy + scipy; the rest host or container): step 159 M, answers the model writes on N8 with MIDDLE WIDTHS: arm M = GRAD with steps 8 > 6 > 4 > last (exact plan of solve159m.py). Items, seeds, order, parts, caps, halves = mk159.py's (imported, not edited)
  go [--price F] [--out DIR] [--tl S] [--jobs N]   price159m.npz -> tab163.json (one plan a prompt class, kept) -> bd63bM_00..07 and halves _NNa, _NNb. Refuses assumed (not measured) prices unless DIR is another place than the specs folder
     M must run in the split of GRAD and JLg (mk159.py split: whole parts or halves), or its texts are other draws from the first token on
  smoke    s163m: the 10 rows of s159 with its 3 JLg rows replaced by tables with middle widths under the same tight caps (assumed prices), limit 2,048; c163m: CPU test, 4 rows
  check SPEC..   at every token bytes and block widths = mk159b.walk of the table, never over the cap; every head reaches every store at its token and no other
  same     s163m against s159 (joint159.py): JK and GRAD rows bit for bit; rows with middle widths = JK of the item up to their first event
  end bM | grade bM     as mk159.py (needs results/split_d59b.jsonl) -> e35_d63bM, results/pu_d63bM_{math,zebra}.jsonl. Prints no score"""
import json,os,sys,glob,inspect
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk159 as Q,mk159b as B
Z,M,R,E,rd,blk,H=Q.Z,Q.M,Q.R,Q.E,Q.rd,Q.blk,Q.H
MID=lambda:__import__('forks159m').MID
def dic(T): return {n:e for n,e in T}
def price(f):
    import numpy as np,solve159m as S
    if f is None: P=S.S8.synthetic(0);b=S.PM.bst();c=np.array(S.PM.SHARE['half'])[:,None,None];return S.PM.pack(P,c*np.maximum(P['pool'],0)[None])
    return S.PM.prices(np.load(f))
def plan(a):
    f,p,h,m,tl=a;import solve159m as S;c,o,v,i,i0=S.solve(S.PM.Price(price(f),p,S.PR.surv('N8',h,H)),p,h,m,tl,False);return dict(p=p,m=m,x=[u.tolist() for u in o['exact']],cost={k:float(x) for k,x in v.items()},gap=float(i['gap']),gap0=float(i0['gap']))
def tables(a):
    f,q,p,h,m=a;import numpy as np,solve159m as S;c=S.Case(S.PM.Price(price(f),p,S.PR.surv('N8',h,H)),p,h,m);return S.verify(c,tuple(np.array(u) for u in q['x']),S.F.units())
def new(x,t): return dict(x,rid=f"{x['group']}_63bM{x['rid'][-1]}",meta=dict(x['meta'],label='step159M',arm='d63bM',j='Tab',tab=t))
def go(f,out,tl,jobs):
    import statistics,multiprocessing as mp,numpy as np
    z=np.load(f);dry=bool('assumed' not in z.files or str(z['assumed']));assert not dry or os.path.realpath(out)!=os.path.realpath(R),'these prices are assumed, not measured: only a test folder may get their specs';h=Q.sha(open(f,'rb').read());TF=os.path.join(out,'tab163.json');D={f'{i:02d}':rd(f'bd44bJK_{i:02d}') for i in range(8)};G={}
    for d in D.values():
        for x in d['rows']: p=len(x['prompt_ids']);m=x['meta']['M'];assert m==M.cap(p,H) and x['n_end']==H and not x['hist'];G.setdefault(Q.key(p,H,m),set()).add(p)
    with mp.get_context('fork').Pool(jobs) as pool:
        if os.path.exists(TF): T=json.load(open(TF));assert T['price']==h and T['mid']==MID(),('plans on file are of other prices or constants',TF);print('plans on file are used again')
        else: K=sorted(G);A=pool.map(plan,[(f,statistics.median_low(sorted(G[k])),H,k[2],tl) for k in K],1);T=dict(price=h,file=f,mid=MID(),plans=[dict(a,key=list(k)) for k,a in zip(K,A)]);json.dump(T,open(TF,'w'))
        P={tuple(q['key']):q for q in T['plans']};W=[(k,p) for k,v in sorted(G.items()) for p in sorted(v)];O=dict(zip([p for _,p in W],pool.map(tables,[(f,P[k],p,H,k[2]) for k,p in W],2)))
    print('*** ASSUMED PRICES, NOT MEASURED ***' if dry else 'measured prices',f)
    for k,q in sorted(P.items()):
        t=O[q['p']];ev={n:[*(f'{len(g)}>{w}' for w,g in e.get('m',[])),*(f'{len(g)}>L' for g in e.get('s',[]))] for n,e in t if 'm' in e or 's' in e};c=q['cost'];print(f"blocks {k[0]} -> {k[1]}, cap {k[2]}, {len(G[k])} prompt lengths, solved at {q['p']}: forecast {c['exact']:.4g} nats a text (gap {q['gap']:.0e}), 8 > last only {c['8>L']:.4g} (gap {q['gap0']:.0e}): {100*(c['exact']/c['8>L']-1):+.1f} %; heads: {ev}")
    head=dict(Z.head(),mid=MID());N=[]
    for n,d in D.items():
        rows=[]
        for x in d['rows']: p=len(x['prompt_ids']);t=O[p];V=B.walk(dic(t),p,p+H);assert len(V)==H and max(v[1] for v in V.values())<=x['meta']['M'],x['rid'];rows.append(new(x,t))
        for t,q in(('',rows),('a',rows[::2]),('b',rows[1::2])): g=os.path.join(out,f'bd63bM_{n}{t}.json');s=json.dumps(dict(head,rows=q));assert not os.path.exists(g) or open(g).read()==s,(g,'is on file with other content');open(g,'w').write(s)
        N.append(len(rows))
    print('bd63bM_00..07 rows',N,'and halves; every table to the limit, never over the cap at any token')
def smoke():
    d=rd('s159');X=[]
    for x in d['rows']:
        if x['meta']['arm']!='sL': X.append(x);continue
        p=len(x['prompt_ids']);q=plan((None,p,x['n_end'],x['meta']['M'],60));t=tables((None,q,p,x['n_end'],x['meta']['M']));X.append(dict(x,rid=x['rid'].replace('_L_','_M_'),meta=dict(x['meta'],arm='sM',tab=t)));w=[v for _,e in t for v,_ in e.get('m',[])];print(X[-1]['rid'],{n:[*(f'{len(g)}>{v}' for v,g in e.get('m',[])),*(f'{len(g)}>L' for g in e.get('s',[])),*(f'b{b}:{v}' for b,v in e.get('k',[]))] for n,e in t});assert {6,4}<=set(w) and any('s' in e for _,e in t)
    h={k:v for k,v in d.items() if k!='rows'};h['mid']=MID();c=rd('c159')['rows'];i=next(i for i,x in enumerate(c) if x['meta']['arm']=='sL');s=next(x for x in X if x['meta']['arm']=='sM');cc=[];n=0
    for j,x in enumerate(c): cc.append(x if j!=i else dict(s,n_end=x['n_end']))
    for n_,r in(('s163m',X),('c163m',cc)): json.dump(dict(h,rows=r),open(R+n_+'.json','w'));print(n_,len(r),'rows',[x['meta']['arm'] for x in r])
def check(n):
    import numpy as np;d=rd(n);f=E+(n[1:] if n[0]=='b' else n)+'.jsonl';q=np.load(f+'.j107.npz');q={k:q[k] for k in('ledger','pw','n2','last','M','plen','rids')};s=np.load(f+'.s159.npz');A=s['arr'];wid=[int(w) for w in s['wid']];t=hd=0;ar=[0]*(1+len(wid));assert s['bits'][:,1].ravel().tolist()==B.W2 and wid==[int(p[1:]) for p,_ in d.get('mid',[])] and q['rids'].tolist()==[x['rid'] for x in d['rows']]
    for k,w in enumerate(wid): assert (s['bits'][:,2+k]==w).all() and s['use'][k].ravel().astype(int).tolist()==[int(v) for v in B.USE[w]],'heads served'
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);m=x['meta']['M'];assert q['plen'][r]==p and q['M'][r]==m and p<la<=p+x['n_end'],(x['rid'],p,la)
        if x['meta']['j']!='Tab': continue
        T=dic(x['meta']['tab']);V=B.walk(T,p,la);v=[V[k] for k in range(p+1,la+1)];c=slice(p+1,la+1);b=np.array([a[1] for a in v]);w=np.array([a[0] for a in v]);assert (q['ledger'][r,c]==b).all() and b.max()<=m,(x['rid'],'bytes are not the formula at some token, or over the cap');assert (q['pw'][r,c,:3]==w).all() and not q['pw'][r,c,3:].any() and (q['n2'][r,c]==w[:,2]).all(),(x['rid'],'block widths')
        z=np.full((1+len(wid),768),-1)
        for k,e in T.items():
            if k<=la:
                for y,u in B.moves(e): z[0 if u is None else 1+wid.index(u),y]=k
        assert (A[1:,r].reshape(1+len(wid),-1)==z).all(),(x['rid'],'a head did not go down at its token');ar=[a+int((y>=0).sum()) for a,y in zip(ar,z)];t+=len(v)
    assert t;print(n,f'bytes and block widths = the table at all {t} row-tokens, never over the cap; arrivals of heads in the last / middle stores {wid}: {ar}, each at its token and no other PASS')
def same(a='s163m',b='s159'):
    import numpy as np;X,Y=rd(a)['rows'],rd(b)['rows'];G={n:[json.loads(l) for l in open(E+n+'.jsonl')] for n in(a,b)};G={n:{r['rid']:r for r in v} for n,v in G.items()};q,o=(dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in(a,b));s,S=np.load(E+a+'.jsonl.s159.npz')['ct'],np.load(E+b+'.jsonl.s158.npz')['ct'];bad=N=mid=0
    com=lambda u,v:next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)))
    for r,(x,y) in enumerate(zip(X,Y)):
        g,h=G[a][x['rid']],G[b][y['rid']];p=len(x['prompt_ids']);k=com(list(g['gen']),list(h['gen']))
        if x['meta']['arm']!='sM': assert x==y;e=int(q['last'][r])+1;ok=list(g['gen'])==list(h['gen']) and g['st']==h['st'] and q['last'][r]==o['last'][r] and all((q[c][r,:e]==o[c][r,:e]).all() for c in('ledger','pw','n2')) and (s[r]==S[r]).all();N+=1;w='joint159m.py = joint159.py: tokens, step records, bytes, widths, conversions'
        else: f=min(min(dic(x['meta']['tab'])),min(dic(y['meta']['tab'])))-p;ok=k>=min(f,len(h['gen'])) and com(g['st'],h['st'])>=min(f,len(h['st'])) and k<len(g['gen']);mid+=int((np.load(E+a+'.jsonl.s159.npz')['arr'][2:,r]>=0).sum());w=f'= the other plan of the item up to the first event ({f} written tokens), other text after it'
        bad+=not ok;print(x['rid'],w,f': the same {k} tokens of {len(g["gen"])} / {len(h["gen"])}','PASS' if ok else 'FAIL')
    print('heads that arrived at a middle width',mid);sys.exit(bool(bad) or N!=7 or not mid)
def files(a): assert os.path.exists(E+'results/split_d59b.jsonl'),'the split of GRAD and JLg is not on file yet';return [R+f'bd63{a}_{t}.json' for _,T in Q.split() for t in T]
def reuse(w,a):
    """mk159.py's end / grade with this file's names"""
    s=inspect.getsource(getattr(Q,w)).replace('d59','d63').replace('mk159.py','mk159m.py').replace('run159.sh','run159m.sh');ns=dict(vars(Q),files=files,check=check);exec(s,ns);ns[w](a)
if __name__=='__main__':
    w,*v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if w=='check':
        bad=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'against the table FAIL',str(e)[:500]);bad=1
        sys.exit(bad)
    if w=='go': go(g('--price',os.path.join(HERE,'price159m.npz')),g('--out',R),float(g('--tl',120)),int(g('--jobs',8)))
    elif w in('end','grade'): assert v==['bM'];reuse(w,v[0])
    else: dict(smoke=smoke,same=same)[w]()
