"""mk162c.py (host or container; python3): mk162b.py for refill162c.py / run162c.sh: + joint164 (a width per KV head and role; specs of main164.py) and joint164m (the same with middle widths)
  smoke164           specs s162z (joint164), s162zm (joint164m), 7 rows in 4 slots each, with the batches a, b of the unchanged driver, and s162zu (joint164, 7 rows without tables of blocks, for the packed store); rows, caps from s162x
  smoke              specs s162x (joint161, 4 slots, 7 rows) and s162m (joint159m, 4 slots, 7 rows) from the rows of s161, c161, s163m, c159b, each with one end-rule row (text given up to t_b, then free), and the two batches a, b of the UNCHANGED driver, as mk162.py smoke
  same NAME          refill run against its batches a, b, bit for bit for every row that sat in the same slot (as mk162.py; also .s159.npz, .loss.npz)
  check NAME         a refill output against the closed formulas of its driver's steps at every token (mk159 / as161 with the extra loss / mk159m / mk144 / mk138b .py)
  queue OUT PART... [--driver D] [--mf N] [--jobs K] [--packed] [--gib G]   parts of the old form (bd64* of main164.py), end-rule specs (e35_*) too; several arms of one driver with the same plans may be mixed -> one spec OUT, or K specs OUT0 ..
                     mf is free (only: never more than the rows of a job); default 50 up to 14,336 tokens a row, else 25. ARMS THAT ARE COMPARED NEED THE SAME mf (and the same store): the number of slots turns last digits, so texts
                     --packed: the KV store of step 163 (run162c.sh then starts joint163.py), for joint164 / joint164m that of step 164 (joint164p.py): it takes no table that lowers single blocks (arm HAND), refused here. Prints an estimate of the peak memory and refuses above G (default 43; 34 for gs14 cards 4 to 7)
                     order: longest original first (mean of len1, len2); an end-rule row counts its given text + 600
  split NAME         output of a queue -> outputs under the names of its parts, so the readers and graders of the parts work; never replaces a file"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk107 as K7
U164=('joint164','joint164m');tabs=lambda x:[e for _,e in x['meta'].get('tab',[])]
R,E=K7.R,K7.E;rd=lambda n:json.load(open(R+n+'.json'));fn=lambda n:E+(n[1:] if n[0]=='b' else n)+'.jsonl'
def put(n,d):
    t=json.dumps(d);f=R+n+'.json'
    if os.path.exists(f) and open(f).read()!=t: sys.exit(f'{f} is on file with other content: not replaced')
    open(f,'w').write(t);print(n,len(d['rows']),'rows, slots',d['mf'],d['driver'])
def smoke():
    PB,WIN,B2=6997856,8388608,598016;blk=lambda n:(n-128)//128;X1={x['rid']:x for x in rd('s161')['rows']};X2={x['rid']:x for x in rd('s163m')['rows']}
    def row(D,rid0,rid,n,j=None):
        x=json.loads(json.dumps(D[rid0]));m=x['meta'];x.update(rid=rid,n_end=n)
        if j: m.update(j=j,arm='s162'+j);m.pop('tab',None)
        if j=='HKs': m['M']=PB+WIN+blk(len(x['prompt_ids'])+n)*B2+400000
        return x
    def ends(spec,D,rid0,rid,t,n):      # the driver's Tab row of rid0 with a given text of t tokens before it goes on alone
        x=row(D,rid0,rid,n);y=next(y for y in rd(spec)['rows'] if y['hist']);x.update(hist=y['hist'][:t],t_b=t);assert len(x['hist'])==t;return x
    for n,D,src,dr,c in(('s162x',X1,'s161','joint161','c161'),('s162m',X2,'s163m','joint159m','c159b')):
        T=[r for r in D if D[r]['meta']['j']=='Tab'];Z=[r for r in T if len(D[r]['prompt_ids'])>400];S=[r for r in T if len(D[r]['prompt_ids'])<=400];G=[r for r in T if any('m' in e for _,e in D[r]['meta']['tab'])] or [r for r in T if D[r]['meta']['arm']!='sT'];g=[r for r in G if len(D[r]['prompt_ids'])<=400];z=[r for r in G if len(D[r]['prompt_ids'])>400]
        X=[row(D,S[0],'r0_HKs',600,'HKs'),row(D,g[0],'r1_T',1100),row(D,Z[0],'r2_HjK',1700,'HjK'),row(D,z[0],'r3_T',2048),row(D,g[-1],'r4_T',1500),ends(c,D,S[0],'r5_E',*((950,1400) if c=='c161' else (500,1200))),row(D,S[0],'r6_HjK',900,'HjK')]
        a,b=(0,1,2,3),(4,5,6,3);h={k:v for k,v in rd(src).items() if k!='rows'};q=lambda i:len(X[i]['prompt_ids'])+X[i]['n_end'];assert max(range(len(X)),key=q)==a[-1]==b[-1],[q(i) for i in range(7)]
        for k,i in(('',range(len(X))),('a',a),('b',b)): put(n+k,dict(h,driver=dr,mf=len(a),rows=[X[r] for r in i]))
def smoke164():
    import main164 as M,random;M4,MM=M.M4,M.MM;src=rd('s162x');D={x['rid']:x for x in src['rows']};ALL=M4.ALL;U=lambda r,w:[('l',M4.ev(u,w)) for u in r.sample(range(64),64)]
    def under(x,end,cap,seed,kind):
        """units one by one and state heads by groups in a random order, each when the bytes ask for it (as main164.py test, mk164m.py smoke); kind: '' | 's' state first, all at once | 'm' with middle widths"""
        p=len(x['prompt_ids']);r=random.Random(seed);q=U(r,3)+U(r,2);G=M4.M8.G8;s=[('s',ALL)] if kind=='s' else [('m',[w,[y for y in g if MM.may(y,w)]]) for w in(6,4) for g in G]+[('s',g) for g in G] if kind=='m' else [('s',ALL[i::24]) for i in range(24)];o=[];T={}
        while q or s: o.append(s.pop(0) if s and (kind=='s' or not q or r.random()<.3) else q.pop(0))
        for n in M4.M8.tokens(p,p+end):
            seen=set()
            while MM.walk(T,p,n)[n][1]>cap: i=next(i for i,(k,v) in enumerate(o) if k=='l' or not seen&set(v[1] if k=='m' else v));k,v=o.pop(i);T.setdefault(n,{}).setdefault(k,[]).append(v);seen|=set() if k=='l' else set(v[1] if k=='m' else v)
        return M4.M8.js(T)
    def row(src,rid,n,tab=None,j=None,cap=None):
        x=json.loads(json.dumps(D[src]));m=x['meta'];x.update(rid=rid,n_end=n);m.pop('tab',None);m.update(label='smoke162c',arm='s162'+rid,j=j or 'Tab')
        if cap: m['M']=cap
        if tab: m['tab']=tab(x,n,m['M'])
        return x
    hand=lambda x,n,m:M.M9.jkt(len(x['prompt_ids']),n,m);un=lambda seed,k='':lambda x,n,m:under(x,n,m,seed,k);first=M4.UB+M4.WIN+2*sum(M4.UB4[4])+1000
    for n,dr,k in(('s162z','joint164',''),('s162zm','joint164m','m'),('s162zu','joint164','')):
        blocks=n!='s162zu'
        X=[row('r0_HKs','r0_HKs',600,j='HKs') if n=='s162z' else row('r1_T','r0_U',600,un(1,k)),row('r1_T','r1_U',1100,un(2,k)),row('r2_HjK','r2_H',1700,hand) if blocks else row('r2_HjK','r2_U',1700,un(7)),row('r3_T','r3_U',2048,un(3,k)),row('r4_T','r4_U',1500,un(4,k)),row('r5_E','r5_E',1400,un(5,'s'),cap=first),row('r6_HjK','r6_H',900,hand) if blocks else row('r6_HjK','r6_U',900,un(6))]
        a,b=(0,1,2,3),(4,5,6,3);q=lambda i:len(X[i]['prompt_ids'])+X[i]['n_end'];assert max(range(7),key=q)==3 and all(v[1]<=x['meta']['M'] for x in X if 'tab' in x['meta'] for v in MM.walk(M4.M8.table(x),len(x['prompt_ids']),len(x['prompt_ids'])+x['n_end']).values());h=dict(MM.head() if k else M.HEAD)
        for z,i in(('',range(7)),('a',a),('b',b)): put(n+z,dict(h,driver=dr,mf=4,rows=[X[r] for r in i]))
        for x in X: print('  ',x['rid'],len(x['prompt_ids']),x['n_end'],'cap',x['meta']['M'],{t:[*(f"{len(g)}>{w}" for w,g in e.get('m',[])),*(f"{len(g)}>last" for g in e.get('s',[])),*([f"{len(e['l'])} units"] if 'l' in e else []),*(['blocks'] if 'k' in e else [])] for t,e in list(x['meta'].get('tab',[]))[:5]})
def same(n):
    import numpy as np;f=fn(n);X=rd(n)['rows'];I=json.load(open(f+'.info.json'));Z=I['refill'];rd_=lambda g:{x['rid']:x for x in map(json.loads,open(g))};A=rd_(f);bad=got=late=conv=0;NP=lambda g:{k:dict(np.load(g+k,allow_pickle=False).items()) for k in('.j107.npz','.s158.npz','.s159.npz','.loss.npz','.u164.npz','.rsr.npz') if os.path.exists(g+k)};P=NP(f);S={}
    for k in'ab':
        y=rd(n+k)['rows'];g=fn(n+k);i=json.load(open(g+'.info.json'));S[k]=(y,rd_(g),NP(g));w=[(i['MF'],I['MF']),(i['Tmax'],I['Tmax']),(i['gpu'],I['gpu'])]
        if any(u!=v for u,v in w): bad+=1;print('batches of another form or card',w,'FAIL')
    for r,x in enumerate(X):
        for k,(y,B,Q) in S.items():
            q=next((q for q,v in enumerate(y) if v['rid']==x['rid']),None)
            if q is None: continue
            a,b=A[x['rid']],B[x['rid']];u,v=a['gen'],b['gen'];t=next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)));d=[c for c in('gen','st','stopped','stat_from') if a[c]!=b[c]];s,s0,s1=Z['rows'][r];e=1+int(P['.j107.npz']['last'][r])
            for z,D in P.items():
                for c,V in D.items():
                    W=Q[z][c]
                    if c=='smp': f_=lambda A,i:A[A[:,0]==i][:,1:];np.array_equal(f_(V,r),f_(W,q)) or d.append(z+c);continue
                    if z=='.s159.npz' and c in('arr','err') or z=='.loss.npz' and c in('want','acc'): V,W=V.swapaxes(0,1),W.swapaxes(0,1)
                    if c in('xb','ksha','cvt','bits','lam','table','wid','use','units','ucrc') or c in('pw','hcrc') and V.ndim==1:
                        if not np.array_equal(V,W): d.append(z+c)
                        continue
                    if c in('ledger','n2','nd','pw'): ok=np.array_equal(V[r,:e],W[q,:e]) and not V[r,e:].any() and not W[q,e:].any()
                    else: ok=np.array_equal(V[r],W[q],equal_nan=V.dtype.kind=='f')
                    ok or d.append(z+c)
            m=s==q;cv=int(P['.j107.npz']['state'][r]);print(f"{x['rid']} {'came at step '+str(s0) if s0 else 'first fill'}, slot {s}; batch {n+k} slot {q}: the same {t} tokens of {len(u)} / {len(v)}, conversion at {cv}, differs in {d or 'nothing'}",('PASS' if not d else 'FAIL') if m else ('(other slot: told only)'))
            if m: got+=1;bad+=bool(d);late+=s0>0;conv+=s0>0 and cv>len(x['prompt_ids'])
    if late<2 or conv<1 or got<len(X)-1: bad+=1;print(f'too little was seen: rows in the same slot {got}, of them by refill {late}, with a conversion {conv} FAIL')
    print(f"{n}: refill = the unchanged driver, {got} rows ({late} by refill); occupancy {Z['occupancy']:.2f}, {I['steps']} steps, peak {I['peak_gib']:.1f} GiB:",'PASS' if not bad else 'FAIL');return bool(bad)
def check(n):
    import numpy as np;d=rd(n);q={k:v for k,v in np.load(fn(n)+'.j107.npz').items()};D=d['driver'];T=any(x['meta']['j']=='Tab' for x in d['rows'])
    if D in U164: import main164;T and main164.check(n)      # bytes, widths, tokens of heads and units, extra loss
    elif D=='joint161':
        assert 'mk144' not in sys.modules or hasattr(sys.modules['mk144'],'A2_161'),'one name a call for joint161';import as161;M=as161.load('mk159');T and M.check(n);as161.loss(n)
    elif T and D=='joint159': import mk159;mk159.check(n)
    elif T and D=='joint159m': import mk159m;mk159m.check(n)
    if D=='joint138': import mk138b;print(' ',mk138b.check(q,d['rows'],d.get('xb',mk138b.XB)))
    else:
        import mk144;i=[r for r,x in enumerate(d['rows']) if x['meta']['j'] in('HKs','HjS','HjK')];s={k:(v[i] if k not in('xb','ksha','cvt') else v) for k,v in q.items()}
        if i: print(' ',n,mk144.check(s,dict(rows=[d['rows'][r] for r in i])),'row-tokens of arms H, JS, JK: bytes, widths, conversion = the formulas PASS')
def gib(rows,mf,pk,dr=''):
    """peak on an L40S: 10.3 + a slot x (.007 + 3.97e-5 a token) fitted to 24.7, 39.1, 36.9 GiB at 25 x 14,336, 50 x 14,336, 25 x 26,624; packed (step 163, by its author's estimate, not measured): 70 MiB a slot beside the pages, here (cap - end state - window); joint164: + two copies of one row's KV (its check of slot 0 at every lowering), by its text, not measured"""
    t=max(len(x['prompt_ids'])+x['n_end'] for x in rows);more=0 if pk or dr not in U164 else 65536*t/2**30;return more+(15.5+mf*(.07+max(x['meta']['M']-15.4e6 for x in rows if x['meta']['M']<1e9)/2**30) if pk else 10.3+mf*(.007+3.97e-5*t)),t
def queue(v):
    def opt(k,z,t=str):
        if k in v: i=v.index(k);z=t(v[i+1]);del v[i:i+2]
        return z
    dr,mf,k,top=opt('--driver',None),opt('--mf',0,int),opt('--jobs',1,int),opt('--gib',43.,float);pk='--packed' in v
    if pk: v.remove('--packed')
    o,*P=v;D=[rd(p) for p in P];H=[{a:b for a,b in d.items() if a not in('rows','mf','driver','store')} for d in D]
    for p,d,h in zip(P,D,H):
        if 'mid' not in h and any('m' in e for x in d['rows'] for _,e in x['meta'].get('tab',[])): m=__import__('mk164m' if h.get('plan2')=='A2' else 'mk159b');h['mid']=m.MID;print(p,'has tables with middle widths and no stores for them in its head: the ones of',m.__name__,'put in')
    assert all(h==H[0] for h in H),('parts with other heads (plans, constants)',[(p,{a:b for a,b in h.items() if H[0].get(a)!=b}) for p,h in zip(P,H)])
    kinds={x['meta']['j'] for d in D for x in d['rows']};dr=dr or('joint138' if kinds<={'SPs','LzO','LzD','LzJ','PMK'} else ('joint164m' if H[0].get('mid') else 'joint164' if any('d64' in p for p in P) or any('l' in e for d in D for x in d['rows'] for e in tabs(x)) else 'joint161') if H[0].get('plan2')=='A2' else 'joint159m' if H[0].get('mid') else 'joint144' if kinds<={'HKs','HjS','HjK'} else 'joint159');X=[dict(x,meta=dict(x['meta'],part=p)) for p,d in zip(P,D) for x in d['rows']];assert len({x['rid'] for x in X})==len(X)
    if dr in('joint161',*U164): assert all(x['meta'].get('res')=='A2F' and x['meta'].get('gate')==1 for x in X),dr+'.py runs rows with the extra loss A2F only'
    if any('l' in e for x in X for e in tabs(x)): assert dr in U164,('tables with KV units need joint164 / joint164m',dr)
    if pk: assert dr!='joint138','the kinds of joint138.py have no packed path';bl=[x['rid'] for x in X if x['meta']['j'] not in('Tab','HkR') or any('k' in e or 'new' in e for e in tabs(x))] if dr in U164 else [];assert not bl,(f'{len(bl)} rows lower single blocks (as arm HAND): not possible in the packed store with a width a KV unit (pkv164.py); all arms of the comparison on the BF16 store',bl[:3]);H[0]['store']='packed'
    kn=all('len1' in x['meta'] and 'len2' in x['meta'] for x in X)
    if kn: [x['meta'].update(len0=min(x['n_end'],len(x['hist'])+600 if x['hist'] else (x['meta']['len1']+x['meta']['len2'])/2)) for x in X]
    s=sorted(range(len(X)),key=lambda i:-X[i]['meta']['len0']) if kn else list(range(len(X)));J=[[] for _ in range(k)];t=max(len(x['prompt_ids'])+x['n_end'] for x in X);mf=mf or(50 if t<=14336 else 25)
    for i,r in enumerate(s): J[i%k if i//k%2==0 else k-1-i%k].append(r)
    g,t=gib(X,min(mf,max(map(len,J))),pk,dr);print(f'peak about {g:.0f} GiB with {min(mf,max(map(len,J)))} slots of {t} tokens'+(' (packed store: not measured yet)' if pk else ''));assert g<=top,'too much for the card: a smaller --mf, --packed, or --gib for a larger card'
    for i,j in enumerate(J): put(o+(str(i) if k>1 else ''),dict(H[0],driver=dr,mf=min(mf,len(j)),rows=[X[r] for r in sorted(j)]))
    print('order:','longest original first' if kn else 'as in the parts, len1 / len2 not known');any(len(j)<mf for j in J) and print(f'NOTE: a job has fewer rows than {mf}: its slots = its rows, other slots than arms run with {mf}')
def split(n):
    import numpy as np;d=rd(n);X=d['rows'];N=len(X);f=fn(n);L=open(f).read().splitlines();I=json.load(open(f+'.info.json'));assert len(L)==N;w={}
    for r,x in enumerate(X): w.setdefault(x['meta']['part'],[]).append(r)
    for p,i in w.items():
        y=rd(p)['rows'];at={X[r]['rid']:r for r in i};k=[at.get(x['rid']) for x in y];g=fn(p)
        if None in k: print(p,'not all rows are in',n,': left out');continue
        if any(os.path.exists(g+e) for e in('','.info.json','.j107.npz','.s158.npz','.s159.npz','.loss.npz','.u164.npz')): print(p,'has an output already: left out');continue
        def line(r): z=json.loads(L[r]);z['meta']={a:b for a,b in z['meta'].items() if a not in('len0','part')};return json.dumps(z)
        def cut(e,a,b):
            if a=='smp': w=np.full(N,-1);w[k]=range(len(k));b=b[w[b[:,0].astype(int)]>=0];b=b.copy();b[:,0]=w[b[:,0].astype(int)];return b
            if e=='.s159.npz' and a in('arr','err') or e=='.loss.npz' and a in('want','acc'): return b[:,k]
            return b if a in('xb','ksha','cvt','bits','wid','use','units') or b.ndim==0 or len(b)==0 else b[k]
        for e in('.j107.npz','.s158.npz','.s159.npz','.loss.npz','.u164.npz'):
            if os.path.exists(f+e): np.savez_compressed(g+e,**{a:cut(e,a,b) for a,b in np.load(f+e).items()})
        open(g,'w').write('\n'.join(map(line,k))+'\n');json.dump(dict({a:b for a,b in I.items() if a!='refill'},rows=len(k),queue=n,slots=I['MF']),open(g+'.info.json','w'));print(p,len(k),'rows written')
if __name__=='__main__':
    c,*v=sys.argv[1:] or ['']
    if c=='smoke': smoke()
    elif c=='smoke164': smoke164()
    elif c=='same': sys.exit(same(v[0]))
    elif c in('check','split'): [globals()[c](n) for n in v]
    elif c=='queue': queue(v)
    else: sys.exit(__doc__)
