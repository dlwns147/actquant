"""mk162.py (host or container; python3): specs and readers of step 162 (refill162.py, run162.sh)
  smoke              specs s162 (joint159, 4 slots, 7 rows), s162j (joint144, 3 slots, 5 rows), s162p (joint138, 3 slots, 5 rows) from the rows of s159, s144, s138J, s138P, and for each the two batches a, b of the UNCHANGED driver a row is held against: a = the first fill, b = the rows that came later, each in the slot it gets by refill, filled up; the row with the longest arena is in all of them
  same s162|s162j|s162p   refill run against its batches a, b: tokens, step records, bytes, widths, 2-bit blocks at every token, tokens of the conversion (row, single heads), their errors, sums of the lowerings, writes; bit for bit for every row that sat in the same slot -> PASS / FAIL; other rows are told
  check NAME         a refill output against the closed formulas of its driver's steps (mk159 / mk144 / mk138b .py) at every token
  queue OUT PART... [--driver D] [--mf N] [--jobs K]   parts of the old form (bd44bJK_00 ..; several arms of one driver with the same plans may be mixed) -> one spec OUT, or K specs OUT0 ..; slots = rows of the largest part; meta.len0 = mean length of the original's two answers (len1, len2), longest first. The arena is that of the longest row
  split NAME         output of a queue -> outputs under the names of its parts (E-0194/b/PART.jsonl, .info.json, .j107.npz, .s158.npz; b dropped), so the readers and graders of the parts work; never replaces a file"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk107 as K7
R,E=K7.R,K7.E;rd=lambda n:json.load(open(R+n+'.json'));fn=lambda n:E+(n[1:] if n[0]=='b' else n)+'.jsonl'
def put(n,d):
    t=json.dumps(d);f=R+n+'.json'
    if os.path.exists(f) and open(f).read()!=t: sys.exit(f'{f} is on file with other content: not replaced')
    open(f,'w').write(t);print(n,len(d['rows']),'rows, slots',d['mf'],d['driver'])
def smoke():
    J={x['rid']:x for n in('s159','s144','s138J','s138P') for x in rd(n)['rows']};PB,WIN,B2=6997856,8388608,598016;blk=lambda n:(n-128)//128
    def row(src,rid,n,M=None,j=None):
        x=json.loads(json.dumps(J[src]));m=x['meta'];x.update(rid=rid,n_end=n)
        if j: m.update(j=j,arm='s162'+j);m.pop('tab',None)
        if j=='HKs': M=PB+WIN+blk(len(x['prompt_ids'])+n)*B2+400000
        if M: m['M']=M
        return x
    A=[row('0_T_p4m301605','r0_HKs',600,j='HKs'),row('5_G_p4m305976','r1_G',1100),row('1_T_p4z1940441','r2_HjK',1700,j='HjK'),row('7_L_p4z1940441','r3_L',2048),row('0_T_p4m301605','r4_T',1300),row('5_G_p4m305976','r5_HKs',700,j='HKs'),row('0_T_p4m301605','r6_HjK',900,j='HjK')]
    B=[row('3_HKs','r0_HKs',500),row('1_HjS','r1_HjS',900),row('2_HjK','r2_HjK',1200,M=23086848),row('5_HjK','r3_HjK',1000),row('3_HKs','r4_HKs',450)]
    C=[row('1_PMK','r0_PMK',500),row('3_LzO','r1_LzO',900),row('1_LzJ','r2_LzJ',1500),row('4_LzJ','r3_LzJ',1100),row('2_PMK','r4_PMK',900)]
    for n,X,src,dr,a,b in(('s162',A,'s159','joint159',(0,1,2,3),(4,5,6,3)),('s162j',B,'s144','joint144',(0,1,2),(3,4,2)),('s162p',C,'s138J','joint138',(0,1,2),(3,4,2))):
        h={k:v for k,v in rd(src).items() if k!='rows'};z=lambda i:len(X[i]['prompt_ids'])+X[i]['n_end'];assert max(range(len(X)),key=z)==a[-1]==b[-1]
        for k,i in(('',range(len(X))),('a',a),('b',b)): put(n+k,dict(h,driver=dr,mf=len(a),rows=[X[q] for q in i]))
def same(n):
    import numpy as np;f=fn(n);X=rd(n)['rows'];I=json.load(open(f+'.info.json'));Z=I['refill'];rd_=lambda g:{x['rid']:x for x in map(json.loads,open(g))};A=rd_(f);bad=got=late=conv=0;NP=lambda g:{k:dict(np.load(g+k,allow_pickle=False).items()) for k in('.j107.npz','.s158.npz','.rsr.npz') if os.path.exists(g+k)};P=NP(f);S={}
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
                    if c in('xb','ksha','cvt','bits','lam','table') or c in('pw','hcrc') and V.ndim==1:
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
    import numpy as np;d=rd(n);q={k:v for k,v in np.load(fn(n)+'.j107.npz').items()};D=d['driver']
    if D=='joint159':
        T=[r for r,x in enumerate(d['rows']) if x['meta']['j']=='Tab']
        if T: import mk159;mk159.check(n)
    if D=='joint138': import mk138b;print(' ',mk138b.check(q,d['rows'],d.get('xb',mk138b.XB)))
    else:
        import mk144;i=[r for r,x in enumerate(d['rows']) if x['meta']['j'] in('HKs','HjS','HjK')];s={k:(v[i] if k not in('xb','ksha','cvt') else v) for k,v in q.items()}
        if i: print(' ',n,mk144.check(s,dict(rows=[d['rows'][r] for r in i])),'row-tokens of arms H, JS, JK: bytes, widths, conversion = the formulas PASS')
def queue(v):
    def opt(k,z,t=str):
        if k in v: i=v.index(k);z=t(v[i+1]);del v[i:i+2]
        return z
    dr,mf,k=opt('--driver',None),opt('--mf',0,int),opt('--jobs',1,int);o,*P=v;D=[rd(p) for p in P];H=[{a:b for a,b in d.items() if a not in('rows','mf','driver')} for d in D];assert all(h==H[0] for h in H),'parts with other heads (plans, constants)'
    kinds={x['meta']['j'] for d in D for x in d['rows']};dr=dr or('joint138' if kinds<={'SPs','LzO','LzD','LzJ','PMK'} else 'joint144' if kinds<={'HKs','HjS','HjK'} else 'joint159');X=[dict(x,meta=dict(x['meta'],part=p)) for p,d in zip(P,D) for x in d['rows']];assert len({x['rid'] for x in X})==len(X)
    kn=all('len1' in x['meta'] and 'len2' in x['meta'] for x in X)
    if kn: [x['meta'].update(len0=(x['meta']['len1']+x['meta']['len2'])/2) for x in X]
    s=sorted(range(len(X)),key=lambda i:-X[i]['meta']['len0']) if kn else list(range(len(X)));J=[[] for _ in range(k)]
    for i,r in enumerate(s): J[i%k if i//k%2==0 else k-1-i%k].append(r)
    for i,j in enumerate(J): put(o+(str(i) if k>1 else ''),dict(H[0],driver=dr,mf=min(mf or max(len(d['rows']) for d in D),len(j)),rows=[X[r] for r in sorted(j)]))
    print('order:','longest original first' if kn else 'as in the parts, len1 / len2 not known')
def split(n):
    import numpy as np;d=rd(n);X=d['rows'];N=len(X);f=fn(n);L=open(f).read().splitlines();I=json.load(open(f+'.info.json'));assert len(L)==N;w={}
    for r,x in enumerate(X): w.setdefault(x['meta']['part'],[]).append(r)
    for p,i in w.items():
        y=rd(p)['rows'];at={X[r]['rid']:r for r in i};k=[at.get(x['rid']) for x in y];g=fn(p)
        if None in k: print(p,'not all rows are in',n,': left out');continue
        if any(os.path.exists(g+e) for e in('','.info.json','.j107.npz','.s158.npz')): print(p,'has an output already: left out');continue
        def line(r): z=json.loads(L[r]);z['meta']={a:b for a,b in z['meta'].items() if a not in('len0','part')};return json.dumps(z)
        for e in('.j107.npz','.s158.npz'):
            if os.path.exists(f+e): np.savez_compressed(g+e,**{a:(b if a in('xb','ksha','cvt','bits') or b.ndim==0 or len(b)==0 else b[k]) for a,b in np.load(f+e).items()})
        open(g,'w').write('\n'.join(map(line,k))+'\n');json.dump(dict({a:b for a,b in I.items() if a!='refill'},rows=len(k),queue=n,slots=I['MF']),open(g+'.info.json','w'));print(p,len(k),'rows written')
if __name__=='__main__':
    c,*v=sys.argv[1:] or ['']
    if c=='smoke': smoke()
    elif c=='same': sys.exit(same(v[0]))
    elif c in('check','split'): [globals()[c](n) for n in v]
    elif c=='queue': queue(v)
    else: sys.exit(__doc__)
