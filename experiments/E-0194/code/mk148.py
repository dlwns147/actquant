"""mk148.py (host or container): arm JI (kind HjI, driver joint148.py; partner p75) on the items, seeds, order and limits of step 144; formulas, checks and paths of mk144.py (imported, not edited). Class a = N4, b = N8
  JI = JK's block widths at every token, the state converted at JS's token; bytes = JK's, less 7,600,384 between JS's and JK's conversion
  go a|b    bd44cJK_KK -> bd48cJI_KK, every ledger walked first      smoke   s148 (joint148.py, 6 rows) and s148k (joint144.py, the JI rows as JK)      ledger   the driver's Row against the formulas
  check [K | H] SPEC..   bytes, blocks at 4 / 3 / 2 bit and the conversion against the formula at every token; bd48 parts also against JK (widths, bytes) and JS (token of the conversion) as they ran, where on file      same   the smoke runs against each other
  end | end1 | grade | grade1 aJI (bJI)   as mk144.py -> e35_d48ARM(1), results/pu_d48ARM(1)_*. Prints no score"""
import json,os,sys,glob,inspect
import mk144 as Z
M,K,R,E,Y=Z.M,Z.K,Z.R,Z.E,Z.Y;PB,UB,WIN,blk,up,rd,kd,sx,b8,b4,b2=Z.PB,Z.UB,Z.WIN,Z.blk,Z.up,Z.rd,Z.kd,Z.sx,Z.b8,Z.b4,Z.b2;s0=Z.simJ;GAP=UB-PB
def simJ(k,p,end,m):
    """HjI: widths of HjK, state of HjS, bytes of the two together"""
    if k!='HjI': return s0(k,p,end,m)
    F,G=(s0(q,p,end,m) for q in('HjK','HjS'));o={}
    for n in F:
        if F[n] is None or G[n] is None: o[n]=None;continue
        w=F[n][0];s=(UB if G[n][2] else PB)+WIN+w[0]*b8+w[1]*b4+w[2]*b2;assert s==F[n][1]-GAP*(F[n][2]-G[n][2]) and F[n][2]>=G[n][2];o[n]=(w,s,G[n][2])
    return o
Z.simJ=simJ
def go(c):
    g=dict(state=[],idle=[],b=[]);N=[];same=0
    for f in sorted(glob.glob(R+f'bd44{c}JK_[0-9][0-9].json')):
        d=json.load(open(f));O=[];T=rd(os.path.basename(f)[:-5].replace('JK','JS'))['rows'];assert [(x['group'],x['seed'],x['prompt_ids'],x['meta']['M']) for x in T]==[(x['group'],x['seed'],x['prompt_ids'],x['meta']['M']) for x in d['rows']]
        for x in d['rows']:
            p=len(x['prompt_ids']);m=x['meta'];assert kd(x)=='HjK' and not x['hist'] and x['rid'][:-1]==f"{x['group']}_44{c}JK";a=(p,p+x['n_end'],m['M']);F,G,H=(simJ(k,*a) for k in('HjI','HjK','HjS'));assert None not in F.values(),(x['rid'],p);s,t=sx(F),sx(G);assert s==sx(H)>0 and t>=s and s==next(n for n,v in G.items() if v[0][1])
            assert all(F[n][0]==G[n][0] and F[n][1]==G[n][1]-GAP*(s<=n<t)<=m['M'] and (n>=s or F[n]==G[n]==H[n]) for n in F);g['state'].append(s-p);g['idle'].append(t-s);g['b'].append(blk(s))
            O.append(dict(x,rid=f"{x['group']}_48{c}JI{x['rid'][-1]}",meta=dict(m,arm=f'd48{c}JI',j='HjI')))
        json.dump(dict(Z.head(),rows=O),open(R+f"bd48{c}JI_{os.path.basename(f)[-7:-5]}.json",'w'));N.append(len(O))
    assert N;print(f'bd48{c}JI_00..{len(N)-1:02d} rows',N,"every text fits at every token, widths = JK's, bytes <= JK's | written tokens at the conversion (= JS's = JK's first lowering)",M.rng(g['state']),'| KV blocks then',M.rng(g['b']),f'| tokens for which {GAP} B lie idle (to JK\'s conversion)',M.rng(g['idle']))
def smoke():
    s=rd('s140H')['rows'][0];p=len(s['prompt_ids']);c1=UB+WIN+100000;c2=UB+WIN+3*b4+1000;g=lambda i,k,m,n=1200:dict(s,rid=f'{i}_{k}',n_end=n,meta=dict(s['meta'],arm='s'+k,j=k,M=m,last=p+n))
    A=[('HjI',c2),('HjS',c2),('HjK',c2),('HjI',c1),('HjS',c1),('HjK',c1)]
    for n,q in(('s148',lambda k:k),('s148k',lambda k:'HjK' if k=='HjI' else k)): json.dump(dict(Z.head(),rows=[g(i,q(a[0]),*a[1:]) for i,a in enumerate(A)]),open(R+n+'.json','w'))
    for x in rd('s148')['rows']:
        F=simJ(kd(x),p,p+x['n_end'],x['meta']['M']);assert None not in F.values();L=[(n,v[0]) for n,v in F.items() if n%128==0];print(x['rid'],'limit',x['meta']['M'],'converted at',sx(F),'; blocks at 4 / 3 / 2 bit by cached tokens',' '.join(f"{n}:{'/'.join(map(str,w))}" for n,w in L))
def ledger():
    import joint148 as J;s=J.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);N={};far=con=0
    ns=dict(B2=M.B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=UB,HK=('HKs','HjS','HjK','HjI'),JT=('HjS','HjK','HjI'),PQB=K.PQ);exec(s[i:j],ns)
    for k in('HKs','HjS','HjK','HjI'):
        for p in(28,129,217,385,568,900,1543):
            for L in(1500,5120,12288):
                for x in(0,32768,1000000,3000000,9000000,15000000):
                    m=PB+WIN+x+M.B2*blk(p+L);F=simJ(k,p,p+L,m)
                    if None in F.values(): continue
                    r=ns['Row'](k,blk(p),m,p);N[k]=N.get(k,0)+1
                    for n in range(p+1,p+L+1):
                        if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
                        assert ([r.b.count(w) for w in(4,3,2)],r.now(),r.x)==F[n] and r.b==sorted(r.b),(k,p,L,x,n,F[n],r.b,r.now(),r.x)
                    assert k=='HKs' or (r.sx or -1)==sx(F)
                    if k=='HjI': con+=r.sx is not None;far+=sx(s0('HjK',p,p+L,m))>sx(F)>0
    print('Row = the formulas at every token, cases',N,'; HjI converted in',con,', before HjK in',far,'PASS');assert min(N.values())>40 and far>20
def runs(c,a):
    import numpy as np;H={}
    for f in sorted(glob.glob(E+f'd44{c}{a}_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g.replace(f'_44{c}{a}','_'):(z,i) for i,g in enumerate(z['rids'].tolist())})
    return H
def check(q,d):
    import numpy as np;t=Z.check(q,d);x=d['rows'][0]
    if x['meta']['arm'][:3]=='d48' and not x['hist']:
        c=x['meta']['arm'][3];A,B=runs(c,'JK'),runs(c,'JS');a=u=v=w=0
        for r,x in enumerate(d['rows']):
            g=f"{x['group']}_{x['rid'][-1]}";p=len(x['prompt_ids']);S=int(q['state'][r])
            if g in A:
                z,i=A[g];e=min(int(q['last'][r]),int(z['last'][i]));n=slice(p+1,e+1);k=np.arange(p+1,e+1);T=int(z['state'][i]);D=z['ledger'][i,n].astype(np.int64)-q['ledger'][r,n].astype(np.int64);assert z['M'][i]==x['meta']['M'] and z['plen'][i]==p and all((q[y][r,n]==z[y][i,n]).all() for y in('pw','n2')) and (D==GAP*((S>0)&(k>=S)&((T<0)|(k<T)))).all(),(x['rid'],'against JK as run',S,T);a+=1;u+=e-p
            if g in B:
                z,i=B[g];T=int(z['state'][i]);assert z['M'][i]==x['meta']['M'] and (S==T if min(S,T)>0 else S<0 and T<0 or int((z if S>0 else q)['last'][i if S>0 else r])<max(S,T)),(x['rid'],'conversion against JS as run',S,T);v+=1;w+=min(S,T)>0
        print(f"   against JK as it ran: {a} of {len(d['rows'])} rows on file, widths equal at all {u} common tokens, bytes less {GAP} between the two conversions and equal elsewhere; against JS: {v} rows on file, {w} converted in both, at the same token")
    return t
M.check=check
def pre(n):
    """tokens of a finished part against JS's and JK's: identical up to JI's conversion on the same card kind; told, not asserted"""
    import numpy as np;q=dict(np.load(E+n[1:]+'.jsonl.j107.npz').items());c=n[4];V=lambda f,a:{r['rid'].replace(f'_{a}','_'):list(r['gen']) for r in K.K7.slim(E+f+'.jsonl')};A=V(n[1:],f'48{c}JI')
    for a in('JS','JK'):
        o=n[1:].replace('d48','d44').replace('JI',a)
        if not os.path.exists(E+o+'.jsonl.info.json'): continue
        B=V(o,f'44{c}{a}');k=t=0;I=[json.load(open(E+f+'.jsonl.info.json')).get('gpu') for f in(n[1:],o)]
        for r,g in enumerate(q['rids'].tolist()): g=g.replace(f'_48{c}JI','_');s=int(q['state'][r]);z=(s if s>0 else 1<<30)-int(q['plen'][r]);t+=1;k+=A[g][:z]==B[g][:z]
        print(f'   tokens up to the conversion the same as {a}\'s in {k} of {t} texts; cards {I}')
def same():
    import numpy as np;G={};bad=0;X={n:rd(n)['rows'] for n in('s148','s148k')};Q={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X};P=len(X['s148'][0]['prompt_ids']);q=Q['s148']
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def say(w,ok):
        nonlocal bad
        bad+=not ok;print(w,'PASS' if ok else 'FAIL')
    f=lambda u,v:next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)))
    def eq(a,b,w,z=None):
        (g,s),(h,t)=G[a],G[b];k,l=f(g,h),f(s,t);full=z is None and (len(g)!=len(h) or len(s)!=len(t));y=min(len(g),len(h)) if z is None else z;say(f'{w}: {a} {b}: the same {k} tokens, {l} step records of {len(g)} / {len(h)}; must be the same for {y}:',not full and k>=y and l>=min(y,len(s),len(t)) and y>0)
    for i in(1,2,4,5): eq(('s148',i),('s148k',i),f"{kd(X['s148'][i])} in this driver = joint144.py")
    for i in(0,3):
        M_=X['s148'][i]['meta']['M'];F,S,T=(simJ(k,P,P+1200,M_) for k in('HjI','HjS','HjK'));s,t=int(q['state'][i]),int(q['state'][i+2]);z=next(n for n in S if S[n][0]!=T[n][0]);la=[int(q['last'][i+k]) for k in(0,1,2)]
        say(f'row {i}: JI converted at {s} = JS at {int(q["state"][i+1])} = the formula {sx(S)}; JK at {t}; JK\'s and JS\'s KV differ from {z} on:',s==int(q['state'][i+1])==sx(S)==z and t==sx(T))
        n=slice(P+1,min(la[0],la[2])+1);k=np.arange(n.start,n.stop);D=q['ledger'][i+2,n].astype(np.int64)-q['ledger'][i,n].astype(np.int64);say(f'   JI and JK at {len(k)} common tokens: widths equal, bytes less {GAP} for {int((D>0).sum())} of them, never more:',(q['pw'][i,n]==q['pw'][i+2,n]).all() and (D==GAP*((k>=s)&(k<t))).all() and min(la[0],la[2])>t)
        eq(('s148',i),('s148',i+1),'JI = JS up to the first token where the KV of JK and JS differ',z-P);eq(('s148',i),('s148',i+2),'JI = JK up to JI\'s conversion',s-P)
    eq(('s148',3),('s148',5),'where JK converts at the same token (no block fits beside 8 bit) JI = JK throughout')
    a,b=G['s148',0],G['s148',2];k=f(a[1],b[1]);say(f'row 0 leaves JK after its conversion (first other step record {k}, conversion after {int(q["state"][0])-P}): the arm does something:',int(q['state'][0])-P<=k<min(len(a[1]),len(b[1])))
    L=open(E[:-len('E-0194/b/')]+'E-0191/logs/s148.log').read().splitlines();n={i:sum(l.startswith(f'[j107] row {i} ') and 'state converted at' in l for l in L) for i in range(6)};say(f'conversions a row {n}',n=={i:1 for i in range(6)});sys.exit(bool(bad))
def old(f):
    """mk144's function with the names of this step"""
    s=inspect.getsource(getattr(Z,f)).replace('d44','d48').replace('mk144.py','mk148.py').replace('run144.sh','run148.sh');assert s.count('d48')>=2;ns=dict(vars(Z));exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        if v[0] in('K','H'): Z.RV[0]=v.pop(0)
        for n in v:
            b0=bad
            try: k=check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
            if n[:4]=='bd48' and bad==b0: pre(n)
        sys.exit(bad)
    assert w not in('end','end1','grade','grade1') or v[0] in('aJI','bJI'),v
    dict(go=go,smoke=smoke,ledger=ledger,same=same,end=lambda a:old('end')(a),end1=lambda a:old('end')(a,True),grade=lambda a:old('grade')(a),grade1=lambda a:old('grade')(a,True))[w](*v)
