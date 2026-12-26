"""mk145.py (host or container): arm JR (kind HjR, driver joint145.py) on the items, seeds, order and limits of step 144; formulas, checks and paths of mk144.py (imported, not edited). Class a = N4, b = N8
  go a|b    bd44cJK_KK -> bd45cJR_KK, every ledger walked first      smoke   s145 (joint145.py, 6 rows) and s145k (joint144.py, the JR rows as JK)      ledger   the driver's Row against the formulas
  check [K | H] SPEC..   bytes, blocks at 4 / 3 / 2 bit and the conversion against the formula at every token; bd45 parts also against arm JK as it ran, where on file      same   the smoke runs against each other
  end | end1 | grade | grade1 aJR (bJR)   as mk144.py -> e35_d45ARM(1), results/pu_d45ARM(1)_*. Prints no score"""
import json,os,sys,glob,inspect
import mk144 as Z
M,K,R,E,Y=Z.M,Z.K,Z.R,Z.E,Z.Y;PB,UB,WIN,blk,up,rd,kd,sx,b8,b4,b2=Z.PB,Z.UB,Z.WIN,Z.blk,Z.up,Z.rd,Z.kd,Z.sx,Z.b8,Z.b4,Z.b2;s0=Z.simJ
def simJ(k,p,end,m):
    """HjR: HjK to the conversion at n0; after it the t0 blocks held then are at 3 bit at most, and the oldest of the rest go 4 > 3 as far as needed; when all are at 3 and do not fit, 3 > 2"""
    if k!='HjR': return s0(k,p,end,m)
    F=s0('HjK',p,end,m)
    if None in F.values() or sx(F)<0: return F
    n0=sx(F)
    c=m-PB-WIN;t0=blk(n0)
    for n in range(n0,end+1):
        t=blk(n);k=max(t0,up(t*b8-c,b8-b4))
        if k<t: w=[t-k,k,0]
        else: k=up(t*b4-c,b4-b2);w=[0,t-k,k]
        s=PB+WIN+w[0]*b8+w[1]*b4+w[2]*b2;F[n]=(w,s,False) if min(w)>=0 and s<=m else None
    assert F[n0]==s0('HjK',p,n0,m)[n0],'the conversion itself differs';return F
Z.simJ=simJ
def go(c):
    g=dict(state=[],b8=[],again=[],two=[],twoK=[]);N=[];mx=[]
    for f in sorted(glob.glob(R+f'bd44{c}JK_[0-9][0-9].json')):
        d=json.load(open(f));O=[]
        for x in d['rows']:
            p=len(x['prompt_ids']);m=x['meta'];assert kd(x)=='HjK' and not x['hist'] and x['rid'][:-1]==f"{x['group']}_44{c}JK";F=simJ('HjR',p,p+x['n_end'],m['M']);G=s0('HjK',p,p+x['n_end'],m['M']);assert None not in F.values(),(x['rid'],p);s=sx(F);assert s==sx(G)>0 and all(F[n]==G[n] for n in F if n<=s)
            g['state'].append(s-p);g['b8'].append(max(v[0][0] for n,v in F.items() if n>s));l=[n for n in F if n>s and F[n][0][0]<F[n-1][0][0]];g['again'].append(l[0]-p if l else 0);mx.append(max(v[1] for v in F.values())/m['M'])
            for q,H in(('two',F),('twoK',G)): g[q].append(next((n-p for n,v in H.items() if v[0][2]),0))
            O.append(dict(x,rid=f"{x['group']}_45{c}JR{x['rid'][-1]}",meta=dict(m,arm=f'd45{c}JR',j='HjR')))
        json.dump(dict(Z.head(),rows=O),open(R+f"bd45{c}JR_{os.path.basename(f)[-7:-5]}.json",'w'));N.append(len(O))
    assert N;print(f'bd45{c}JR_00..{len(N)-1:02d} rows',N,f'every text fits at every token (largest share of the limit {max(mx):.4f}) | written tokens at the conversion (= JK\'s)',M.rng(g['state']),'| most 4-bit blocks held after it',M.rng(g['b8']),'| first 4 > 3 after it',M.rng(g['again']),'| first 2-bit block',M.rng(g['two']),"| JK's",M.rng(g['twoK']))
def smoke():
    s=rd('s140H')['rows'][0];p=len(s['prompt_ids']);c1=UB+WIN+100000;c2=UB+WIN+3*b4+1000;c3=PB+WIN+4*b2+1000;g=lambda i,k,m,n=1200:dict(s,rid=f'{i}_{k}',n_end=n,meta=dict(s['meta'],arm='s'+k,j=k,M=m,last=p+n))
    A=[('HjK',c1),('HjR',c1),('HjK',c2),('HjR',c2),('HKs',c3,500),('HjS',c1)]
    for n,q in(('s145',lambda k:k),('s145k',lambda k:'HjK' if k=='HjR' else k)): json.dump(dict(Z.head(),rows=[g(i,q(a[0]),*a[1:]) for i,a in enumerate(A)]),open(R+n+'.json','w'))
    for x in rd('s145')['rows']:
        F=simJ(kd(x),p,p+x['n_end'],x['meta']['M']);assert None not in F.values();L=[(n,v[0]) for n,v in F.items() if n%128==0];print(x['rid'],'limit',x['meta']['M'],'converted at',sx(F) if kd(x)!='HKs' else '-','; blocks at 4 / 3 / 2 bit by cached tokens',' '.join(f"{n}:{'/'.join(map(str,w))}" for n,w in L))
def ledger():
    import joint145 as J;s=J.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);N={};two=again=0
    ns=dict(B2=M.B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=UB,HK=('HKs','HjS','HjK','HjR'),JT=('HjS','HjK','HjR'),PQB=K.PQ);exec(s[i:j],ns)
    for k in('HKs','HjS','HjK','HjR'):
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
                    if k=='HjR' and r.sx: again+=any(F[n][0][0] for n in F if n>r.sx);two+=F[p+L][0][2]>0
    print('Row = the formulas at every token, cases',N,'; HjR with 4-bit blocks again after the conversion',again,', and at 2 bit later',two,'PASS');assert min(N.values())>40 and two>20<again
def check(q,d):
    import numpy as np;t=Z.check(q,d);x=d['rows'][0]
    if x['meta']['arm'][:3]=='d45' and not x['hist']:
        c=x['meta']['arm'][3];H={}
        for f in sorted(glob.glob(E+f'd44{c}JK_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g:(z,i) for i,g in enumerate(z['rids'].tolist())})
        a=u=v=0
        for r,x in enumerate(d['rows']):
            g=f"{x['group']}_44{c}JK{x['rid'][-1]}"
            if g not in H: continue
            z,i=H[g];p=len(x['prompt_ids']);S=int(q['state'][r]);T=int(z['state'][i]);e=min(int(q['last'][r]),int(z['last'][i]),*[y for y in(S,T) if y>0]);n=slice(p+1,e+1);assert z['M'][i]==x['meta']['M'] and (S==T or min(S,T)<0) and all((q[w][r,n]==z[w][i,n]).all() for w in('pw','ledger','n2')),(x['rid'],'before the conversion against JK as run',S,T);a+=1;u+=e-p;v+=S>0
        print(f"   against arm JK as it ran: {a} of {len(d['rows'])} rows on file, bytes and widths equal at all {u} common tokens up to and including the conversion; {v} rows converted")
    return t
M.check=check
def pre(n):
    """tokens of a finished part against arm JK's: identical up to the conversion on the same card kind; told, not asserted"""
    import numpy as np;q=dict(np.load(E+n[1:]+'.jsonl.j107.npz').items());o=n[1:].replace('d45','d44').replace('JR','JK');A,B=({r['rid'].replace('_45','_44').replace('JR','JK'):list(r['gen']) for r in K.K7.slim(E+f+'.jsonl')} for f in(n[1:],o));k=t=0;I=[json.load(open(E+f+'.jsonl.info.json')).get('gpu') for f in(n[1:],o)]
    for r,g in enumerate(q['rids'].tolist()):
        g=g.replace('_45','_44').replace('JR','JK');s=int(q['state'][r]);z=(s if s>0 else 1<<30)-int(q['plen'][r]);a,b=A[g][:z],B[g][:z];t+=1;k+=a==b
    print(f'   tokens up to the conversion the same as arm JK\'s in {k} of {t} texts; cards {I}')
def same():
    import numpy as np;G={};bad=0;X={n:rd(n)['rows'] for n in('s145','s145k')};Q={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X};P=len(X['s145'][0]['prompt_ids'])
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def eq(a,b,w,z=None):
        nonlocal bad
        (g,s),(h,t)=G[a],G[b];f=lambda u,v:next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)));k,l=f(g,h),f(s,t);full=z is None and (len(g)!=len(h) or len(s)!=len(t));y=min(len(g),len(h)) if z is None else min(z,len(g),len(h));ok=not full and k>=y and l>=min(y,len(s),len(t)) and y>0;bad+=not ok;print(f'{w}: {a} {b}: the same {k} tokens, {l} step records of {len(g)} / {len(h)}; must be the same for {y}:','PASS' if ok else 'FAIL')
    for i in(0,2,4,5): eq(('s145',i),('s145k',i),f"{kd(X['s145'][i])} in this driver = joint144.py")
    q=Q['s145']
    for i,j in((1,0),(3,2)):
        x=X['s145'][i];F=simJ('HjR',P,P+x['n_end'],x['meta']['M']);s=int(q['state'][i]);eq(('s145',i),('s145',j),f'JR = JK up to the conversion at {s} cached tokens',s-P);n=slice(P+1,s+1);la=min(int(q['last'][i]),int(q['last'][j]));m=next(n for n in F if n>s and F[n][0][0]);ok=s==int(q['state'][j])==sx(F) and (q['pw'][i,n]==q['pw'][j,n]).all() and (q['ledger'][i,n]==q['ledger'][j,n]).all() and la>m and q['pw'][i,m,0]>0==q['pw'][j,m,0];bad+=not ok;print(f'   bytes and widths equal up to it; from {m} on JR holds 4-bit blocks and JK none:','PASS' if ok else 'FAIL')
    la=int(q['last'][1]);w=q['pw'][1,P+1:la+1,:3];ok=w[-1,0]==0 and w[-1,2]>0;bad+=not ok;print('JR row 1 passed 4 > 3 and 3 > 2 after the conversion, blocks at the end',w[-1].tolist(),'PASS' if ok else f'FAIL (text ended at {la})')
    L=open(E[:-len('E-0194/b/')]+'E-0191/logs/s145.log').read().splitlines();n={i:sum(l.startswith(f'[j107] row {i} ') and 'state converted at' in l for l in L) for i in range(6)};ok=n=={i:int(i!=4) for i in range(6)};bad+=not ok;print('conversions a row',n,'PASS' if ok else 'FAIL');sys.exit(bool(bad))
def old(f):
    """mk144's function with the names of this step"""
    s=inspect.getsource(getattr(Z,f)).replace('d44','d45').replace('mk144.py','mk145.py').replace('run144.sh','run145.sh');assert s.count('d45')>=2;ns=dict(vars(Z));exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        if v[0] in('K','H'): Z.RV[0]=v.pop(0)
        for n in v:
            try: k=check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
            if n[:4]=='bd45' and not bad and os.path.exists(E+n[1:].replace('d45','d44').replace('JR','JK')+'.jsonl.info.json'): pre(n)
        sys.exit(bad)
    dict(go=go,smoke=smoke,ledger=ledger,same=same,end=lambda a:old('end')(a),end1=lambda a:old('end')(a,True),grade=lambda a:old('grade')(a),grade1=lambda a:old('grade')(a,True))[w](*v)
