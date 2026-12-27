"""mk152.py (host or container): step 152, arm JL (kind HjL, driver joint152.py; partner p78) on the items, seeds, order, batches and limits of step 144; copy of mk148.py. go a|b  smoke (s152, s152k)  ledger  check SPEC..  same  end|grade bJL. Prints no score"""
import json,os,sys,glob,inspect
import mk144 as Z
M,K,R,E,Y=Z.M,Z.K,Z.R,Z.E,Z.Y;PB,UB,WIN,blk,up,rd,kd,sx,b8,b4,b2=Z.PB,Z.UB,Z.WIN,Z.blk,Z.up,Z.rd,Z.kd,Z.sx,Z.b8,Z.b4,Z.b2;s0=Z.simJ;GAP=UB-PB
def simJ(k,p,end,m):
    """HjL: as HjK while a block is left at 4 bit; then blocks 3 > 2 beside the 8-bit state; state to plan2 when all are at 2 bit and it does not fit; blocks written later at 3 bit, lowered oldest first"""
    if k!='HjL': return s0(k,p,end,m)
    C,c=m-UB-WIN,m-PB-WIN;o={};z=None
    for n in range(p+1,end+1):
        t=blk(n);k4,k3,h=up(t*b8-C,b8-b4),up(t*b4-C,b4-b2),z is None
        if h and k4<=t and C>=0: w=[t-k4,k4,0]
        elif h and k3<=t and C>=0: w=[0,t-k3,k3]
        else:
            if h: z=t;h=False
            k2=max(z,up(t*b4-c,b4-b2));w=[0,t-k2,k2]
        s=(UB if h else PB)+WIN+w[0]*b8+w[1]*b4+w[2]*b2;o[n]=(w,s,h) if min(w)>=0 and s<=m else None
        if t==blk(p) and o[n] and not(h and w[0]==t): o[n]=None
    return o
Z.simJ=simJ
def go(c):
    g=dict(state=[],later=[],b=[]);N=[]
    for f in sorted(glob.glob(R+f'bd44{c}JK_[0-9][0-9].json')):
        d=json.load(open(f));O=[]
        for x in d['rows']:
            p=len(x['prompt_ids']);m=x['meta'];assert kd(x)=='HjK' and not x['hist'] and x['rid'][:-1]==f"{x['group']}_44{c}JK";a=(p,p+x['n_end'],m['M']);F,G=(simJ(k,*a) for k in('HjL','HjK'));assert None not in F.values(),(x['rid'],p);s,t=sx(F),sx(G);assert t>0 and (s>t or s<0) and all(F[n]==G[n] for n in F if n<t) and all(v[1]<=m['M'] for v in F.values())
            g['state'].append(s-p if s>0 else 0);g['later'].append((s if s>0 else p+x['n_end'])-t);g['b'].append(blk(t));O.append(dict(x,rid=f"{x['group']}_52{c}JL{x['rid'][-1]}",meta=dict(m,label='step152',arm=f'd52{c}JL',j='HjL')))
        json.dump(dict(Z.head(),rows=O),open(R+f"bd52{c}JL_{os.path.basename(f)[-7:-5]}.json",'w'));N.append(len(O))
    assert N;print(f'bd52{c}JL_00..{len(N)-1:02d} rows',N,"every text fits at every token, widths and bytes = JK's up to JK's conversion | written tokens at JL's conversion (0 = none by the limit)",M.rng(g['state']),'| tokens the 8-bit state lives longer than in JK',M.rng(g['later']))
def smoke():
    s=rd('s140H')['rows'][0];p=len(s['prompt_ids']);c1=UB+WIN+100000;c2=UB+WIN+3*b4+1000;g=lambda i,k,m,n=1200:dict(s,rid=f'{i}_{k}',n_end=n,meta=dict(s['meta'],arm='s'+k,j=k,M=m,last=p+n))
    A=[('HjL',c2),('HjS',c2),('HjK',c2),('HjL',c1),('HjS',c1),('HjK',c1)]
    for n,q in(('s152',lambda k:k),('s152k',lambda k:'HjK' if k=='HjL' else k)): json.dump(dict(Z.head(),rows=[g(i,q(a[0]),*a[1:]) for i,a in enumerate(A)]),open(R+n+'.json','w'))
    for x in rd('s152')['rows']:
        F=simJ(kd(x),p,p+x['n_end'],x['meta']['M']);assert None not in F.values();L=[(n,v[0]) for n,v in F.items() if n%128==0];print(x['rid'],'limit',x['meta']['M'],'converted at',sx(F),'; blocks at 4 / 3 / 2 bit by cached tokens',' '.join(f"{n}:{'/'.join(map(str,w))}" for n,w in L))
def ledger():
    import joint152 as J;s=J.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);N={};far=con=0
    ns=dict(B2=M.B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=UB,HK=('HKs','HjS','HjK','HjL'),JT=('HjS','HjK','HjL'),PQB=K.PQ);exec(s[i:j],ns)
    for k in('HKs','HjS','HjK','HjL'):
        for p in(28,129,217,385,568,900,1543):
            for L in(1500,5120,12288):
                for x in(0,32768,1000000,3000000,9000000,15000000):
                    m=PB+WIN+x+M.B2*blk(p+L);F=simJ(k,p,p+L,m)
                    if None in F.values(): continue
                    r=ns['Row'](k,blk(p),m,p);N[k]=N.get(k,0)+1
                    for n in range(p+1,p+L+1):
                        if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
                        assert ([r.b.count(w) for w in(4,3,2)],r.now(),r.x)==F[n] and (k=='HjL' or r.b==sorted(r.b)),(k,p,L,x,n,F[n],r.b,r.now(),r.x)
                    assert k=='HKs' or (r.sx or -1)==sx(F)
                    if k=='HjL': con+=r.sx is not None;far+=0<sx(s0('HjK',p,p+L,m))<sx(F)
    print('Row = the formulas at every token, cases',N,'; HjL converted in',con,', after HjK in',far,'PASS');assert min(N.values())>40 and far>20
def runs(c,a):
    import numpy as np;H={}
    for f in sorted(glob.glob(E+f'd44{c}{a}_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g.replace(f'_44{c}{a}','_'):(z,i) for i,g in enumerate(z['rids'].tolist())})
    return H
def check(q,d):
    import numpy as np;t=Z.check(q,d);x=d['rows'][0]
    if x['meta']['arm'][:3]=='d52' and not x['hist']:
        A=runs(x['meta']['arm'][3],'JK');a=u=0
        for r,x in enumerate(d['rows']):
            g=f"{x['group']}_{x['rid'][-1]}";p=len(x['prompt_ids'])
            if g not in A: continue
            z,i=A[g];T=int(z['state'][i]);e=min(int(q['last'][r]),int(z['last'][i]),T-1 if T>0 else 1<<30);n=slice(p+1,e+1);assert z['M'][i]==x['meta']['M'] and z['plen'][i]==p and all((q[y][r,n]==z[y][i,n]).all() for y in('pw','n2','ledger')),(x['rid'],'against JK as run before its conversion');a+=1;u+=e-p
        print(f"   against JK as it ran: {a} of {len(d['rows'])} rows on file, widths and bytes equal at all {u} common tokens before JK's conversion")
    return t
M.check=check
def pre(n):
    """tokens of a finished part against JK's: identical up to JK's conversion on the same card kind; told, not asserted"""
    import numpy as np;c=n[4];V=lambda f,a:{r['rid'].replace(f'_{a}','_'):list(r['gen']) for r in K.K7.slim(E+f+'.jsonl')};o=n[1:].replace('d52','d44').replace('JL','JK')
    if not os.path.exists(E+o+'.jsonl.info.json'): return
    A,B=V(n[1:],f'52{c}JL'),V(o,f'44{c}JK');z=dict(np.load(E+o+'.jsonl.j107.npz').items());k=t=w=0
    for r,g in enumerate(z['rids'].tolist()): g=g.replace(f'_44{c}JK','_');s=int(z['state'][r]);y=(s if s>0 else 1<<30)-int(z['plen'][r]);t+=1;k+=A[g][:y]==B[g][:y];w+=A[g]==B[g]
    print(f"   tokens up to JK's conversion the same as JK's in {k} of {t} texts (whole text the same in {w}); cards {[json.load(open(E+f+'.jsonl.info.json')).get('gpu') for f in(n[1:],o)]}")
def same():
    import numpy as np;G={};bad=0;X={n:rd(n)['rows'] for n in('s152','s152k')};Q={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X};P=len(X['s152'][0]['prompt_ids']);q=Q['s152']
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def say(w,ok):
        nonlocal bad
        bad+=not ok;print(w,'PASS' if ok else 'FAIL')
    f=lambda u,v:next((i for i in range(min(len(u),len(v))) if u[i]!=v[i]),min(len(u),len(v)))
    def eq(a,b,w,z=None):
        (g,s),(h,t)=G[a],G[b];k,l=f(g,h),f(s,t);full=z is None and (len(g)!=len(h) or len(s)!=len(t));y=min(len(g),len(h)) if z is None else z;say(f'{w}: {a} {b}: the same {k} tokens, {l} step records of {len(g)} / {len(h)}; must be the same for {y}:',not full and k>=y and l>=min(y,len(s),len(t)) and y>0)
    for i in(1,2,4,5): eq(('s152',i),('s152k',i),f"{kd(X['s152'][i])} in this driver = joint144.py")
    for i in(0,3):
        M_=X['s152'][i]['meta']['M'];F,T=(simJ(k,P,P+1200,M_) for k in('HjL','HjK'));s,t=int(q['state'][i]),int(q['state'][i+2]);say(f'row {i}: JL converted at {s} = the formula {sx(F)}; JK at {t}, never before JK:',s==sx(F) and t==sx(T) and (s<0 or s>=t));e=next(n for n in F if F[n]!=T[n])-P
        eq(('s152',i),('s152',i+2),f'JL = JK up to the first other width at {e+P} cached tokens',e)
    n={k:(q['pw'][0]>0)[:,k].sum() for k in range(3)};two=(q['pw'][0][:,2]>0)&(np.arange(q['pw'].shape[1])<(int(q['state'][0]) if q['state'][0]>0 else 1<<30));say(f"row 0: tokens with a 2-bit block beside the 8-bit state {int(two.sum())}: the arm does something:",two.sum()>0)
    L=open(E[:-len('E-0194/b/')]+'E-0191/logs/s152.log').read().splitlines();n={i:sum(l.startswith(f'[j107] row {i} ') and 'state converted at' in l for l in L) for i in range(6)};say(f'conversions a row {n}',n=={i:int(q['state'][i]>0) for i in range(6)});sys.exit(bool(bad))
def old(f):
    """mk144's function with the names of this step"""
    s=inspect.getsource(getattr(Z,f)).replace('d44','d52').replace('mk144.py','mk152.py').replace('run144.sh','run152.sh');assert s.count('d52')>=2;ns=dict(vars(Z));exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        if v[0] in('K','H'): Z.RV[0]=v.pop(0)
        for n in v:
            b0=bad
            try: k=check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
            if n[:4]=='bd52' and bad==b0: pre(n)
        sys.exit(bad)
    assert w not in('end','end1','grade','grade1') or v[0] in('aJL','bJL'),v
    dict(go=go,smoke=smoke,ledger=ledger,same=same,end=lambda a:old('end')(a),end1=lambda a:old('end')(a,True),grade=lambda a:old('grade')(a),grade1=lambda a:old('grade')(a,True))[w](*v)
