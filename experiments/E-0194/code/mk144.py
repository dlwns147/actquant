"""mk144.py (host or container; python3): step 144, joint arms at equal memory = arm H (E-0198/code/mk140h.py, joint140h.py: KV 4 > 3 > 2 bit, oldest first) with the state first at U8 + U8h, once to HX1017 + HX1017_u2. Driver joint144.py. Arms: JS (kind HjS), JK (HjK); class a = N4, b = N8
  go a|b    bd40cH_KK -> bd44cJS_KK, bd44cJK_KK: same items, seeds, order, limits; walks every ledger by the closed formula first
  smoke     s144 (joint144.py), s144r (ref144.py: arm H's driver, no limit, state U8 + U8h throughout), s144h (joint140h.py, HX1017): one text, 6 rows a run
  ledger    the driver's Row against the formulas on many prompts and limits (torch free)
  check [K | H] SPEC..   OUT.j107.npz against the formulas at every token: bytes, blocks at 4 / 3 / 2 bit, token of the state's conversion; JS also against the rival's own j107.npz: K (arm H's specs run again on L40S, track kv; default), for texts not on file there H, told as such
  same      reads the three smoke runs against each other
  end ARM | end1 ARM   (aJS aJK bJS bJK; 1 = seed 1 only): texts that ended inside the thinking, end token -> </think> -> e35_d44ARM(1)
  grade ARM | grade1 ARM   container, CPU: grade140.py / grade140s.py with these names -> E-0194/b/results/pu_d44ARM(1)_{math,zebra}.jsonl. Prints no score"""
import json,os,sys,glob
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(os.path.normpath(os.path.join(HERE,'..','..','E-0198','code')))
import mk140h as Y
M=Y.M;K,R,E=M.K,M.R,M.E;PB,WIN,blk,UB=M.PB,M.WIN,M.blk,M.U.UB;KIND=dict(JS='HjS',JK='HjK');b8,b4,b2=(Y.B('H',w) for w in(4,3,2));up=lambda x,y:max(0,-(-x//y));rd=Y.rd;assert (UB,PB)==(14598240,6997856)
def simJ(kd,p,end,m):
    """{n: ([blocks at 4, 3, 2 bit], bytes, state still at 8 bit)} or None where nothing fits. HjS: 8 bit while every block fits at 4 bit beside it, then arm H. HjK: 8 bit while every block fits at 3 bit beside it; then blocks at 3 bit, then 2"""
    if kd=='HKs': return {n:v and (*v,False) for n,v in Y.simH('H',p,end,m).items()}
    H=Y.simH('H',p,end,m);C=m-UB-WIN;c=m-PB-WIN;o={}
    for n in range(p+1,end+1):
        t=blk(n);k=0
        if kd=='HjS': w=[t,0,0] if t*b8<=C else None
        else: k=up(t*b8-C,b8-b4);w=[t-k,k,0] if k<=t and C>=0 else None
        if w: s=UB;x=True
        elif kd=='HjS': o[n]=H[n] and (*H[n],False);x=None
        else: k=up(t*b4-c,b4-b2);w=[0,t-k,k];s=PB;x=False
        if w: s+=WIN+w[0]*b8+w[1]*b4+w[2]*b2;o[n]=(w,s,x) if min(w)>=0 and s<=m else None
        if t==blk(p) and o[n] and not(o[n][2] and o[n][0][0]==t): o[n]=None      # nothing is lowered before the first own block
    return o
kd=lambda x:x['meta']['j']
sx=lambda F:next((n for n,v in F.items() if not v[2]),-1)
def go(c):
    for a,k in KIND.items():
        g=dict(state=[],first3=[],first2=[],b8=[],n8=[])
        for f in sorted(glob.glob(R+f'bd40{c}H_[0-9][0-9].json')):
            n=os.path.basename(f)[:-5];d=json.load(open(f));O=[]
            for x in d['rows']:
                p=len(x['prompt_ids']);m=x['meta'];assert kd(x)=='HKs' and m['last']==p+x['n_end'] and x['rid'][:-1]==f"{x['group']}_40{c}H";F=simJ(k,p,p+x['n_end'],m['M']);assert None not in F.values(),(a,x['rid'],p,'does not fit at',[n for n,v in F.items() if v is None][:2])
                s=sx(F);g['state'].append(s-p if s>0 else 0);g['b8'].append(blk(s) if s>0 else 0)
                for q,i in(('first3',1),('first2',2)): g[q].append(next((n-p for n,v in F.items() if sum(v[0][i:])),0))
                if k=='HjS': H=Y.simH('H',p,p+x['n_end'],m['M']);assert all(v[0]==H[n][0] and (v[2] or v[1]==H[n][1]) and (not v[2] or v[1]-H[n][1]==UB-PB) for n,v in F.items())
                O.append(dict(x,rid=f"{x['group']}_44{c}{a}{x['rid'][-1]}",meta=dict(m,label='step144',arm=f'd44{c}{a}',j=k)))
            json.dump(dict(head(),rows=O),open(R+f"bd44{c}{a}_{n[-2:]}.json",'w'));g['n8'].append(len(O))
        assert g['n8'];print(f"bd44{c}{a}_00..{len(g['n8'])-1:02d} rows",g['n8'],'every text fits at every token | written tokens at the conversion of the state',M.rng(g['state']),'| KV blocks then',M.rng(g['b8']),'| first lowering to 3 bit',M.rng(g['first3']),'| to 2 bit',M.rng(g['first2']),'| widths and later bytes = arm H\'s at every token' if k=='HjS' else '')
head=lambda *_:dict(plan='U8',cmp='U8h',ub=UB,plan2='HX1017',cmp2='HX1017_u2',pb=PB,mode='gen',kv2='signed',cvt='slope')
hx=dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope')
def smoke():
    s=rd('s140H')['rows'][0];p=len(s['prompt_ids']);far=1<<40;c1=UB+WIN+100000;c2=UB+WIN+3*b4+1000;c3=PB+WIN+4*b2+1000;g=lambda i,k,m,n:dict(s,rid=f'{i}_{k}',n_end=n,meta=dict(s['meta'],arm='s'+k,j=k,M=m,last=p+n));q=lambda X,n:json.dump(dict(head() if n=='s144' else hx if n=='s144h' else dict(hx,plan='U8',cmp='U8h',real=UB),rows=X),open(R+n+'.json','w'))
    S=[g(0,'HjS',far,500),g(1,'HjS',c1,1200),g(2,'HjK',c2,1200),g(3,'HKs',c3,500),g(4,'HKs',far,500),g(5,'HjK',c1,1200)]
    for x in S: F=simJ(kd(x),p,p+x['n_end'],x['meta']['M']);assert None not in F.values(),x['rid'];v=list(F.values())[-1];print(x['rid'],'steps',x['n_end'],'limit',x['meta']['M'],'state converted at',sx(F) if kd(x)!='HKs' else '-','cached tokens; first at 3 / 2 bit',[next((n for n,v in F.items() if v[0][i]),-1) for i in(1,2)],'; at the end',v[:2])
    q(S,'s144');q([g(i,'HKs',far,500) for i in range(6)],'s144r');q([g(i,'HKs',c3 if i==3 else far,500) for i in range(6)],'s144h');print(s['group'],'prompt',p)
def ledger():
    s=open(os.path.join(HERE,'joint144.py')).read();i=s.index("HB=lambda j,w:");j=s.index("# ------",i);N=S=0;U0={}
    ns=dict(B2=M.B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=UB,HK=('HKs','HjS','HjK'),JT=('HjS','HjK'),PQB=K.PQ);exec(s[i:j],ns)
    for k in('HKs','HjS','HjK'):
        for p in(28,129,217,385,568,900,1543):
            for L in(1500,5120,12288):
                for x in(0,32768,1000000,3000000,9000000,15000000):
                    m=PB+WIN+x+M.B2*blk(p+L);F=simJ(k,p,p+L,m)
                    if None in F.values(): continue
                    r=ns['Row'](k,blk(p),m,p);N+=1
                    for n in range(p+1,p+L+1):
                        if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
                        assert ([r.b.count(w) for w in(4,3,2)],r.now(),r.x)==F[n] and r.b==sorted(r.b),(k,p,L,x,n,F[n],r.b,r.now(),r.x)
                    assert (r.sx or -1)==(sx(F) if k!='HKs' else -1);S+=r.sx is not None;U0[k]=U0.get(k,0)+1
    print('Row = the formulas at every token,',N,'cases',U0,', state converted in',S,'PASS');assert min(U0.values())>40 and S>60
RV=['K']
def check(q,d):
    import numpy as np;h=ho=nt=0;us={}
    for r,x in enumerate(d['rows']):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]);F=simJ(m['j'],p,la,m['M']);assert la>p
        for n in range(p+1,la+1): nt+=1;assert q['ledger'][r,n]==F[n][1]<=m['M'] and q['pw'][r,n].tolist()==F[n][0]+[0]*5 and q['n2'][r,n]==F[n][0][2],(x['rid'],n,int(q['ledger'][r,n]),q['pw'][r,n].tolist(),F[n])
        s=sx(F) if m['j']!='HKs' else p;assert int(q['state'][r])==s,(x['rid'],'conversion',int(q['state'][r]),s)
    a=d['rows'][0]['meta']['arm']
    if a[:3]=='d44' and kd(d['rows'][0])=='HjS' and not d['rows'][0]['hist']:      # arm H as it ran
        c=a[3];H={}
        for w in dict.fromkeys(('H',RV[0])):      # the rival's own file wins
            for f in sorted(glob.glob(E+f'd40{c}{w}_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g.replace(f'_40{c}{w}','_'):(z,i,w) for i,g in enumerate(z['rids'].tolist())})
        for r,x in enumerate(d['rows']):
            g=f"{x['group']}_{x['rid'][-1]}"
            if g not in H: ho+=1;continue
            z,i,w=H[g];us[w]=us.get(w,0)+1;p=len(x['prompt_ids']);n=slice(p+1,min(int(q['last'][r]),int(z['last'][i]))+1);t=int(q['state'][r]);D=q['ledger'][r,n]-z['ledger'][i,n];w0,w=w,np.arange(n.start,n.stop);assert z['plen'][i]==p and z['M'][i]==x['meta']['M'] and (q['pw'][r,n]==z['pw'][i,n]).all() and (D==np.where((t<0)|(w<t),UB-PB,0)).all(),(x['rid'],'against arm '+w0+' as run');h+=len(w)
        print(f"   against the rival as it ran, rows by arm {us}{' (H = other card kind, bytes and widths do not depend on it)' if 'H' in us and RV[0]!='H' else ''}: {h} common tokens: widths equal at every token, bytes + {UB-PB} before the conversion and equal after it"+(f'; {ho} rows on file in neither' if ho else ''))
    return nt
M.check=check
def same():
    import numpy as np;G={};bad=0;X={n:rd(n)['rows'] for n in('s144','s144r','s144h')};Q={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X};P=len(X['s144'][0]['prompt_ids'])
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def eq(a,b,w,z=None):
        nonlocal bad
        (g,s),(h,t)=G[a],G[b];n=min(len(g),len(h));k=next((i for i in range(n) if g[i]!=h[i]),n);l=next((i for i in range(min(k,len(s),len(t))) if s[i]!=t[i]),min(k,len(s),len(t)));z=n if z is None else min(n,z);ok=k>=z and l>=min(z,len(s),len(t)) and z>0;bad+=not ok;print(f'{w}: {a} {b}: the same {k} tokens, {l} step records of {len(g)} / {len(h)}; must be the same for {z}:','PASS' if ok else 'FAIL')
    eq(('s144',0),('s144r',0),'JS under no limit = arm H\'s driver with the state at U8 + U8h throughout')
    for i in(3,4): eq(('s144',i),('s144h',i),'arm H in this driver = joint140h.py')
    F={i:simJ(kd(x),P,P+x['n_end'],x['meta']['M']) for i,x in enumerate(X['s144'])}
    for i in(1,2,5): z=next(n for n,v in F[i].items() if not v[2] or v[0][1]);eq(('s144',i),('s144',0),f'nothing differs before the first change at {z} cached tokens',z-P)
    q=Q['s144'];x=X['s144'][1];H=Y.simH('H',P,int(q['last'][1]),x['meta']['M']);s=int(q['state'][1]);ok=s==next(n for n,v in F[1].items() if not v[2]) and all(q['pw'][1,n].tolist()[:3]==H[n][0] and (n<s or q['ledger'][1,n]==H[n][1]) for n in H);bad+=not ok;print(f'JS after its forced conversion at {s}: widths and bytes of arm H under the same limit at all {len(H)} tokens:','PASS' if ok else 'FAIL')
    L=open(E[:-len('E-0194/b/')]+'E-0191/logs/s144.log').read();n={i:L.count(f'row {i} {i}_') and sum(l.startswith(f'[j107] row {i} ') and 'state converted at' in l for l in L.splitlines()) for i in range(6)};want={i:int(kd(x)!='HKs' and int(q['state'][i])>0) for i,x in enumerate(X['s144'])};ok=n==want and sum(want.values())==3;bad+=not ok;print('conversions a row',n,'PASS' if ok else 'FAIL')
    z=np.load(E+'s144.jsonl.ph.npz')['s'];y=np.load(E+'s144r.jsonl.ph.npz')['s'];h=(z[...,0]/z[...,1].clip(1e-300));ok=(z[0]==y[0]).all() and all((z[i]==z[0]).all() for i in(1,2,5)) and (z[3]==z[4]).all() and not (z[3]==z[0]).all();bad+=not ok;print(f'prompt encodes: slope, mean over heads, J rows {h[0].mean():.4f}, H rows {h[3].mean():.4f}; J rows = the reference, H rows apart:','PASS' if ok else 'FAIL');sys.exit(bool(bad))
def end(a,one=False):
    o=[];N=0;TE=K.K7.TE
    for f in sorted(glob.glob(R+f"bd44{a}_{'0[0-3]' if one else '[0-9][0-9]'}.json")):
        n=os.path.basename(f)[:-5];d=json.load(open(f));h_=E+n[1:]+'.jsonl';open(h_+'.info.json');S={x['rid']:x for x in d['rows']};Z={r['rid']:r for r in K.K7.slim(h_)};assert set(Z)==set(S)
        for g,x in S.items():
            h=list(Z[g]['gen']);N+=1;assert Z[g]['stopped'] or len(h)==x['n_end']
            if not Z[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict(head(),rows=o),open(R+f"e35_d44{a}{'1' if one else ''}.json",'w'))
def grade(a,one=False):
    f='grade140s.py' if one else 'grade140.py';s=open(os.path.join(HERE,f)).read()
    for x,y in(("f'bd40{a}_","f'bd44{a}_"),("N='d40'+a","N='d44'+a")): assert s.count(x)==1,x;s=s.replace(x,y)
    s=s.replace('mk140.py end','mk144.py end').replace('end140s.py','mk144.py end1').replace('run140s.sh','run144.sh').replace('run140.sh','run144.sh');sys.argv=[f,a];sys.modules['mk140']=M;exec(compile(s,f,'exec'),dict(__name__='__main__',__file__=os.path.join(HERE,f)))
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        if v[0] in('K','H'): RV[0]=v.pop(0)
        for n in v:
            try: k=check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    dict(go=go,smoke=smoke,ledger=ledger,same=same,end=end,end1=lambda a:end(a,True),grade=grade,grade1=lambda a:grade(a,True))[w](*v)
