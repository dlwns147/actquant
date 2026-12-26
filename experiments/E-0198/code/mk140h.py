"""mk140h.py (host or container; track kv for E-0194 step 140): arm H of joint140h.py on the items, seeds and limits of mk140.py. Nothing of E-0194/code is edited.
  go c      (a | b | c) bd40cP_KK -> bd40cH_KK (HKs: 4 > 3 bit > signed 2 bit, a block at a time) after walking every ledger by the closed formula
  smoke     s140H (one text, 6 rows)      ledger: the driver's Row against the formula on many prompts and limits      check SPEC..: OUT.j107.npz against the formula at every token      same: rows of the smoke against each other
  end ARM   = mk140.py end for ARM = aH       grade ARM = grade140.py with these arms known"""
import json,os,sys,glob
HERE=os.path.dirname(os.path.abspath(__file__));L=os.path.normpath(os.path.join(HERE,'..','..','E-0194','code'));sys.path.append(L)
import mk140 as M
K,R,E=M.K,M.R,M.E;PB,WIN,B2,PQ,blk=M.PB,M.WIN,M.B2,K.PQ,M.blk;KIND=dict(H='HKs',K='HKs');B=lambda a,w:{4:8*PQ[4],3:K.B3,2:B2}[w]
def simH(a,p,end,m):
    """{n: ([blocks at 4, 3, 2 bit], bytes)}: k = 4-bit blocks that must have gone to 3; when that is all of them, c = 3-bit blocks that must have gone to 2"""
    C=m-PB-WIN;b8,b4,b2=(B(a,w) for w in(4,3,2));up=lambda x,y:max(0,-(-x//y));o={}
    for n in range(p+1,end+1):
        t=blk(n);k=up(t*b8-C,b8-b4)
        if k<t or t==0: w=[t-k,k,0]
        else: c=up(t*b4-C,b4-b2);w=[0,t-c,c]
        s=PB+WIN+w[0]*b8+w[1]*b4+w[2]*b2;o[n]=(w,s) if min(w)>=0 and s<=m and (t>blk(p) or w[0]==t) else None
    return o
old=M.sim;M.sim=lambda a,p,end,m,nb:simH(a,p,end,m) if a in KIND else old(a,p,end,m,nb);M.J.update(KIND)
rd=lambda n:json.load(open(R+n+'.json'))
def go(c):
    X=[]
    for f in sorted(glob.glob(R+f'bd40{c}P_[0-9][0-9].json')):
        n=os.path.basename(f)[:-5];d=json.load(open(f));o=rd(n.replace('P_','O_'));assert [(x['group'],x['seed'],x['meta']['M']) for x in d['rows']]==[(x['group'],x['seed'],x['meta']['M']) for x in o['rows']]
        for a in KIND:
            q=n.replace('P_',a+'_');json.dump(dict({k:v for k,v in o.items() if k!='rows'},rows=[dict(x,rid=x['rid'].replace(f'_40{c}O',f'_40{c}{a}'),meta=dict(x['meta'],arm=f'd40{c}{a}',j=KIND[a])) for x in o['rows']]),open(R+q+'.json','w'))
        X+=o['rows']
    for a in KIND:
        g=dict(first3=[],first2=[],all2=[])
        for x in X:
            p=len(x['prompt_ids']);F=simH(a,p,p+x['n_end'],x['meta']['M']);assert None not in F.values(),(a,x['rid'],p)
            for k,f in(('first3',lambda w:w[1]+w[2]),('first2',lambda w:w[2]),('all2',lambda w:w[0]+w[1]==0 and w[2])): g[k].append(next((n-p for n,v in F.items() if f(v[0])),0))
        print(f'bd40{c}{a}',len(X),'texts, fits at every token; written tokens at the first lowering to 3 bit',M.rng(g['first3']),'| to 2 bit',M.rng(g['first2']),'| all at 2 bit',M.rng(g['all2']))
def smoke():
    s=rd('s138P')['rows'][0];p=len(s['prompt_ids']);far=1<<40;c=PB+WIN+blk(p+1500)*B2;g=lambda i,a,m,n=1500:dict(s,rid=f'{i}_{KIND[a]}',n_end=n,meta=dict({k:v for k,v in s['meta'].items() if k!='pmk'},arm='s'+a,j=KIND[a],M=m,last=p+n))
    S=[g(0,'H',far),g(1,'H',c),g(2,'H',c+2*B2),g(3,'H',c+5*B2),g(4,'H',far),g(5,'H',c)]
    for x in S: F=simH(x['meta']['arm'][1],p,p+1500,x['meta']['M']);assert None not in F.values(),x['rid']
    assert all(any(v[0][i] for v in simH('H',p,p+1400,c).values()) for i in(0,1,2));json.dump(dict({k:v for k,v in rd('s138P').items() if k!='rows'},rows=S),open(R+'s140H.json','w'));print('s140H',s['group'],'prompt',p,'limit',c)
def ledger():
    s=open(os.path.join(HERE,'joint140h.py')).read();i=s.index("HB=lambda j,w:");j=s.index("# ------",i);ns=dict(B2=B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=K.XB,HK=('HKs',),PQB=PQ);exec(s[i:j],ns);N=0
    for a in KIND:
        for p in(28,129,217,385,568,900,1543):
            for L in(1500,5120,12288):
                for x in(0,32768,3000000,9000000):
                    m=PB+WIN+x+B2*blk(p+L);F=simH(a,p,p+L,m)
                    if None in F.values(): continue
                    r=ns['Row'](KIND[a],blk(p),m,p);N+=1
                    for n in range(p+1,p+L+1):
                        if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
                        assert ([r.b.count(w) for w in(4,3,2)],r.now())==F[n] and r.n2()==F[n][0][2] and r.b==sorted(r.b),(a,p,L,x,n,F[n])
    print('Row = the formula at every token, widths grow with the block number,',N,'cases');assert N>40
def check(q,d):
    for r,x in enumerate(d['rows']):
        m=x['meta'];a=next(k for k,v in KIND.items() if v==m['j']);p=len(x['prompt_ids']);la=int(q['last'][r]);F=simH(a,p,la,m['M']);assert la>p
        for n in range(p+1,la+1): assert q['ledger'][r,n]==F[n][1]<=m['M'] and q['pw'][r,n].tolist()==F[n][0]+[0]*5 and q['n2'][r,n]==F[n][0][2],(x['rid'],n,int(q['ledger'][r,n]),q['pw'][r,n].tolist(),F[n])
oc=M.check;M.check=lambda q,d:check(q,d) if d['rows'][0]['meta']['j'] in KIND.values() else oc(q,d)
def same():
    G={r['rid'][0]:list(r['gen']) for r in K.K7.slim(E+'s140H.jsonl')};X={x['rid'][0]:x for x in rd('s140H')['rows']};bad=0
    for a,b,w in(('0','4',None),('1','5',None),('0','1',1),('0','2',1),('0','3',1)):
        p=len(X[a]['prompt_ids']);k=next((i for i,(u,v) in enumerate(zip(G[a],G[b])) if u!=v),min(len(G[a]),len(G[b])));F=simH(X[b]['meta']['arm'][1],p,p+1500,X[b]['meta']['M']);z=min(len(G[a]),len(G[b])) if w is None else next(n-p for n,v in F.items() if sum(v[0][w:]))
        ok=k>=min(z,len(G[a]),len(G[b]));bad|=not ok;print(f'rows {a} and {b}: the same {k} first tokens of {len(G[a])} / {len(G[b])}; must be the same for {z}:','PASS' if ok else 'FAIL')
    sys.exit(bad)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            try: check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),rd(n));print(n,'ledger and widths equal the formula at every token, never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    if w=='grade': sys.argv=['grade140.py',v[0]];sys.modules['mk140']=M;exec(compile(open(os.path.join(L,'grade140.py')).read(),'grade140.py','exec'),dict(__name__='__main__'));sys.exit()
    if w=='gradep' or w=='gradep2':      # BOUNDS, while the end rule cannot run: as grade1, texts that owe the end rule stay as they are (= wrong), listed in results/owe_ARM1.json; out pu_d40ARM1p_*
        s=open(os.path.join(L,'grade140s.py')).read()
        assert not(v[0][0]=='c' and w[-1]=='2');s=s.replace('0[0-3]','0[0-7]') if v[0][0]=='c' else s
        if w[-1]=='2': assert s.count('0[0-3]')==1 and s.count("N='d40'+a+'1'")==1;s=s.replace('0[0-3]','0[4-7]').replace("N='d40'+a+'1'","N='d40'+a+'2'")
        def sub(a,b):
            nonlocal_=s.count(a);assert nonlocal_==1,a;return s.replace(a,b)
        s=sub("assert g0 not in Z or","assert g0 not in Z or q is r or");i=s.index("if I:\n");j=s.index("from transformers import");s=s[:i]+"json.dump(sorted(G[g]['group']+'#'+g[-1] for g in I),open(E+f'results/owe_{N}.json','w'));N+='p'\n"+s[j:]
        sys.argv=['gradep',v[0]];sys.modules['mk140']=M;exec(compile(s,'gradep','exec'),dict(__name__='__main__',__file__=os.path.join(L,'grade140s.py')));sys.exit()
    if w in('end2','grade2') and v[0][0]=='c': sys.exit('N16 seed 2 = parts 08 to 15: not written yet')
    if w in('end2','grade2'):      # seed 2 alone (parts 04 to 07) -> e35_d40ARM2, pu_d40ARM2_*
        f=dict(end2='end140s.py',grade2='grade140s.py')[w];s=open(os.path.join(L,f)).read();q=dict(end2="{a}1.json",grade2="N='d40'+a+'1'")[w];assert s.count('0[0-3]')==1 and s.count(q)==1;s=s.replace('0[0-3]','0[4-7]').replace(q,q.replace('1','2'))
        sys.argv=[f,v[0]];sys.modules['mk140']=M;exec(compile(s,f,'exec'),dict(__name__='__main__',__file__=os.path.join(L,f)));sys.exit()
    if w in('end1','grade1'):      # seed 1 only (parts 00 to 03), arm C = H without a limit: the lead's end140s.py / grade140s.py -> e35_d40ARM1, pu_d40ARM1_*
        f=dict(end1='end140s.py',grade1='grade140s.py')[w];s=open(os.path.join(L,f)).read();assert s.count('0[0-3]')==1;s=s.replace('0[0-3]','0[0-7]') if v[0][0]=='c' else s      # N16: 8 parts a seed
        sys.argv=[f,v[0]];sys.modules['mk140']=M;exec(compile(s,f,'exec'),dict(__name__='__main__',__file__=os.path.join(L,f)));sys.exit()
    dict(go=go,smoke=smoke,ledger=ledger,same=same,end=M.end)[w](*v)
