"""mk164m.py (host or container, torch free): step 164 M, tables with middle widths of single state heads (8 > 6 > 4 > last of A2) and KV units, for joint164m.py. mk164.py (through mk164b.py) and mk159b.py (with A2, constants U6a / U4a of con164m.py) are imported, not edited
  TABLE {n: {'m': [[w, [x ..]] ..], 's': [[x ..] ..], 'l': [[role, layer, head, w] ..]}}; walk(T, p, end) = mk164.uwalk's five values for tables with l, mk159b.walk's for others; may(x, w), path(x), c(w) = mk159b.py's
  spec    s164m (smoke, 2 texts x 8 rows to 1,800 tokens), s164mo (the same batch on joint164.py: rows with middle widths replaced by R), c164m (CPU test)
  ledger  Row of joint164m.py against walk on random tables       check S..   bytes, widths, heads and units at their tokens, codes, extra loss by store       same   s164m = s164mo for the tables without middle widths"""
import json,os,sys,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk164b as M4,as161
MID=[["U6","U6a"],["U4","U4a"]]
as161.P['mk159b']=[("'use159b.json'","'use164m.json'",1),('MID=[["U6","U6h"],["U4","U4h"]]','MID='+json.dumps(MID),1),("-WIN-sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2)))","-WIN-(F[m][3] if len(F[m])>3 else sum(k*HB[b] for k,b in zip(F[m][0],(4,3,2))))",1),("{'s','m','k'}&set(T[m])","{'s','m','k','l'}&set(T[m])",1),("for y,_ in moves(e)]+[2]","for y,_ in moves(e)]+[3*v[1]+2 for e in T.values() for v in e.get('l',[])]+[2]",1),("if f<e and not k[f:","if f<e and arm(x)!='F8' and not k[f:",1),("if n=='s159b' and","if n in('s164m','c164m') and",1)]
B9=as161.load('mk159b');M8,MK=M4.M8,M4.MK;assert B9.B is M8
blk,WIN,UB,FAR,ALL,rd,may,path,c,Heads,moves,unit=M4.blk,M4.WIN,M4.UB,M4.FAR,M4.ALL,M4.rd,B9.may,B9.path,B9.c,B9.Heads,B9.moves,M4.unit;W2=M8.W2;_w=B9.walk
def walk(T,p,end):
    if not unit(T): return _w({n:{k:v for k,v in e.items()} for n,e in T.items()},p,end)
    K=M4.uwalk({n:{k:v for k,v in e.items() if k in('l','via3')} for n,e in T.items()},p,end);S={n:e for n,e in T.items() if moves(e)};H=Heads();o={};ks=sorted(S)
    for n in range(p+1,end+1):
        while ks and ks[0]<=n:
            m=moves(S[ks.pop(0)]);assert len({x for x,_ in m})==len(m),('a head twice at one token',n)
            for x,w in m: H.go(x,w)
        k=K[n];o[n]=(k[0],H.b+WIN+k[3],not H.w,k[3],k[4])
    assert not [n for n in ks if n<=end];return o
B9.walk=walk
def head(): return dict(as161.HEAD,mid=MID)
def write(n,rows,h=None): json.dump(dict(h or head(),rows=rows),open(MK.R+n+'.json','w'));print(n,len(rows),'rows')
def tab(x,name,T,end,m): r=MK.row(x,'R',end,m,'Tab',name);r['meta'].update(M=m,tab=M8.js(T));F=walk(T,len(x['prompt_ids']),end);assert max(v[1] for v in F.values())<=m;return r
E8=[x for x in ALL if W2[x]==8];END,CAP=M4.END,M4.CAP;ARM=('R','A','M','F8','ST','MF','W6','W4');OLD=('R','A','M','F8')
def smoke(x):
    O={M8.arm(r):r for r in M4.smoke(x)};p=len(x['prompt_ids']);t=list(M8.tokens(p,END));r=random.Random(7);G=M8.G8;U=[('l',M4.ev(u,w)) for w in(3,2) for u in r.sample(range(64),64)];S=[('m',[w,[y for y in g if may(y,w)]]) for w in(6,4) for g in G]+[('s',g) for g in G];o=[]
    while U or S: o.append(U.pop(0) if U and (not S or r.random()<.75) else S.pop(0))
    T={}
    for n in t:
        seen=set()
        while walk(T,p,n)[n][1]>CAP:
            i=next(i for i,(k,v) in enumerate(o) if k=='l' or not seen&set(v[1] if k=='m' else v));k,v=o.pop(i);T.setdefault(n,{}).setdefault(k,[]).append(v);seen|=set() if k=='l' else set(v[1] if k=='m' else v)
    q=G[0];six=[y for y in q if may(y,6)];four=[y for y in G[1] if may(y,4)];mf={p:{'m':[[4,four]]},t[1]:{'m':[[6,six]],'l':[M4.ev(5,3)]},t[5]:{'m':[[4,[y for y in six[::2] if may(y,4)]]],'s':[four[::2]],'l':[M4.ev(40,2)]}}
    assert all(any(k in e for e in T.values()) for k in 'mls') and {w for e in T.values() for w,_ in e.get('m',[])}=={6,4}
    return [O['R'],O['A'],O['M'],tab(x,'F8',{t[2]:dict(s=[E8])},END,FAR),tab(x,'ST',T,END,CAP),tab(x,'MF',mf,END,FAR),tab(x,'W6',{t[2]:dict(m=[[6,six]])},END,FAR),tab(x,'W4',{t[2]:dict(m=[[4,[y for y in q if may(y,4)]]])},END,FAR)]
def spec():
    X=MK.texts()[:2];h=X[1]['prompt_ids']+X[1]['hist'];X[1]=dict(X[1],prompt_ids=h[:300],hist=h[300:]);R=[r for x in X for r in smoke(x)];write('s164m',R);o=[]
    for r in R:
        y=json.loads(json.dumps(r))
        if M8.arm(y) not in OLD: y['meta'].pop('tab');y['meta'].update(j='HkR',M=FAR)
        o.append(y)
    write('s164mo',o,as161.HEAD);x=dict(MK.texts()[1]);TE=M8.Z.K.K7.TE;h=x['prompt_ids']+x['hist'];x.update(prompt_ids=h[:300],hist=h[300:]);x['hist'][899]=TE;write('c164m',smoke(x))
    for r in R:
        if 'tab' in r['meta']: T=M8.table(r);print(' ',r['rid'],{n:[*(f'{len(g)}>{w}' for w,g in e.get('m',[])),*(f'{len(g)}>last' for g in e.get('s',[])),*([f"{len(e['l'])} units"] if 'l' in e else [])] for n,e in sorted(T.items())})
def ledger():
    import joint164 as J4,joint164m as Jm;s=Jm.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);a=s.index("HK=('HKs'");ns=dict(B2=MK.M.B2,B3=MK.K.B3,WIN=WIN,T1=MK.K.T1,LS=M8.PB,XB=UB,PQB=MK.K.PQ);exec(s[a:s.index("LS=",a)],ns);exec(s[i:j].replace('_c=[None];TAB=lambda *a:_c[0](*a)',''),ns);A=(ns['Row'],[M8.C1,M8.C2,[c(6)]*768,[c(4)]*768],WIN,ns['HB'],[6,4],[B9.USE[6],B9.USE[4]],W2);new=J4.both(Jm.tabrow(*A),Jm.unitrow(*A));r=random.Random(3);N=[0,0]
    for i in range(120):
        p=r.randrange(20,1500);end=p+r.randrange(300,4000);u=[4]*64;H=Heads();T={};kv=i%3>0
        for n in [p]+list(M8.tokens(p,end)):
            e={}
            if kv and r.random()<.4:
                for z in r.sample(range(64),r.choice((1,2,7))):
                    if u[z]>2: u[z]=r.randrange(2,u[z]);e.setdefault('l',[]).append(M4.ev(z,u[z]))
            if r.random()<.4:
                S=r.sample(ALL,r.randrange(1,200))
                for w in(6,4,None):
                    g=[y for y in S[::3] if H.can(y,w)];S=S[1::3]+S[2::3]
                    if g: [H.go(y,w) for y in g];e.setdefault('m' if w else 's',[]).append([w,g] if w else g)
            if e: T[n]=e
        L=new(blk(p),FAR,p,M8.js(T));F=walk(T,p,end);p in L.tab and L.act(p)
        for n in range(p+1,end+1):
            if blk(n)>len(L.b): L.add(1,n)
            assert L.now()==F[n][1] and (not getattr(L,'unit',False) or tuple(L.u)==F[n][4]),(i,n)
        assert {y:v for y,v in enumerate(sum(L.where(),[])) if v}=={y:{B9.GONE:1,6:2,4:3}[v] for y,v in H.w.items()};N[unit(T)]+=end-p
    print('Row of joint164m.py = walk at',N,'tokens (tables without / with KV units) PASS')
def loss(n,G=None):
    import numpy as np;d=rd(n);o=MK.E+(n[1:] if n[0]=='b' else n)+'.jsonl';l=dict(np.load(o+'.loss.npz').items());A=np.load(o+'.s159.npz')['arr'];G=G or {r['rid']:r for r in M8.Z.K.K7.slim(o)};TE=M8.Z.K.K7.TE;t=0;c_=0;assert (l['want']==l['acc']).all() and l['rids'].tolist()==[x['rid'] for x in d['rows']]
    for r,x in enumerate(d['rows']):
        g=list(G[x['rid']]['gen']);p=len(x['prompt_ids']);assert l['res'][r]==x['meta']['res']=='A2F' and x['meta']['gate']==1;y=g.index(TE)+1 if TE in g[:-1] else -1;on=(y if y>0 else len(g))-1;a=A[:,r].astype(np.int64);a[0]=p;st=np.where(a<0,1<<40,a)-p;srt=np.sort(st,0);assert int(l['off'][r])==y
        for k in range(len(st)): nx=np.where(st>st[k][None],st,1<<40).min(0);same=((st==st[k][None])&(np.arange(len(st))[:,None,None]!=0)).any(0)&(k==0);w=np.where((st[k]>=1<<39)|same,0,np.minimum(nx,on)-np.minimum(st[k],on));assert (l['want'][k,r]==w).all(),(x['rid'],'extra loss, store',k)
        t+=on;c_+=y>0
    print(n,f'extra loss A2F on in all {t} writes before a row\'s own </think>, off after it in {c_} of {len(d["rows"])} rows; split between the {len(A)} stores head by head as the table says PASS')
def ucheck(n):
    """mk164.check, every comparison kept. Only its demand for coverage is less: with single heads of low layers going down no layer may be free of change, then 'untouched units = R to the end' has 0 cases and SAYS so (that property: s164; the stored KV of rows R A M F8 against joint164.py: same)"""
    t=open(os.path.join(HERE,'mk164.py')).read();i=t.index('def check(n):');t=t[i:t.index('\ndef ',i)]
    for x,y in(("min(N)>0","min(N[:2])>0"),("= R to the end:'","= R to the end'+('' if N[2] else ' (NO CASE HERE: not tested by this spec)')+':'")): assert t.count(x)==1,x;t=t.replace(x,y)
    g=dict(vars(M4));exec(t,g);g['check'](n)
def check(n):
    B9.check(n);d=rd(n);keep=M8.check,M8.table;M8.check=lambda _:None;M8.table=lambda x:{m:dict(e,s=e.get('s',[])+[g for _,g in e.get('m',[])]) for m,e in keep[1](x).items()}
    try: any(unit(keep[1](x)) for x in d['rows'] if 'tab' in x['meta']) and ucheck(n)
    finally: M8.check,M8.table=keep
def same():
    import numpy as np;L=lambda n,k:dict(np.load(MK.E+n+'.jsonl.'+k+'.npz').items());q,Q,z,y,s,S=L('s164m','j107'),L('s164mo','j107'),L('s164m','r157'),L('s164mo','r157'),L('s164m','s159'),L('s164mo','s158');bad=N=0
    for r,x in enumerate(rd('s164m')['rows']):
        if M8.arm(x) not in OLD: continue
        p=len(x['prompt_ids']);e=p+x['n_end']-1;w=slice(p-1,e);v=slice(p+1,e+1);b=slice(blk(p)+1,blk(e)+1);o=[k for k in('lp','lp1','top1','te','kl') if not np.array_equal(z[k][r,w],y[k][r,w])]+[k for k in('ledger','n2','pw') if not np.array_equal(q[k][r,v],Q[k][r,v])]
        if not np.array_equal(z['crc'][r,b],y['crc'][r,b]) or not (z['crc'][r,b]!=0).all() or not np.array_equal(s['hcrc'][r,b],S['hcrc'][r,b]): o.append('stored codes')
        bad+=bool(o);N+=1;print(x['rid'],'joint164m.py = joint164.py,',e-p+1,'tokens:',o or 'log p, first choice, KL, codes of every head, KV, bytes bit for bit','FAIL' if o else 'PASS')
    assert N==2*len(OLD) and not bad,'not the same'
def main(w,v):
    if w!='check': return dict(spec=spec,ledger=ledger,same=same)[w]()
    bad=0
    for n in v:
        try:
            if n=='s164mo': M4.check(n);as161.loss(n)
            else: check(n);loss(n)
        except (AssertionError,FileNotFoundError) as e: print(n,'CHECK FAIL',str(e)[:600]);bad=1
    sys.exit(bad)
if __name__=='__main__':
    sys.modules['mk164m']=sys.modules['__main__']
    try: main(sys.argv[1],sys.argv[2:])
    except AssertionError as e: print('FAIL',str(e)[:600]);sys.exit(1)
