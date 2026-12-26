"""score123.py grade ARM... (container) | read (host): step 123, frozen reading in plan.md; = score115.py with d23 / d123 names; written before any output. Forced answers of an arm go to d123_ARM_forced.json (one file an arm: arms may be graded at the same time); AL is read from step 115's files
Arms D7 D8 DX E7 XL, 410 items; read stops when one is not complete. E7: texts cut where its cap ends them (mk123.py), so 'natural' = still thinking there counts as not right
AL - max(D7, E7): the maximum is taken of the two means, in every bootstrap draw again"""
import sys,os,re,glob,json,numpy as np
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra')
DEF=dict(D7=(7,410),D8=(7,410),DX=(7,410),E7=(7,410),XL=(7,410));cmd=(sys.argv+[''])[1]
if cmd=='grade':
    i=s.index("if cmd=='grade':");b=s[i:s.index("assert cmd=='read',__doc__")];head=re.sub(r"ORD=\([^)]*\)",f"ORD={tuple(DEF)!r}",s[:s.index("if cmd=='check':")]);bad=0
    for a in sys.argv[2:]:
        k,n=DEF[a];t=b;fn=od+f'd123_{a}_forced.json';t0=os.path.getmtime(fn) if os.path.exists(fn) else 0
        for x,y in(('range(8)',f'range({k})'),(',634)',f',{n})'),('d106_forced',f'd123_{a}_forced'),('d106','d123'),('d6{a}','d23{a}'),("'d6'+a","'d23'+a")): assert x in t,x;t=t.replace(x,y)
        av=sys.argv;sys.argv=[av[0],'grade',a]
        try: exec(head+t,{'__name__':'m','__doc__':'','__file__':C+'/score106.py'})
        except SystemExit: pass
        sys.argv=av;ok=os.path.exists(fn) and os.path.getmtime(fn)>t0 and a in json.load(open(fn))['forced'];bad+=not ok;print(a,'GRADED' if ok else 'NOT GRADED')
    sys.exit(bad>0)
assert cmd=='read',__doc__
rg=np.random.default_rng(0);J=lambda f:map(json.loads,open(f));sp=lambda p:{x['group']:x for f in sorted(glob.glob(A+'E-0191/specs/'+p)) for x in json.load(open(f))['rows']}
def nat(n):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in J(f)})
    return o
N=('AL','D7','E7','D8','DX','XL');S=sp('bd15AL_0?.json');I=sorted((x['meta']['task'],g) for g,x in S.items());assert len(I)==410;P={};F={};miss=[]
for a in N:
    f=od+('d115' if a=='AL' else f'd123_{a}')+'_forced.json';F[a]=json.load(open(f))['forced'].get(a) if os.path.exists(f) else None;P[a]=nat(('d15' if a=='AL' else 'd23')+a)
    if F[a] is None or set(P[a])!=set(I): miss.append((a,'not graded' if F[a] is None else f'{len(P[a])} natural texts'));continue
    Z=sp(f'd115_{a}_[0-9]*.json' if a=='AL' else f'd123_{a}_[0-9]*.json');Y=sp(f'bd{15 if a=="AL" else 23}{a}_0?.json')
    if {x['meta']['task']+'|'+g for g,x in Z.items()}!=set(F[a]): miss.append((a,f'forced answers {len(F[a])}, specs {len(Z)}'))
    if set(Y)!=set(S) or any(Y[g]['seed']!=S[g]['seed'] or Y[g]['prompt_ids']!=S[g]['prompt_ids'] for g in S): miss.append((a,'other items or seeds than AL'))
if miss: sys.exit(f'NOT COMPLETE, nothing is read: {miss}')
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);q=lambda t:'%+.1f [%.1f, %.1f]'%t
print('texts with a forced answer',{a:len(F[a]) for a in N})
ST=(('AL - max(D7, E7)',lambda m:m['AL']-np.maximum(m['D7'],m['E7'])),('D7 - E7',lambda m:m['D7']-m['E7']),('(DX - D7) - (XL - AL)',lambda m:m['DX']-m['D7']-m['XL']+m['AL']),('D8 - D7',lambda m:m['D8']-m['D7']),('AL - D7',lambda m:m['AL']-m['D7']),('AL - E7',lambda m:m['AL']-m['E7']),('DX - D7',lambda m:m['DX']-m['D7']),('XL - AL',lambda m:m['XL']-m['AL']),('XL - DX',lambda m:m['XL']-m['DX']))
R={}
for nm,K in(('all',I),('maths',[k for k in I if k[0]=='math']),('puzzles',[k for k in I if k[0]=='zebra'])):
    v={f:{n:np.array([one(n,k,f) for k in K]) for n in N} for f in(0,1)};j=rg.integers(0,len(K),(10000,len(K)));print('##',nm,len(K),'natural / enforced:',' | '.join('%s %.1f / %.1f'%(n,v[0][n].mean(),v[1][n].mean()) for n in N))
    for t,g in ST:
        for f in(0,1): d=g({n:v[f][n][j].mean(1) for n in N});R[nm,t,f]=(float(g({n:v[f][n].mean() for n in N})),*map(float,np.percentile(d,(2.5,97.5))))
        print('   %s: natural %s | enforced %s'%(t,q(R[nm,t,0]),q(R[nm,t,1])))
up=lambda t:t[0]>=3 and t[1]>0;g=lambda t:R['all',t,1];b,d,i,e=(g(t) for t,_ in ST[:4]);print('Frozen reading: all 410, enforced end, 95 % intervals')
print('FROZEN AL - max(D7, E7)',q(b),':','BINDS' if up(b) else 'DOES NOT BIND: the floor of 60 MB was no floor')
print('FROZEN D7 - E7',q(d),':','DROP BEATS STOPPING' if d[1]>0 else 'STOPPING BEATS DROP' if d[2]<0 else 'NEITHER SHOWN (interval includes 0)')
print('FROZEN (DX - D7) - (XL - AL)',q(i),':','STATE WORTH MORE once KV is dropped' if up(i) else 'STATE WORTH MORE not shown')
print('FROZEN D8 - D7',q(e),':','it can be bought inside the cap' if up(e) else 'not shown that it can be bought inside the cap')
