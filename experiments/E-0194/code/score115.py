"""score115.py grade AS AL BS BL (container) | read (host): step 115, frozen reading in plan.md; = score114k.py with d15 / d115 names, 410 items, 7 parts; written before any arm was graded"""
import sys,os,re,glob,json,numpy as np
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra')
DEF=dict(AS=(7,410),AL=(7,410),BS=(7,410),BL=(7,410));cmd=sys.argv[1]
if cmd=='grade':
    i=s.index("if cmd=='grade':");b=s[i:s.index("assert cmd=='read',__doc__")];head=re.sub(r"ORD=\([^)]*\)",f"ORD={tuple(DEF)!r}",s[:s.index("if cmd=='check':")])
    for a in sys.argv[2:]:
        k,n=DEF[a];t=b;assert not glob.glob(A+f'E-0191/specs/e35_d15{a}_*.json')
        for x,y in(('range(8)',f'range({k})'),(',634)',f',{n})'),('d106','d115'),('d6{a}','d15{a}'),("'d6'+a","'d15'+a")): assert x in t,x;t=t.replace(x,y)
        av=sys.argv;sys.argv=[av[0],'grade',a]
        try: exec(head+t,{'__name__':'m','__doc__':'','__file__':C+'/score106.py'})
        except SystemExit: pass
        sys.argv=av
    sys.exit()
assert cmd=='read',__doc__
rg=np.random.default_rng(0);L=lambda f:json.load(open(od+f))['forced'] if os.path.exists(od+f) else {}
def nat(n,d=od):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=d+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f))})
    return o
def c(d): j=rg.integers(0,len(d),(10000,len(d)));m=d[j].mean(1);return d.mean(),*np.percentile(m,(2.5,97.5)),*np.percentile(m,(1.25,98.75))
q=lambda t:'%+.1f [%.1f, %.1f]'%t[:3];sp=lambda p:{x['group']:x for f in sorted(glob.glob(A+'E-0191/specs/'+p)) for x in json.load(open(f))['rows']};G15,G13=L('d115_forced.json'),L('d113_forced.json')
def table(name,I,P,F,pairs,H):
    one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);R={}
    for nm,J in(('all',I),('maths',[k for k in I if k[0]=='math']),('puzzles',[k for k in I if k[0]=='zebra']),('5-6 houses',[k for k in I if k[0]=='zebra' and H[k[1]]>=5])):
        if not J: continue
        v={(n,f):np.array([one(n,k,f) for k in J]) for n in P for f in(0,1)};print('##',name,nm,len(J),'natural / enforced:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in P))
        for a,b in pairs:
            if a in P and b in P: R[nm,a,b]=[c(v[a,f]-v[b,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])))
    return R
HO=lambda S:{g:len(x['meta']['gold']['rows']) if x['meta']['task']=='zebra' else 0 for g,x in S.items()};ID=lambda S:sorted((x['meta']['task'],g) for g,x in S.items())
N=('AS','AL','BS','BL');assert set(N)<=set(G15),('not graded',[a for a in N if a not in G15])
S=sp('bd15AS_0?.json');I=ID(S);assert len(I)==410;Y={a:nat('d15'+a) for a in N};P={a:{k:Y[a][k] for k in I} for a in N};F={a:G15[a] for a in N}
for a in('PB','P8'): y=nat('d13'+a);P[a]={k:y[k] for k in I};F[a]=G13[a]
table('hard panel',I,P,F,[('AL','AS'),('BL','BS'),('BS','AS'),('BL','AL'),('AL','PB'),('BL','P8')],HO(S))
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2])
for f in(0,1):
    v={n:np.array([one(n,k,f) for k in I]) for n in N};E=dict(TIMING=(v['AL']-v['AS']+v['BL']-v['BS'])/2,STATE=(v['BS']-v['AS']+v['BL']-v['AL'])/2,INTERACTION=v['BL']-v['BS']-v['AL']+v['AS'])
    for k,d in E.items():
        d=c(d);print(('natural','enforced')[f],k,q(d),'97.5 %% [%.1f, %.1f]'%d[3:],'' if k=='INTERACTION' or not f else 'FROZEN: '+('SHOWN' if d[0]>=3 and d[3]>0 else 'NOT WORTH HAVING' if d[2]<3 else 'OPEN'))
