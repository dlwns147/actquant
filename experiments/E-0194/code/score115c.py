"""score115c.py grade AP (container) | read (host): the fair static arm AP (mk115c.py) against AS and AL of step 115 on the same 410 items; = score115.py: same grading text, splits and paired bootstrap. Forced answers of AP go to d115c_forced.json, step 115's d115_forced.json is only read. No frozen reading here: differences only, all and by L"""
import sys,os,re,glob,json,numpy as np
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra')
DEF=dict(AP=(7,410));cmd=sys.argv[1]
if cmd=='grade':
    i=s.index("if cmd=='grade':");b=s[i:s.index("assert cmd=='read',__doc__")];head=re.sub(r"ORD=\([^)]*\)",f"ORD={tuple(DEF)!r}",s[:s.index("if cmd=='check':")])
    for a in sys.argv[2:]:
        k,n=DEF[a];t=b;assert not glob.glob(A+f'E-0191/specs/e35_d15{a}_*.json')
        for x,y in(('range(8)',f'range({k})'),(',634)',f',{n})'),('d106_forced','d115c_forced'),('d106','d115'),('d6{a}','d15{a}'),("'d6'+a","'d15'+a")): assert x in t,x;t=t.replace(x,y)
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
q=lambda t:'%+.1f [%.1f, %.1f]'%t[:3];sp=lambda p:{x['group']:x for f in sorted(glob.glob(A+'E-0191/specs/'+p)) for x in json.load(open(f))['rows']};G=L('d115_forced.json')|L('d115c_forced.json')
def table(name,I,P,F,pairs,H):
    one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);R={}
    for nm,J in(('all',I),('maths',[k for k in I if k[0]=='math']),('puzzles',[k for k in I if k[0]=='zebra']),('5-6 houses',[k for k in I if k[0]=='zebra' and H[k[1]]>=5])):
        if not J: continue
        v={(n,f):np.array([one(n,k,f) for k in J]) for n in P for f in(0,1)};print('##',name,nm,len(J),'natural / enforced:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in P))
        for a,b in pairs:
            if a in P and b in P: R[nm,a,b]=[c(v[a,f]-v[b,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])))
    return R
HO=lambda S:{g:len(x['meta']['gold']['rows']) if x['meta']['task']=='zebra' else 0 for g,x in S.items()};ID=lambda S:sorted((x['meta']['task'],g) for g,x in S.items())
N=('AP','AS','AL');assert set(N)<=set(G),('not graded',[a for a in N if a not in G])
S=sp('bd15AP_0?.json');Z=sp('bd15AS_0?.json');assert set(S)==set(Z) and all(S[g]['seed']==Z[g]['seed'] and S[g]['prompt_ids']==Z[g]['prompt_ids'] for g in S);I=ID(S);assert len(I)==410;F={a:G[a] for a in N};P={}
for a in N: y=nat('d15'+a);P[a]={k:y[k] for k in I}
V=[('AP','AS'),('AL','AP'),('AL','AS')];table('hard panel',I,P,F,V,HO(S));l={k:S[k[1]]['meta']['L'] for k in I};print('texts by L',{x:list(l.values()).count(x) for x in sorted(set(l.values()))})
for n,J in(('L = 0 (AP is the rule of AS)',[k for k in I if l[k]==0]),('L >= 1',[k for k in I if l[k]])): table(n,J,P,F,V,HO(S))
