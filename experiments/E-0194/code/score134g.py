"""score133g.py = score132g.py + FA FC FH (step 133). score132g.py = score114k.py that also grades EA EB EC (step 132). score114k.py grade ARM... (container; KC H7 H8 PBb P8b) | read (host): steps 114 (a), 113b, 113c, frozen readings in plan.md; = score113.py with other arms; written before any of its arms was graded. Grading text of score106.py with other names and counts. EE = exact state + KV 3 bit on the second pool (step 93, arm ZERO)."""
import sys,os,re,glob,json,numpy as np
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra')
DEF=dict(E7=(3,198),PB=(6,422),PI=(6,422),P8=(6,422),KC=(8,634),GW=(8,634),GD=(8,634),FA=(10,746),FC=(10,746),FH=(10,746),EA=(8,634),EB=(8,634),EC=(8,634),H7=(3,198),H8=(3,198),PBb=(6,422),P8b=(6,422));cmd=sys.argv[1]
if cmd=='grade':
    i=s.index("if cmd=='grade':");b=s[i:s.index("assert cmd=='read',__doc__")];head=re.sub(r"ORD=\([^)]*\)",f"ORD={tuple(DEF)!r}",s[:s.index("if cmd=='check':")])
    for a in sys.argv[2:]:
        k,n=DEF[a];t=b
        for x,y in(('range(8)',f'range({k})'),(',634)',f',{n})'),('d106','d113'),('d6{a}','d13{a}'),("'d6'+a","'d13'+a")): assert x in t,x;t=t.replace(x,y)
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
q=lambda t:'%+.1f [%.1f, %.1f]'%t[:3];sp=lambda p:{x['group']:x for f in sorted(glob.glob(A+'E-0191/specs/'+p)) for x in json.load(open(f))['rows']};G13,G9,G7=L('d113_forced.json'),L('d109x_forced.json'),L('d107_forced.json')
def table(name,I,P,F,pairs,H):
    one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);R={}
    for nm,J in(('all',I),('maths',[k for k in I if k[0]=='math']),('puzzles',[k for k in I if k[0]=='zebra']),('5-6 houses',[k for k in I if k[0]=='zebra' and H[k[1]]>=5])):
        if not J: continue
        v={(n,f):np.array([one(n,k,f) for k in J]) for n in P for f in(0,1)};print('##',name,nm,len(J),'natural / enforced:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in P))
        for a,b in pairs:
            if a in P and b in P: R[nm,a,b]=[c(v[a,f]-v[b,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])))
    return R
HO=lambda S:{g:len(x['meta']['gold']['rows']) if x['meta']['task']=='zebra' else 0 for g,x in S.items()};ID=lambda S:sorted((x['meta']['task'],g) for g,x in S.items())
if 'KC' in G13:      # step 114 (a): plan or constants
    S=sp('bd13KC_0?.json');I=ID(S);assert len(I)==634;P={};F={}
    for a,n,g in(('KB','d7KB',G7),('KC','d13KC',G13),('KI','d9KI',G9)): y=nat(n);P[a]={k:y[k] for k in I};F[a]=g[a]
    r=table('634',I,P,F,[('KC','KB'),('KI','KC'),('KI','KB')],HO(S));x,y=r['all','KI','KC'][1],r['all','KC','KB'][1];pl=x[2]<0 and x[0]<-3.3;co=y[2]<0 and y[0]<-3.3
    print('FROZEN: plan alone (KI - KC)',q(x),'constants (KC - KB)',q(y),':','BOTH' if pl and co else 'PLAN' if pl else 'CONSTANTS' if co else 'OPEN')
if 'H7' in G13 and 'H8' in G13:      # step 113b
    S=sp('bd13H7_0?.json');I=ID(S);assert len(I)==198;P={a:nat('d13'+a) for a in('H7','H8')};F={a:G13[a] for a in P};J={a:{r['group']:r for f in sorted(glob.glob(A+f'E-0194/b/d13{a}_0?.jsonl')) for r in map(json.loads,open(f))} for a in P};e=[]
    for _,g in I:
        u,v=J['H7'][g],J['H8'][g];x,y=u['gen'],v['gen'];n=min(len(x),len(y));d=next((i for i in range(n) if x[i]!=y[i]),n);e.append((d,len(u['prompt_ids'])+d<6656 and d<max(len(x),len(y))))
    print('pairs that part before the first KV difference (6,656 cached tokens):',sum(b for _,b in e),'of 198')
    r=table('198',I,P,F,[('H7','H8')],HO(S));x=r['all','H7','H8'][1];print('FROZEN: cost of earlier KV narrowing on the good plan',q(x),':','REAL' if x[0]>=3 and x[1]>0 else 'NIL' if x[1]>=-3 and x[2]<=3 else 'OPEN','' if not any(b for _,b in e) else '(UNMATCHED pairs)')
if 'PBb' in G13 and 'P8b' in G13:      # step 113c
    S=sp('bd13PB_0?.json');I=ID(S);assert len(I)==422;N=('PB','P8','PBb','P8b');P={a:nat('d13'+a) for a in N};F={a:G13[a] for a in N};table('hard panel, second seed',I,{a:P[a] for a in N[2:]},{a:F[a] for a in N[2:]},[('P8b','PBb')],HO(S))
    one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2])
    for nm,K in(('all',I),('maths',[k for k in I if k[0]=='math']),('puzzles',[k for k in I if k[0]=='zebra'])):
        for f in(0,1):
            m=lambda a:np.array([(one(a,k,f)+one(a+'b',k,f))/2 for k in K]);d=c(m('P8')-m('PB'));print('two seeds',nm,('natural','enforced')[f],'PB %.1f P8 %.1f'%(m('PB').mean(),m('P8').mean()),q(d))
            if nm=='all' and f: print('FROZEN two seeds:','GAIN' if d[0]>=3 and d[3]>0 else 'FLAT' if d[2]<3 else 'OPEN, no third seed')
