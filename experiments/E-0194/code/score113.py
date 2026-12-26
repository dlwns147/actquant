"""score113.py grade ARM... (container; E7 PB PI P8) | read (host): step 113, frozen reading; written before any of its arms was graded. Grading text of score106.py with other names and counts. EE = exact state + KV 3 bit on the second pool (step 93, arm ZERO)."""
import sys,os,re,glob,json,numpy as np
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra')
DEF=dict(E7=(3,198),PB=(6,422),PI=(6,422),P8=(6,422));cmd=sys.argv[1]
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
# the exchange, 198 long-prompt development puzzles
S=sp('bd13E7_0?.json');I=sorted((x['meta']['task'],g) for g,x in S.items());assert len(I)==198;P={};F={}
for a,n,g in(('KB','d7KB',G7),('KI','d9KI',G9),('K8','d9K8',G9),('E7','d13E7',G13)):
    if a in g: y=nat(n);P[a]={k:y[k] for k in I};F[a]=g[a]
r=table('198',I,P,F,[('K8','E7'),('KI','E7'),('K8','KI'),('KI','KB'),('K8','KB')],{g:len(x['meta']['gold']['rows']) for g,x in S.items()})
if len(P)==4:
    x,y=r['all','K8','E7'][1],r['all','KI','E7'][1];ok=lambda z:z[0]>=3 and z[1]>0;h=max((z[2]-z[1])/2 for z in(x,y));print('FROZEN: state benefit',q(x),'KV cost',q(y),':','BOTH REAL -> SW87 is earned' if ok(x) and ok(y) else 'STATE ONLY' if ok(x) else 'KV ONLY' if ok(y) else 'NO DECISION WORTH A SCORE HERE' if h<4.5 else 'OPEN')
# hard panel
S=sp('bd13PB_0?.json');I=sorted((x['meta']['task'],g) for g,x in S.items());assert len(I)==422;P={};F={};Z=sp('n93_ZERO_0?.json')|sp('n93_ZERO_m?.json');D=L('d93_forced.json');y=nat('n93ZERO');P['EE']={k:y[k] for k in I};F['EE']=D['ZERO'];print('hard panel: same seed and prompt as the exact arm',sum(Z[g]['seed']==x['seed'] and Z[g]['prompt_ids']==x['prompt_ids'] for g,x in S.items()),'of',len(S))
for a in('PB','PI','P8'):
    if a in G13: y=nat('d13'+a);assert set(y)==set(I);P[a]=y;F[a]=G13[a]
r=table('hard panel',I,P,F,[('EE','PB'),('PI','PB'),('P8','PB'),('P8','PI'),('EE','P8')],{g:len(x['meta']['gold']['rows']) if x['meta']['task']=='zebra' else 0 for g,x in S.items()})
if 'PB' in P:
    x=r['all','EE','PB'][1];gone=x[2]<3;print('FROZEN room',q(x),'ROOM GONE' if gone else 'room stands or open')
    for a in('PI','P8'):
        if a in P: z=r['all',a,'PB'][1];print('FROZEN',a,q(z),'GAIN' if z[0]>=3 and z[3]>0 else 'FLAT' if z[2]<3 and not gone else 'OPEN')
