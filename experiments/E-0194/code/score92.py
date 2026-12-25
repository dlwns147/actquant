"""score92.py grade ARM... (container) | read (host): step 92, frozen shares of plan.md + reasoning-only closures (partner p42): puzzle answers whose JSON is valid and has no "solution", among answers complete by 8,192"""
import sys,os,json
if sys.argv[1]=='grade':
    from final194 import grade
    for a in sys.argv[2:]: assert a in('Ra','Rb','K56','F16'),a;grade(a,[f'{a}_{k:02d}' for k in range(8)],[f'e35_{a}'] if os.path.exists(f'/SSD/actquant_rloop/E-0191/specs/e35_{a}.json') else [],True,634)
    sys.exit()
import io,contextlib;h_=os.path.dirname(os.path.abspath(__file__));src=open(h_+'/len91.py').read().replace("'H0r','H0c']","'H0r','H0c','Ra','Rb','K56','F16']");sys.argv=['x']
with contextlib.redirect_stdout(io.StringIO()): exec(src)
def only(g):
    if TE not in g: return 0
    s=T.decode(g[g.index(TE)+1:]);i=s.find('{')
    try: o,_=json.JSONDecoder().raw_decode(s[i:])
    except Exception: return 0
    return int('solution' not in o)
RO={}
for n in S:
    e={}
    for z in('','_e35'):
        f=(od+'/' if z else DD.get(n,od+'/'))+f'rows_{n}_zebra{z}.jsonl'
        if os.path.exists(f): e.update({r['id']:only(r['gen_ids']) if len(r['gen_ids'])<=8192 else 0 for r in map(json.loads,open(f))})
    RO[n]=sum(e.values())
print('reasoning-only closures (puzzles):',RO)
W=[a for a in('Ra','Rb','K56','F16') if a in S];rg=np.random.default_rng(0);j=rg.integers(0,634,(5000,634))
for nm,I in(('all',I0),('original <= 8192',[k for k in I0 if b(k)<=8192]),('original 8192-16384',[k for k in I0 if 8192<b(k)<=16384]),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra'])):
    v={n:np.array([of(n,k) for k in I]) for n in S};w={n:np.array([ln(n,k) for k in I]) for n in S};f=lambda n:100*np.mean([P[n][k][1]<=8192 and not P[n][k][2] for k in I]);print('##',nm,len(I),'official / table / complete:',' | '.join('%s %.1f / %.1f / %.1f'%(n,v[n].mean(),w[n].mean(),f(n)) for n in ['EE','D0r']+W+['H0r','D0c']))
    for a in W:
        o=''
        if nm=='all': o=' | share of the gap official %.2f [%.2f, %.2f], table %.2f'%((v[a]-v['D0r']).mean()/(v['H0r']-v['D0r']).mean(),*np.percentile((v[a]-v['D0r'])[j].mean(1)/(v['H0r']-v['D0r'])[j].mean(1),(2.5,97.5)),(w[a]-w['D0r']).mean()/(w['H0r']-w['D0r']).mean())
        print('   %-3s - D0r %s | table %s'%(a,q(c(v[a]-v['D0r'])),q(c(w[a]-w['D0r'])))+o)
    for x,y in(('Ra','Rb'),('K56','F16'),('Ra','K56'),('Ra','H0r'),('Rb','H0r')):
        if x in S and y in S: print('   %-3s - %-3s %s | table %s'%(x,y,q(c(v[x]-v[y])),q(c(w[x]-w[y]))))
