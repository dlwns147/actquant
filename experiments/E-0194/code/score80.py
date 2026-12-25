"""score80.py grade ARM... (container) | read: step 80, frozen reading of plan.md. grade: final194.grade with the end-rule replacements. read (host or container): R16 = right at the cap, R8 = right and complete by 8,192 tokens (answer included), own answers, two seeds averaged per item; HC = (HC, HC2)"""
import sys,os,json,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'))
if sys.argv[1]=='grade':
    from final194 import grade
    for a in sys.argv[2:]: grade(a,[f'{a}_{k:02d}' for k in range(8)],[f'e35_{a}'] if os.path.exists(A+f'E-0191/specs/e35_{a}.json') else [],True,634)
    sys.exit()
s=open(os.path.dirname(os.path.abspath(__file__))+'/curve79.py').read();rg=np.random.default_rng(0);exec(s[s.index('def get('):s.index('H={')])
H={r['id']:len(r['gold']['rows']) for r in map(json.loads,open(A+'E-0187/results/rows_EE_zebra.jsonl'))}
def arm(ns):
    z=[]
    for n in ns: g={(t,k):v for t in('math','zebra') for k,v in get(n,t).items()};assert len(g)==634,(n,len(g));z.append(g)
    return z
G={a:arm((a,a+'2')) for a in('HC','A2F','A2P')};G['A2u']=arm(('A2u','A2u2'));I0=sorted(G['HC'][0]);assert all(set(g)==set(I0) for z in G.values() for g in z);v=lambda a,I,T:100*np.mean([[g[k][0] and g[k][1]<=T and not g[k][2] for k in I] for g in G[a]],0)
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.2f [%.2f, %.2f]'%t;K={}
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    print('##',n,len(I),'mean tokens',{a:round(float(np.mean([[g[k][1] for k in I] for g in G[a]]))) for a in G})
    for T in(4096,8192,16384):
        x={a:v(a,I,T) for a in G};K[n,T]={(a,b):c(x[a]-x[b]) for a,b in(('A2F','HC'),('A2P','HC'),('A2F','A2P'))};print('  by %5d right'%T,' '.join('%s %.1f'%(a,x[a].mean()) for a in G),'|',' '.join(f'{a} - {b} {q(t)}' for (a,b),t in K[n,T].items()),'| seeds',{a:[round(100*np.mean([g[k][0] and g[k][1]<=T and not g[k][2] for k in I]),1) for g in G[a]] for a in G})
OK={}
for a in('A2F','A2P'): r8,r16=K['all',8192][a,'HC'],K['all',16384][a,'HC'];OK[a]=r8[1]>0 and r16[1]>-2;print('FROZEN',a,'HARM' if r16[2]<0 else 'SOLUTION ON DEVELOPMENT' if OK[a] else 'OPEN')
print('arm for the never-used items (p34):','none, they stay closed; read HCF' if not any(OK.values()) else ('A2F' if K['all',8192]['A2F','A2P'][1]>0 else 'A2P') if all(OK.values()) else next(a for a in OK if OK[a]))
