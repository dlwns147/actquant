"""score83.py grade ARM... (container) | read: step 83, frozen reading of plan.md. grade: final194.grade with the end-rule replacements (as score80.py). read (host or container): right AND complete by T tokens (answer included), own answers, end rule for all; a text cut at 8,192 is not right. Reference A2F = its seed 1 (run to 16,384), read at the same T"""
import sys,os,json,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'))
if sys.argv[1]=='grade':
    from final194 import grade
    for a in sys.argv[2:]: assert a in('NM','NE','NA');assert os.path.exists(A+f'E-0191/specs/b{a}_00.json');grade(a,[f'{a}_{k:02d}' for k in range(8)],[f'e35_{a}'] if os.path.exists(A+f'E-0191/specs/e35_{a}.json') else [],True,634)
    sys.exit()
s=open(os.path.dirname(os.path.abspath(__file__))+'/curve79.py').read();rg=np.random.default_rng(0);exec(s[s.index('def get('):s.index('H={')])
H={r['id']:len(r['gold']['rows']) for r in map(json.loads,open(A+'E-0187/results/rows_EE_zebra.jsonl'))};P=lambda a:[a+'_'+t for t in('math','zebra')];G={}
for a in('A2F','NM','NE','NA'):
    if all(os.path.exists(A+f'E-0194/b/results/pu_{n}.jsonl') for n in P(a)): G[a]={(t,k):v for t in('math','zebra') for k,v in get(a,t).items()};assert len(G[a])==634,(a,len(G[a]))
    else: print(a,'not graded yet')
I0=sorted(G['A2F']);assert all(sorted(g)==I0 for g in G.values());v=lambda a,I,T:100*np.array([float(G[a][k][0] and G[a][k][1]<=T and not G[a][k][2]) for k in I])
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.2f [%.2f, %.2f]'%t;K={}
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    print('##',n,len(I),'mean tokens, cut at 8,192',{a:round(float(np.mean([min(G[a][k][1],8192) for k in I]))) for a in G},'| not complete by 8,192: ',{a:round(100*float(np.mean([G[a][k][1]>8192 or bool(G[a][k][2]) for k in I])),1) for a in G})
    for T in(4096,8192):
        x={a:v(a,I,T) for a in G};D=[(a,b) for a,b in(('NM','NE'),('NM','A2F'),('NE','A2F'),('NA','A2F'),('NA','NM')) if a in G and b in G];K[n,T]={(a,b):c(x[a]-x[b]) for a,b in D};print('  by %5d right'%T,' '.join('%s %.1f'%(a,x[a].mean()) for a in G),'|',' '.join(f'{a} - {b} {q(t)}' for (a,b),t in K[n,T].items()))
if len(G)<4: print('FROZEN reading waits for all arms');sys.exit()
k=K['all',8192];me,ma,ea,na=k['NM','NE'],k['NM','A2F'],k['NE','A2F'],k['NA','A2F'];L=dict(zip(('PLACE MATTERS','NOISE ANYWHERE','NO ROOM'),(me[1]>0,ma[1]>0 and ea[1]>0 and me[1]<=0<=me[2],na[2]<3)));print('FROZEN',' + '.join(n for n,o in L.items() if o) or 'OPEN',L)
if me[2]<0: print('note: NM is BELOW NE with its interval off 0; the plan has no label for this')
