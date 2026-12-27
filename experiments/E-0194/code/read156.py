"""read156.py (host): step 156, F16 fresh puzzles, two seeds: JKA - KAr, rule frozen in plan.md before any output. Reads pu_d56cJA / pu_d56cKr (new) and pu_d51cK / pu_d51cJK (step 151, same items). `read156.py test` = K and JK in the places of KAr and JKA (must print step 151's +10.5 [3.5, 18.0])"""
import json,random,sys
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';F=dict(JKA='56cJA',KAr='56cKr',K='51cK',JK='51cJK')
if sys.argv[1:]==['test']: F['JKA'],F['KAr']=F['JK'],F['K']
def rd(a):
    o={}
    for y in map(json.loads,open(E+f'b/results/pu_d{F[a]}_zebra.jsonl')): assert y['id'] not in o;o[y['id']]=(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'])
    return o
V={a:rd(a) for a in F};Q=sorted(V['K']);assert len(Q)==200 and all(sorted(V[a])==Q for a in F),{a:len(V[a]) for a in F};IT=sorted({k.rsplit('#',1)[0] for k in Q});assert len(IT)==100
P=json.load(open(E+'panel151/F16.json'))['items'];assert len(P)==100;key=next(k for k in P[0] if isinstance(P[0][k],str) and {x[k] for x in P}==set(IT));L={x[key]:len(x['prompt_ids']) for x in P}
random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(10000)]
def ci(f): s={i:(f(i+'#1')+f(i+'#2'))/2 for i in IT};q=sorted(100*sum(s[i] for i in b)/len(b) for b in B);return 100*sum(s.values())/len(s),q[250],q[9749]
p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]'
for a in V: print(a,'right %.1f ended %.1f mean tokens %.0f'%tuple(sum(V[a][q][i] for q in Q)/200*(100 if i<2 else 1) for i in range(3)),'by seed',[sum(V[a][q][0] for q in Q if q[-1]==s) for s in '12'])
D=lambda a,b,i=0:ci(lambda k:V[a][k][i]-V[b][k][i]);early=lambda a,k:V[a][k][0]*(V[a][k][2]+L[k[:-2]]<=13824)      # 13,824 cached tokens = first KV lowering of the rows whose state is HX1017 / A2 from the start
m=D('JKA','KAr');print('PRIMARY JKA - KAr right',p(m),'| ended',p(D('JKA','KAr',1)),'| right before 13,824 cached tokens',p(ci(lambda k:early('JKA',k)-early('KAr',k))))
for a,b in(('JKA','K'),('KAr','K'),('JKA','JK'),('JK','K')): print(a,'-',b,p(D(a,b)))
b=[k for k in Q if V['JKA'][k][1] and V['KAr'][k][1]];print('both ended',len(b),'right JKA / KAr',[int(sum(V[a][k][0] for k in b)) for a in('JKA','KAr')],'tokens',[round(sum(V[a][k][2] for k in b)/len(b)) for a in('JKA','KAr')],'| only JKA ended',sum(V['JKA'][k][1]>V['KAr'][k][1] for k in Q),'only KAr',sum(V['JKA'][k][1]<V['KAr'][k][1] for k in Q))
print('FROZEN:','CONFIRMED' if m[1]>0 else 'REFUTED' if m[2]<3 else 'OPEN')
