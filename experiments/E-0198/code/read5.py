"""read5.py (host): step 5, K (4 > 3 > 2 bit a block, oldest first; L40S) against P (PM-KVQ; L40S) on N8, two seeds, right by 12,288; frozen rule in plan.md step 5"""
import json,random
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';V={a:{y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(R+f'pu_d40b{a}_{t}.jsonl'))} for a in 'KP'}
I=sorted({k[:-2] for k in V['K']});assert len(I)==200 and sorted(V['K'])==sorted(V['P']);random.seed(0);B=[[random.choice(I) for _ in I] for _ in range(10000)]
def ci(f,J=None):
    z=set(J or I);s={i:f(i) for i in z};q=sorted(sum(s[i] for i in b if i in z)/max(1,sum(i in z for i in b)) for b in B);return sum(s.values())/len(z)*100,q[250]*100,q[9749]*100
P=lambda t:'%+.1f [%.1f, %.1f]'%t;d=lambda i,s,j=0:V['K'][i+s][j]-V['P'][i+s][j];m=lambda j:lambda i:(d(i,'#1',j)+d(i,'#2',j))/2
for a in 'KP': print(a,'seeds',*['%.1f'%(sum(V[a][i+s][0] for i in I)/2) for s in('#1','#2')],'mean %.1f ended %.1f tokens %.0f'%tuple(sum(V[a][k][j] for k in V[a])/(4 if j<2 else 400) for j in(0,1,2)))
r=ci(m(0));print('FROZEN K - P:','BETTER' if r[1]>0 else 'LEVEL' if r[1]>-3 and r[2]<3 else 'OPEN',P(r),'| ended',P(ci(m(1))),'| seed 2 alone',P(ci(lambda i:d(i,'#2'))),*[f'| {t} '+P(ci(m(0),[i for i in I if V['K'][i+'#1'][3]==t])) for t in('math','zebra')])
for L in(4096,6144,8192,10240,12288): print('right by',L,*['%s %.1f'%(a,sum(v[0]*(v[2]<=L) for v in V[a].values())/4) for a in 'KP'])
b=[k for k in V['K'] if V['K'][k][1] and V['P'][k][1]];print('both ended',len(b),'right',*[sum(V[a][k][0] for k in b) for a in 'KP'])
