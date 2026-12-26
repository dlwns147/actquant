"""readbound.py (host): N8 seed 1, C (KV 4 bit throughout) against H (4 > 3 > 2), while 6 + 4 texts owe the end rule: they are counted all wrong / all right, both ways; also right by 4K, 6K, 8K, 10K, 12,288 tokens and the texts that lived past each lowering. Same draws as read140s.py"""
import json,random
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';V={}
for a in 'CH':
    V[a]={y['id']:[y['value'],not y['hit_cap'],y['n_gen'],t] for t in('math','zebra') for y in map(json.loads,open(R+f'pu_d40b{a}1p_{t}.jsonl'))};O=set(json.load(open(R+f'owe_d40b{a}1.json')));V[a+'o']=O
K=sorted(V['C']);assert K==sorted(V['H']) and len(K)==200;random.seed(0);B=[[random.choice(K) for _ in K] for _ in range(4000)]
def ci(f):
    s={k:f(k) for k in K};q=sorted(sum(s[k] for k in b)/2 for b in B);return f'{sum(s.values())/2:+.1f} [{q[100]:.1f}, {q[3899]:.1f}]'
v=lambda a,k,o:o if k in V[a+'o'] else V[a][k][0]
for a in 'CH':
    for t in(None,'math','zebra'): z=[k for k in K if t in(None,V[a][k][3])];print(a,t or 'all',len(z),'right %.1f to %.1f'%tuple(100*sum(v(a,k,o) for k in z)/len(z) for o in(0,1)),'ended %.1f'%(100*sum(V[a][k][1] for k in z)/len(z)),'mean tokens %.0f'%(sum(V[a][k][2] for k in z)/len(z)))
for n,c,h in(('owed: both wrong',0,0),('owed: both right',1,1),('worst for C',0,1),('best for C',1,0)): print('C - H,',n,ci(lambda k:v('C',k,c)-v('H',k,h)))
for L in(4096,6340,8440,10240,12288): print('right by',L,*['%s %.1f'%(a,sum(v(a,k,1)*(V[a][k][2]<=L) for k in K)/2) for a in 'CH'],'C - H',ci(lambda k:v('C',k,1)*(V['C'][k][2]<=L)-v('H',k,1)*(V['H'][k][2]<=L)))
b=[k for k in K if V['C'][k][1] and V['H'][k][1] and k not in V['Co']|V['Ho']];print('both ended',len(b),'right C',sum(V['C'][k][0] for k in b),'H',sum(V['H'][k][0] for k in b))
