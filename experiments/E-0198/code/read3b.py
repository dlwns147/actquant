"""read3b.py [p] (host): step 3b, C (KV 4 bit throughout) - H (4 > 3 > 2) on N8, right by 12,288. Seed 2 is paired (same card, equal texts up to H's first lowering). FROZEN rule on the mean of two seeds an item; the paired seed beside it. p = seed 2 bounds before its end rule"""
import json,random,sys
import mk140h as X
R=X.E+'results/';p='p' if 'p' in sys.argv else '';V={};O=set()
for a in 'CH':
    for s,q in(('1',''),('2',p)):
        for t in('math','zebra'):
            for y in map(json.loads,open(R+f'pu_d40b{a}{s}{q}_{t}.jsonl')): V[a,y['id']]=(y['value'],not y['hit_cap'],y['n_gen'],t)
    if p: O|={(a,k) for k in json.load(open(R+f'owe_d40b{a}2.json'))}
I=sorted({k.split('#')[0] for a,k in V});assert len(I)==200 and len(V)==800;random.seed(0);B=[[random.choice(I) for _ in I] for _ in range(10000)]
def ci(f,J=None):
    z=set(J or I);s={i:f(i) for i in z};q=sorted(sum(s[i] for i in b if i in z)/max(1,sum(i in z for i in b)) for b in B);return sum(s.values())/len(z)*100,q[250]*100,q[9749]*100
P=lambda t:'%+.1f [%.1f, %.1f]'%t
for o in((0,1),(1,0),(1,1)) if p else((0,0),):
    v=lambda a,k:o['CH'.index(a)] if (a,k) in O else V[a,k][0];d=lambda i,s:v('C',f'{i}#{s}')-v('H',f'{i}#{s}');w=lambda t:'ROOM' if t[1]>0 else 'NO ROOM' if t[2]<3 else 'OPEN'
    print('owed C, H =',o) if p else None
    for s in(1,2): print(' seed',s,*['%s %.1f'%(a,sum(v(a,f'{i}#{s}') for i in I)/2) for a in 'CH'],'C - H',P(ci(lambda i:d(i,s))))
    m=ci(lambda i:(d(i,1)+d(i,2))/2);print(' FROZEN, mean of two seeds:',w(m),P(m))
    for t in('math','zebra'): J=[i for i in I if V['C',i+'#2'][3]==t];print('  ',t,len(J),'two seeds',P(ci(lambda i:(d(i,1)+d(i,2))/2,J)),'paired seed',P(ci(lambda i:d(i,2),J)))
    print('   paired seed: only C right',sum(d(i,2)>0 for i in I),'only H right',sum(d(i,2)<0 for i in I))
