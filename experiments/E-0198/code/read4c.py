"""read4c.py = read4.py on the corrected scores pu24_ (maths scored to 24,576; score169.py had cut them at 16,384)
 [p] (host): step 4, N16 seed 1, C (KV 4 bit throughout) - H (4 > 3 > 2), right by 24,576, paired up to the first lowering. p = bounds before the end rule"""
import json,random,sys
import mk140h as X
R=X.E+'results/';p='p' if 'p' in sys.argv else '';V={};T={}
for a in 'CH': V[a]={y['id'].split('#')[0]:(y['value'],not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(R+f'pu24_d40c{a}1_{t}.jsonl'))}
O={(a,k.split('#')[0]) for a in 'CH' for k in json.load(open(R+f'owe_d40c{a}1.json'))} if p else set()
I=sorted(V['C']);assert I==sorted(V['H']) and len(I)==200
for k in range(8):
    for x in X.rd(f'bd40cH_{k:02d}')['rows']: n=len(x['prompt_ids']);F=X.simH('H',n,n+x['n_end'],x['meta']['M']);T[x['group']]=[next(m-n for m,v in F.items() if sum(v[0][w:])) for w in(1,2)]
random.seed(0);B=[[random.choice(I) for _ in I] for _ in range(10000)]
def ci(f,J=None):
    z=set(J or I);s={i:f(i) for i in z};q=sorted(sum(s[i] for i in b if i in z)/max(1,sum(i in z for i in b)) for b in B);return sum(s.values())/len(z)*100,q[250]*100,q[9749]*100
P=lambda t:'%+.1f [%.1f, %.1f]'%t
for o in((0,1),(1,0),(1,1)) if p else((0,0),):
    v=lambda a,k:o['CH'.index(a)] if (a,k) in O else V[a][k][0];d=lambda i:v('C',i)-v('H',i);m=ci(d);print('owed C, H =' if p else '',o if p else '',*['%s right %.1f ended %.1f'%(a,sum(v(a,i) for i in I)/2,sum(V[a][i][1] for i in I)/2) for a in 'CH'],'| FROZEN:','ROOM' if m[1]>0 else 'NO ROOM' if m[2]<3 else 'OPEN','C - H',P(m),*[f'| {t} '+P(ci(d,[i for i in I if V['C'][i][3]==t])) for t in('math','zebra')],'| only C right',sum(d(i)>0 for i in I),'only H',sum(d(i)<0 for i in I))
for w,n in((0,'3 bit'),(1,'2 bit')): z=[i for i in I if V['C'][i][2]>T[i][w] or V['H'][i][2]>T[i][w]];print('texts alive at the first lowering to',n,len(z),'right C',sum(V['C'][i][0] for i in z),'H',sum(V['H'][i][0] for i in z))
b=[i for i in I if V['C'][i][1] and V['H'][i][1]];print('both ended',len(b),'right',*[sum(V[a][i][0] for i in b) for a in 'CH'])
