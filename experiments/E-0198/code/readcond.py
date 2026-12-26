"""readcond.py (host, POST HOC): N8 seed 1, C against H on different cards, so the two texts of an item are two draws from the start, also before H lowers anything (there the arms are the same process). Estimate with the common part pooled: d = P(alive at the item's first lowering, both arms pooled) x (right | alive, C - right | alive, H). Items resampled. Owed end rule counted right (both arms)"""
import json,random,glob
import mk140h as X
R=X.E+'results/';V={};T={}
for f in sorted(glob.glob(X.R+'bd40bH_0[0-3].json')):
    for x in json.load(open(f))['rows']:
        p=len(x['prompt_ids']);F=X.simH('H',p,p+x['n_end'],x['meta']['M']);T[x['group']+'#'+x['rid'][0:0]+'1']=[next(n-p for n,v in F.items() if sum(v[0][w:])) for w in(1,2)]
for a in 'CH':
    O=set(json.load(open(R+f'owe_d40b{a}1.json')));V[a]={y['id']:(1.0 if y['id'] in O else y['value'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(R+f'pu_d40b{a}1p_{t}.jsonl'))}
K=sorted(V['C']);assert set(K)==set(T),(K[:2],list(T)[:2]);random.seed(0)
for w,n in((0,'3 bit'),(1,'2 bit')):
  for t in(None,'math','zebra'):
    I=[k for k in K if t in(None,V['C'][k][2])]
    def est(b):
        A={a:[(V[a][k][0]) for k in b if V[a][k][1]>T[k][w]] for a in 'CH'};s=(len(A['C'])+len(A['H']))/2/len(b);m={a:sum(A[a])/max(1,len(A[a])) for a in 'CH'};return s*100,m['C']*100,m['H']*100,s*(m['C']-m['H'])*100,(sum(V['C'][k][0] for k in b if V['C'][k][1]<=T[k][w])-sum(V['H'][k][0] for k in b if V['H'][k][1]<=T[k][w]))/len(b)*100
    e=est(I);q=sorted(est([random.choice(I) for _ in I])[3] for _ in range(4000));print('alive at the first lowering to',n,t or 'all','%.1f %%; right among them C %.1f, H %.1f; effect over all %+.1f [%.1f, %.1f]; right before it C - H %+.1f (noise)'%(e[0],e[1],e[2],e[3],q[100],q[3899],e[4]))
