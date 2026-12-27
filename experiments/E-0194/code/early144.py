"""early144.py (host): N16, partner p77's frozen contrast: right by each item's first lowering of KV in JK, JK - K, seed 2 (and seed 1 beside it)"""
import json,random,mk144 as Z
E=Z.E+'results/pu24_';V={a:{y['id']:y for t in('math','zebra') for y in map(json.loads,open(E+f'{n}_{t}.jsonl'))} for a,n in(('K','d40cK'),('JK','d44cJK'))};L={}
for i in range(16):
    for x in Z.rd(f'bd44cJK_{i:02d}')['rows']: p=len(x['prompt_ids']);F=Z.simJ('HjK',p,p+x['n_end'],x['meta']['M']);L[x['group']+'#'+x['rid'][-1]]=next(n-p for n,v in F.items() if v[0][1])
assert set(L)==set(V['K'])==set(V['JK'])
for s in '21':
    I=[k for k in L if k[-1]==s];r=lambda a,k:float(V[a][k]['value']>0 and not V[a][k]['hit_cap'] and V[a][k]['n_gen']<=L[k]);random.seed(0);d=[r('JK',k)-r('K',k) for k in I];b=sorted(100*sum(random.choices(d,k=len(d)))/len(d) for _ in range(4000))
    print('seed',s,'right by JK\'s first KV lowering: JK',sum(r('JK',k) for k in I),'K',sum(r('K',k) for k in I),f'of {len(I)}: {100*sum(d)/len(d):+.1f} [{b[100]:.1f}, {b[3899]:.1f}]','| at the limit JK - K',100*sum(float(V['JK'][k]['value']>0 and not V['JK'][k]['hit_cap'])-float(V['K'][k]['value']>0 and not V['K'][k]['hit_cap']) for k in I)/len(I))
