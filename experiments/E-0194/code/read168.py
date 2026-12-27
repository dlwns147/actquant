"""read168.py a|b|c: K8 (state 8 bit for ever, KV 4 > 3 > 2, under the cap) against JK, K, JC, P on the same items; two seeds averaged per item, 10,000 bootstraps over items. Refuses unless 400 texts of K8 are graded.
Rule (log 21:06): K8 - JK interval below 0 = joint lowering wins at this length; interval holds 0 = no claim; above 0 = the 8-bit state with KV lowering is better there"""
import json,sys,os,collections,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';c=sys.argv[1];pre='pu24_' if c=='c' else 'pu_'
def load(n):
    o={}
    for t in('math','zebra'):
        f=f'{D}{pre}{n}_{t}.jsonl'
        if not os.path.exists(f): return None
        for x in map(json.loads,open(f)): o[(t,x['id'])]=x
    return o
A={k:load(v) for k,v in dict(K8=f'd68{c}K8',JK=f'd44{c}JK',K=f'd40{c}K',JC=f'd50{c}JC',P=f'd40{c}P').items()};A={k:v for k,v in A.items() if v}
assert len(A['K8'])==400;S=set(A['K8'])
for k in list(A):
    if set(A[k])!=S: print(k,'other texts, left out',len(A[k]),len(set(A[k])&S));A.pop(k)
g=collections.defaultdict(list);[g[(i[0],i[1].split('#')[0])].append(i) for i in S];G=sorted(g);W=np.random.default_rng(1).integers(0,len(G),(10000,len(G)))
v=lambda k,f:100*np.array([np.mean([f(A[k][i]) for i in g[q]]) for q in G]);m=np.array([q[0]=='math' for q in G]);acc=lambda x:float(x['value']);cap=lambda x:float(not x['hit_cap']) if 'hit_cap' in x else np.nan
ci=lambda d,w:f'{d.mean():+.1f} [{np.percentile(d[w].mean(1),2.5):.1f}, {np.percentile(d[w].mean(1),97.5):.1f}]'
for k in A: a=v(k,acc);print(f'{k:3} right {a.mean():.1f} (maths {a[m].mean():.1f}, puzzles {a[~m].mean():.1f}) | ended {v(k,cap).mean():.1f} | median tokens {np.median([x["n_gen"] for x in A[k].values()]):.0f}')
for k in A:
    if k!='K8':
        d=v('K8',acc)-v(k,acc);r=np.random.default_rng(2);print(f'K8 - {k}: {ci(d,W)} | maths',ci(d[m],r.integers(0,m.sum(),(10000,m.sum()))),'| puzzles',ci(d[~m],r.integers(0,(~m).sum(),(10000,(~m).sum()))))
