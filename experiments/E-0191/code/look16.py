"""look16.py: after step 16 was read (exploratory): texts open at t: % closed in the tokens that are left, own plan against HX1017; bootstrap by prompt"""
import json,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; own={}; ho={}; p=lambda g:g.index(248069) if 248069 in g else 10**9
for P,n in (('DB7','DBR'),('W5S','W5S'),('HX1017','RSR')):
    for k in (0,1):
        for r in map(json.loads,open(D+f'E-0190/out/d/{n}_{k}.jsonl')): own[P,k,r['group']]=(p(r['gen']),len(r['gen']))
for f in glob.glob(D+'E-0191/out/ho_first/ho_[0-9]*.jsonl')+glob.glob('experiments/E-0191/calls/ho_out/h[oq]_*.jsonl'):
    for r in map(json.loads,open(f)): m=r['meta']; ho[m['P'],m['t'],m['k'],r['group']]=p(r['gen'])
rng=np.random.default_rng(0)
for P in ('HX1017','DB7','W5S'):
    for t in (512,2048,4096,6144,10240,13312):
        R=[(g,own[P,k,g][0]<16384,ho[P,t,k,g]<16384) for (q,u,k,g) in ho if q==P and u==t]
        if not R: continue
        G=sorted({x[0] for x in R}); s=np.array([[sum(x[1] for x in R if x[0]==g),sum(x[2] for x in R if x[0]==g),sum(x[0]==g for x in R)] for g in G],float); b=s[rng.integers(0,len(G),(4000,len(G)))].sum(1); f=lambda i:'%.1f [%.1f, %.1f]'%(100*s[:,i].sum()/s[:,2].sum(),*np.percentile(100*b[:,i]/b[:,2],(2.5,97.5)))
        print(f'{P:7s} t={t:5d} open {len(R)}: own plan goes on {f(0)} | HX1017 goes on {f(1)}')
