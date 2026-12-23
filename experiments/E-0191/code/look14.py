"""look14.py: after step 14 was read (exploratory). Among runs of P still open at t: % closed by 16,384 when P goes on / when HX1017 goes on; same texts, paired by prompt. Also correct side left out"""
import json,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; T=(512,2048,6144); own={}; ho={}
p=lambda g:g.index(248069) if 248069 in g else 10**9
for P,n in (('DB7','DBR'),('W5S','W5S'),('HX1017','RSR')):
    for k in (0,1):
        for r in map(json.loads,open(D+f'E-0190/out/d/{n}_{k}.jsonl')): own[P,k,r['group']]=(p(r['gen']),len(r['gen']),r['meta']['task'])
for f in glob.glob(D+'E-0191/out/ho_first/ho_[0-9]*.jsonl')+glob.glob('experiments/E-0191/calls/ho_out/ho_*.jsonl'):
    for r in map(json.loads,open(f)): m=r['meta']; ho[m['P'],m['t'],m['k'],r['group']]=p(r['gen'])
rng=np.random.default_rng(0)
for P in ('HX1017','DB7','W5S'):
    print(P,'own closed by 2048/6144/16384',[round(100*np.mean([own[P,k,g][0]<t for (q,k,g) in own if q==P]),1) for t in (2048,6144,16384)])
    for t in T:
        R=[(g,own[P,k,g][0]<16384,ho[P,t,k,g]<16384,own[P,k,g][2]) for (q,u,k,g) in ho if q==P and u==t]
        for kd in ('math','struct'):
            r=[x for x in R if x[3]==kd]; G=sorted({x[0] for x in r}); s=np.array([[sum(x[1] for x in r if x[0]==g),sum(x[2] for x in r if x[0]==g),sum(x[0]==g for x in r)] for g in G],float); B=rng.integers(0,len(G),(4000,len(G))); b=s[B].sum(1); d=100*(b[:,1]-b[:,0])/b[:,2]; e=100*s.sum(0)/s[:,2].sum()
            print(f'   t={t} {kd}: open {len(r)}; closes later: {P} goes on {e[0]:.1f}, HX1017 goes on {e[1]:.1f}; difference {e[1]-e[0]:+.1f} [{np.percentile(d,2.5):.1f}, {np.percentile(d,97.5):.1f}]')
