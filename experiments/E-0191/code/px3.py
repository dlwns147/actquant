"""px3.py (exploratory; Codex's confound: preferred wording): expected closings on the forced text = sum over positions of p(</think>), final position left out; no reference token in it"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; O='experiments/E-0191/calls/px_out/'; Z={}; it={}
for p in ('HX1017','W5S','DB7'):
    for r in map(json.loads,open(O+f'px_{p}.jsonl')):
        m=r['meta']
        if m['arm']=='P': t=(m['k'],r['group']); Z[p,t]=np.array(r['st'])[:m['c'],:2]; it[t]=m['item']
for k in (0,1):
    for r in map(json.loads,open(D+f'E-0190/out/d/EE_{k}.jsonl')):
        if (k,r['group']) in it: t=(k,r['group']); Z['exact',t]=np.array(r['st'])[:len(Z['W5S',t]),:2]
T=sorted(it); a=Z['W5S',T[0]]; assert np.allclose(a[-1,0],a[-1,1],atol=1e-3); I=sorted(set(it.values())); J=[[n for n,t in enumerate(T) if it[t]==i] for i in I]; rng=np.random.default_rng(0); B=[np.concatenate([J[i] for i in rng.integers(0,len(I),len(I))]) for _ in range(1000)]
P={}
for p in ('exact','HX1017','W5S','DB7'):
    P[p]=np.array([[np.exp(Z[p,t][:-1,1]).sum(),np.exp(Z[p,t][:-513,1]).sum(),np.exp(Z[p,t][-513:-1,1]).sum(),np.exp(Z[p,t][-1,1])] for t in T]); print(p,'expected closings per text: all but final, before the last 512, last 512 but final; p at the true close',P[p].mean(0).round(3))
for p in ('HX1017','W5S','DB7'):
    for q in ('exact','HX1017'):
        if p!=q: print(p,'/',q,[[round(float(P[p][:,i].mean()/P[q][:,i].mean()),2),*np.round(np.percentile([P[p][b,i].mean()/P[q][b,i].mean() for b in B],[2.5,97.5]),2).tolist()] for i in range(4)])
