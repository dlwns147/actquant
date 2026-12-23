"""score20.py: step 20 (plan.md): closed within 128 / 1,024 tokens after c - 64, %, item bootstrap"""
import json,numpy as np
O='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/'; Z={}; it={}
for p in ('EX','HX1017','W5S','DB7'):
    for r in map(json.loads,open(O+f'calls/px_out/py_{p}.jsonl')):
        m=r['meta']; t=(m['k'],r['group'],m['s']); g=r['gen'][m['t']:m['t']+1024]; e=g.index(248069) if 248069 in g else 9999; Z[p,t]=(100.*(e<128),100.*(e<1024)); it[t]=m['item']
T=sorted(it); I=sorted(set(it.values())); J=[[n for n,t in enumerate(T) if it[t]==i] for i in I]; rng=np.random.default_rng(0); B=[np.concatenate([J[i] for i in rng.integers(0,len(I),len(I))]) for _ in range(2000)]; M={p:np.array([Z[p,t] for t in T]) for p in ('EX','HX1017','W5S','DB7')}; o={}
c=lambda x:[round(float(v),1) for v in (x.mean(),*np.percentile([x[b].mean() for b in B],[2.5,97.5]))]
for p in M: o[p]=dict(w128=c(M[p][:,0]),w1024=c(M[p][:,1]))
for a,b in (('W5S','HX1017'),('W5S','EX'),('DB7','EX'),('HX1017','EX'),('DB7','HX1017')): o[f'{a} - {b}']=dict(w128=c(M[a][:,0]-M[b][:,0]),w1024=c(M[a][:,1]-M[b][:,1]))
x,y=o['W5S - HX1017']['w1024'],o['W5S - EX']['w1024']; o['verdict']='REAL' if x[0]<=-10 and x[2]<0 and y[2]<0 else 'WORDING' if x[1]>-10 else 'AGAINST HX ONLY' if x[0]<=-10 and x[2]<0 else 'open'
for k,v in o.items(): print(k,v)
json.dump(o,open(O+'results/step20.json','w'),indent=1)
