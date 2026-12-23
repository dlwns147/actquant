"""score15.py: step 15 (plan.md, frozen before output). 296 W5S maths texts open at 6,144; arms state x rule; % finished by 16,384; bootstrap by prompt 10,000. Beside: correctness is left to acc"""
import json, numpy as np
O='experiments/E-0191/calls/st_out/'; Z={}
for i in range(3):
    for p in ('W5S','HX1017'):
        for r in map(json.loads,open(O+f'sr_{i}_{p}.jsonl')): m=r['meta']; Z[(m['arm'][1]+p[0]),m['key'],r['group']]=100.*(248069 in r['gen'][m['t']:])
A=('WW','HW','WH','HH'); K=sorted({(k,g) for _,k,g in Z}); assert len(K)==296 and len(Z)==4*296; M=np.array([[Z[a,k,g] for a in A] for k,g in K]); G=sorted({g for _,g in K}); S=np.array([M[[i for i,(k,h) in enumerate(K) if h==g]].sum(0) for g in G]); n=np.array([sum(h==g for _,h in K) for g in G],float)
B=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); m=S.sum(0)/n.sum(); b=S[B].sum(1)/n[B].sum(1)[:,None]; c=lambda w:[round(float(m@np.array(w)),1),*np.percentile(b@np.array(w),(2.5,97.5)).round(1).tolist()]; o={a:c(np.eye(4)[i]) for i,a in enumerate(A)}
W=dict(total=[-1,0,0,1],RULE=[-.5,-.5,.5,.5],STATE=[-.5,.5,-.5,.5],interaction=[1,-1,-1,1],**{'WH - WW':[-1,0,1,0],'HH - HW':[0,-1,0,1],'HW - WW':[-1,1,0,0],'HH - WH':[0,0,-1,1]}); o.update({k:c(w) for k,w in W.items()})
o['VALID']=bool(abs(o['WW'][0]-10.1)<=6 and abs(o['HH'][0]-29.7)<=7); t=o['total'][0]; off=lambda x:x[1]>0 or x[2]<0
o['verdict']='no verdict' if not o['VALID'] else 'LATER WRITES' if o['RULE'][0]>=2/3*t and off(o['RULE']) else 'CARRIED STATE' if o['STATE'][0]>=2/3*t and off(o['STATE']) else 'BOTH'
for k,v in o.items(): print(k,v)
json.dump(o,open('experiments/E-0191/results/step15.json','w'),indent=1)
