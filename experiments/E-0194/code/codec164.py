"""codec164.py (host, numpy): prices only, same texts: KV cut prices of the deployed codec (p164h, texts on file) against step 103's older codec, by half-layer split of sets164.json. Post hoc, for the failure at the first cut"""
import os,json,numpy as np,price164 as P4
D=P4.F.D+'E-0191/out/f/';S=json.load(open('sets164.json'))['layer'];n=P4.name;ix={n(i):i for i in range(64)}
new={};old={};st={}
for p in P4.PARTS:
    f=D+f'p164h_s0_{p}.npz'
    if os.path.exists(f):
        z=np.load(f)
        for i,r in enumerate(z['rids']): new[r]=z['kv_I'][i].sum(-1).mean(0)/2;st[r]=[z['st_I'][i].sum(-1).mean(0)/2]
    o=[np.load(D+f'p103_KIVI_s{s}_{p}.npz') for s in(0,1)]
    for i,r in enumerate(o[0]['rids']): old[r]=np.mean([q['kv_I'][i].sum(-1).mean(0)/2 for q in o],0);r in st and st[r].append(np.mean([q['st_I'][i].sum(-1).mean(0)/2 for q in o],0))
R=sorted(new);print(len(R),'texts of p164h. Nats in 2,048 tokens (1/2 I), mean of the three s');a=np.mean([new[r] for r in R],0).transpose(1,0,2,3).reshape(64,5);b=np.mean([np.repeat(old[r][:,:,None]/4,4,2) for r in R],0).transpose(1,0,2,3).reshape(64,5)
for k,v in S.items():
    for z in('cheap','dear'): i=[ix[x] for x in v[z]];x,y=a[i].sum(0),b[i].sum(0);print(f'  {k}.{z:5} 4>3 new {x[1]:.3f} old {y[1]:.3f} ({x[1]/y[1]:.2f}) | 3>2 new {x[0]:.3f} old {y[0]:.3f} ({x[0]/y[0]:.2f}) | 3>2 over 4>3 new {x[0]/x[1]:.1f} old {y[0]/y[1]:.1f}')
c=json.load(open('sets164.json'))['state'];w=np.array(P4.F.units()['width']);j=np.array([{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w])
for s in 'ABC': q=[np.mean([st[r][t].reshape(768,5)[np.arange(768),j][c[s]].sum() for r in R]) for t in(0,1)];print(f'  state {s}: new {q[0]:.3f} old {q[1]:.3f}')
