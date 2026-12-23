"""mk194j.py: step 6c specs. The 32 long texts of p_long with the largest exact close hazard; each under 24 head sets: none, all 22, each of the 22 alone. q_{0..3}.json: 8 texts x 24 rows"""
import json,numpy as np
D='/SSD/actquant_rloop/E-0191/';J=json.load(open(D+'specs/p_long.json'));S={x['rid']:x for x in J['rows']};a=np.load(D+'out/coef/L22_lin.npz')['a'];W=[(int(i),int(j)) for i,j in zip(*np.where(a!=0))];assert len(W)==22
z=[]
for l in open(D+'out/f/p_long_ZERO.jsonl'): r=json.loads(l);n=S[r['rid']]['meta']['think'] or len(r['gen']);z.append((float(np.exp(np.array(r['st'],float)[:n,1]).sum()),r['rid']))
z.sort(reverse=True);print('hazard of the 32',sum(h for h,_ in z[:32]),'of',sum(h for h,_ in z));T=[r for _,r in z[:32]]
for c in range(4):
    R=[]
    for t in T[c::4]:
        x=S[t]
        for n,h in [('none',[]),('all',W)]+[(f'{i}.{j}',[(i,j)]) for i,j in W]: R.append(dict(x,rid=f'{t}#{n}',meta=dict(x['meta'],heads=h,set=n,src=t)))
    json.dump(dict(J,rows=R),open(D+f'specs/q_{c}.json','w'));print(c,len(R),max(len(x['hist']) for x in R))
