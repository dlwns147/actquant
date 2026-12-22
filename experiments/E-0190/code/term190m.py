import json,zlib,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/results/m/'
def L(a):
    o={}
    for k in(1,2):
        P={u['idx']:u for u in map(json.loads,open(D+f'pu_{a}_{k}.jsonl'))}
        for r in map(json.loads,open(D+f'rows_{a}_{k}.jsonl')): o[r['idx'],k]=(float(P[r['idx']]['value']),bool(r['hit_cap']),r['n_gen'],r['gen_ids'],r['text'],r['gold'])
    return o
R={a:L(a) for a in('EE','RSR','F3','DBR')}
def loop(g,w=2000):
    t=g[-w:]; s=set(zip(*[t[i:] for i in range(12)])); return 1-len(s)/(len(t)-11)
for a,o in R.items():
    f=[v for v in o.values() if not v[1]];c=[v for v in o.values() if v[1]]
    lp=np.array([loop(v[3]) for v in c]); g=np.mean([v[5].replace(' ','') in v[4].replace(' ','') for v in c])
    print(a,'finished',len(f),'acc|finished %.3f'%np.mean([v[0] for v in f]),'capped',len(c),'looping(>.5 repeated 12-grams in last 2000)',(lp>.5).sum(),'gold string present in capped %.2f'%g)
K=sorted(R['EE'])
for b in('EE','F3','DBR'):
    k=[x for x in K if not R['RSR'][x][1] and not R[b][x][1]];d=np.array([R['RSR'][x][2]-R[b][x][2] for x in k]);l=np.array([R[b][x][2] for x in k])
    print('both finished',b,len(k),'RSR-',b,'tokens mean %.0f median %.0f'%(d.mean(),np.median(d)),'shorter in %.2f'%(d<0).mean(),'median ratio %.2f'%np.median((d+l)/l))
    q=[x for x in K if R[b][x][1]]; print('  ',b,'capped:',len(q),'RSR finishes',sum(not R['RSR'][x][1] for x in q),'and right',sum(R['RSR'][x][0]==1 for x in q))
