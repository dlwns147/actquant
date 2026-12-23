"""acc15.py: correctness for step 15 (arms state x rule; score15.py keys) and, when the files are there, step 17 (WP, WD). right / wrong finished / unfinished %, contrasts by prompt bootstrap"""
import json,os,sys,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
O=X+'/E-0191/calls/st_out/'; Z={}
def add(f,a):
    if not os.path.exists(f): return
    for r in map(json.loads,open(f)):
        m=r['meta']; n=a or m['arm'][1]+'WH'[f.endswith('HX1017.jsonl')]; done=248069 in r['gen'][m['t']:]; ok=done and right(T.decode(r['gen'],skip_special_tokens=False).split('</think>')[-1],G[m['item']]); Z.setdefault(n,{})[m['key'],r['group']]=(100.*ok,100.*(done and not ok),100.*(not done))
for i in range(3):
    for p in ('W5S','HX1017'): add(O+f'sr_{i}_{p}.jsonl',None)
    for p in ('WP','WD'): add(O+f'sp_{i}_{p}.jsonl',p)
N=[a for a in ('WW','HW','WH','HH','WP','WD') if a in Z]; K=sorted(set.intersection(*[set(Z[a]) for a in N])); M=np.array([[Z[a][k] for a in N] for k in K]); gs=sorted({g for _,g in K}); J=[[i for i,k in enumerate(K) if k[1]==g] for g in gs]; S=np.array([M[j].sum(0) for j in J]); n=np.array([len(j) for j in J],float); B=np.random.default_rng(0).integers(0,len(gs),(10000,len(gs))); m=S.sum(0)/n.sum(); b=S[B].sum(1)/n[B].sum(1)[:,None,None]; o=dict(texts=len(K))
for i,a in enumerate(N): o[a]=m[i].round(1).tolist(); print(a,'right wrong unfinished',o[a])
W={'STATE':dict(HW=.5,HH=.5,WW=-.5,WH=-.5),'RULE':dict(WH=.5,HH=.5,WW=-.5,HW=-.5),'HH - WW':dict(HH=1,WW=-1),'WH - WW':dict(WH=1,WW=-1),'HW - WW':dict(HW=1,WW=-1),'WP - WW':dict(WP=1,WW=-1),'WD - WW':dict(WD=1,WW=-1),'WP - WH':dict(WP=1,WH=-1),'WD - WH':dict(WD=1,WH=-1)}
for k,w in W.items():
    if all(a in N for a in w):
        c=np.array([w.get(a,0) for a in N]); d=c@m; e=np.einsum('a,bac->bc',c,b); o[k]={t:[round(float(v),1) for v in (d[i],*np.percentile(e[:,i],[2.5,97.5]))] for i,t in enumerate(('right','wrong','unfinished'))}; print(k,o[k])
json.dump(o,open(X+'/E-0191/results/acc15.json','w'),indent=1)
