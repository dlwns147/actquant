"""score19.py: step 19 (plan.md). d(arm) = (last 64 - own control windows) of log p, arm - HX1017 deployed; recovery = d(arm) - d(W5S); item bootstrap. Also the parts: </think>, newline before it, last 16"""
import json,os,numpy as np
O='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/'; Z={}; it={}
F=dict(HX1017='px_HX1017',W5S='px_W5S',DB7='px_DB7',W5S_p2='pc_W5S_p2',W5S_oa='pc_W5S_oa',W5S_ou='pc_W5S_ou',HX1017_p2='pc_HX1017_p2',W5S_ub='pc_W5S_ub',W5S_uc='pc_W5S_uc',W5S_ud='pc_W5S_ud',W5S_ue='pc_W5S_ue')
for a,f in F.items():
    f=O+f'calls/px_out/{f}.jsonl'
    if not os.path.exists(f+'.info.json'): continue
    for r in map(json.loads,open(f)):
        m=r['meta']; t=(m['k'],r['group']); it[t]=m['item']; k=a if m['arm']=='P' else 'EX'
        if k=='EX' and a!='HX1017': continue
        Z[k,t]=np.array(r['st'])[:m['c'],0]
T=sorted({t for a,t in Z if a=='W5S' and len(Z[a,t])-512-1024>=64}); I=sorted({it[t] for t in T}); J={i:[n for n,t in enumerate(T) if it[t]==i] for i in I}; rng=np.random.default_rng(0); BS=[np.concatenate([J[i] for i in rng.choice(I,len(I))]) for _ in range(5000)]
ci=lambda x:[round(float(v),2) for v in (x.mean(),*np.percentile([x[b].mean() for b in BS],[2.5,97.5]))]
def q(a,t): x=Z[a,t]-Z['HX1017',t]; c=x[1024:-512]; n=len(c)//64; k=c[:n*64].sum()/n; return x[-64:].sum()-k,x[-64:].sum(),k,x[-1],x[-2],x[-16:].sum(),x[-512:].sum()-8*k
A=[a for a in F if (a,T[0]) in Z and a!='HX1017']; V={a:np.array([q(a,t) for t in T]) for a in A}; N=['d','last 64','control 64','</think>','token before','last 16','last 512 - control']; o=dict(texts=len(T))
for a in A: o[a]={n:ci(V[a][:,i]) for i,n in enumerate(N)}; print(a,o[a])
for a in A:
    if a.startswith('W5S_'): o['recovery '+a]={n:ci(V[a][:,i]-V['W5S'][:,i]) for i,n in enumerate(N)}; print('recovery',a,o['recovery '+a])
for a in ('W5S_p2','W5S_oa','W5S_ou','W5S_ub','W5S_uc','W5S_ud','W5S_ue'):
    if a in V: r=o['recovery '+a]['d']; o['verdict '+a]='PASS' if r[0]>=1.3 and r[1]>0 else 'NOT' if r[2]<1.3 else 'open'; print(a,o['verdict '+a])
json.dump(o,open(O+'results/step19.json','w'),indent=1)
