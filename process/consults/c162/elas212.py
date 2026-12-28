"""elas212.py: extra length an arm induces, by task: mean of min(new tokens, common wall) minus X's at .50, paired by item and seed (no censoring: the wall is at or below every arm's own). Post hoc, 12-28 16:0x; asked for by ideas i3/outside. Positive = texts got LONGER"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
L=lambda n:json.load(open(D+n+'.json'))['rows'] if os.path.exists(D+n+'.json') else None
W=dict(a=(4300,2500),b=(11000,9300),c=(22200,20900));P={}
for c,(w,wn) in W.items():
    A={r+a:L(c+r+a) for r in('50','60','70','80') for a in 'XOZVTNG'};A={k:v for k,v in A.items() if v};X=A['50X']
    for k,V in A.items():
        if k=='50X' or set(V)!=set(X): continue
        dl=wn if k in('50N',) else w
        if k=='50G': continue
        for t in('math','zebra'):
            J=sorted({i[:-2] for i in X if X[i]['task'].startswith(t)})
            z=np.array([np.mean([min(V[j+s]['n'],dl)-min(X[j+s]['n'],dl) for s in('#1','#2')]) for j in J])/dl*100
            P.setdefault((k,t),[]).append((c,z))
for k in('50O','50Z','50V','50T','50N','60X','60O','60Z','60N','60G','70X'):
    for t in('math','zebra'):
        if (k,t) not in P: continue
        o=[]
        for c,z in P[k,t]+([('all',np.concatenate([z for _,z in P[k,t]]))] if len(P[k,t])>1 else []):
            q=z[g.integers(0,len(z),(5000,len(z)))].mean(1);o.append(f"{dict(a='N4',b='N8',c='N16').get(c,c)} {z.mean():+.1f} [{np.percentile(q,2.5):.1f},{np.percentile(q,97.5):.1f}]")
        print(k,'- 50X',t,'length change, % of wall:',' | '.join(o))
