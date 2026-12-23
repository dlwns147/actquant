"""path193.py: what changes after the switch? saved per-token log p(chosen), log p(</think>), entropy of the 121 forked texts (same forced prefix, same seed)."""
import json, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/out/fork_';A=['NOSW','BULK','FWD','BWD'];X={a:{r['rid']:r for r in map(json.loads,open(D+a+'.jsonl'))} for a in A};K=sorted(X['NOSW']);rng=np.random.default_rng(0)
G=[X['NOSW'][k]['group'] for k in K];U=sorted(set(G));IX=[[i for i,g in enumerate(G) if g==u] for u in U]
def ci(d):
    d=np.array(d,float);s=np.array([np.nansum(d[i]) for i in IX]);n=np.array([np.sum(~np.isnan(d[i])) for i in IX]);j=rng.integers(0,len(U),(4000,len(U)));b=s[j].sum(1)/n[j].sum(1);return '%.3g [%.3g, %.3g]'%(np.nanmean(d),*np.percentile(b,(2.5,97.5)))
def rec(r): s=np.array(r['st']);o=len(r['gen'])-1-len(s)+0;n0=r['t_b']-r['stat_from'];return s[n0-1:] if len(s)>n0 else s   # rows from the first free token on
S={a:{k:rec(X[a][k]) for k in K} for a in A}
print('tokens until the text first differs from NOSW:',{a:np.percentile([next((i for i,(x,y) in enumerate(zip(X[a][k]['gen'][X[a][k]['t_b']:],X['NOSW'][k]['gen'][X[a][k]['t_b']:])) if x!=y),-1) for k in K],(25,50,75)).tolist() for a in A[1:]})
for lo,hi in ((0,256),(256,1024),(1024,4096)):
    print(f'-- free tokens {lo}-{hi}')
    F={}
    for a in A:
        v=[]
        for k in K:
            s=S[a][k][lo:hi]
            if len(s)<32: v.append([np.nan]*6);continue
            p=np.exp(s[:,1]);off=p>.01;v.append([p.sum()/len(s)*1000,off.mean()*1000,p[off].mean() if off.any() else np.nan,s[:,3].mean(),-s[:,0].mean(),(s[:,3]>1).mean()])
        F[a]=np.array(v);print(a,'n',int((~np.isnan(F[a][:,0])).sum()),'close hazard /1000 %.3f | places offering a close /1000 %.2f | p there %.3f | entropy %.3f | surprise %.3f | share entropy>1 %.3f'%tuple(np.nanmean(F[a],0)))
    for a in A[1:]: print('  ',a,'- NOSW hazard',ci(F[a][:,0]-F['NOSW'][:,0]),'offers',ci(F[a][:,1]-F['NOSW'][:,1]),'p there',ci(F[a][:,2]-F['NOSW'][:,2]),'entropy',ci(F[a][:,3]-F['NOSW'][:,3]))
def rep(g):   # share of 8-token pieces seen earlier in the SAME free part
    q=[tuple(g[i:i+8]) for i in range(len(g)-8)];s=set();c=0
    for x in q: c+=x in s;s.add(x)
    return c/max(1,len(q))
def back(r):  # share of 8-token pieces of the free part that already stand in the forced prefix (looks back at old text)
    g=r['gen'];n=r['t_b'];s={tuple(g[i:i+8]) for i in range(n-8)};q=[tuple(g[i:i+8]) for i in range(n,len(g)-8)];return np.mean([x in s for x in q]) if len(q)>32 else np.nan
for nm,f in (('repeats itself',lambda r:rep(r['gen'][r['t_b']:])),('copies the old text',back)):
    v={a:np.array([f(X[a][k]) for k in K]) for a in A};print(nm,{a:round(float(np.nanmean(v[a])),3) for a in A},{a:ci(v[a]-v['NOSW']) for a in A[1:]})
