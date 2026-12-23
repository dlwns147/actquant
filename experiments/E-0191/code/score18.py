"""score18.py: step 18 (plan.md). LLR = log p(plan) - log p(exact) of the forced token, on exact's own closed texts. Primary: sum over the last 64 tokens to and with </think>, contrast plan - HX1017;
control: mean over the earlier 64-token windows after token 1,024. 95 % by item bootstrap"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; O='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/'; sfx=sys.argv[1:] ; E={}
for k in (0,1):
    for r in map(json.loads,open(D+f'E-0190/out/d/EE_{k}.jsonl')): E[k,r['group']]=r
Z={}; it={}; o={}
for p in ('HX1017','W5S','DB7'):
    for r in map(json.loads,open(O+f'calls/px_out/px_{p}.jsonl')):
        m=r['meta']; e=E[m['k'],r['group']]; c=m['c']; assert r['gen'][:c+1]==e['gen'][:c+1] and len(r['st'])>=c
        a=np.array(r['st'])[:c]; b=np.array(e['st'])[:c]
        if m['arm']=='EX': o.setdefault('exact rows against saved, mean |d log p|',[]).append(float(np.abs(a[:,0]-b[:,0]).mean())); continue
        Z[p,m['k'],r['group']]=(a[:,0]-b[:,0],a[:,1]-b[:,1]); it[m['k'],r['group']]=m['item']
T=sorted(it); I=sorted(set(it.values())); J={i:[n for n,t in enumerate(T) if it[t]==i] for i in I}; rng=np.random.default_rng(0); BS=[np.concatenate([J[i] for i in rng.choice(I,len(I))]) for _ in range(5000)]
ci=lambda x:[round(float(v),3) for v in (x.mean(),*np.percentile([x[b].mean() for b in BS],[2.5,97.5]))]
def seg(p,w): return np.array([Z[(p,)+t][0][-w:].sum() for t in T])
def ctl(p,w): 
    v=[]
    for t in T: x=Z[(p,)+t][0]; x=x[1024:-512]; n=len(x)//w; v.append(x[:n*w].reshape(n,w).sum(1).mean() if n else np.nan)
    return np.array(v)
o['texts']=len(T)
for p in ('HX1017','W5S','DB7'): o[p+' LLR last 64']=ci(seg(p,64)); o[p+' last token </think>']=ci(seg(p,1)); o[p+' control 64']=ci(np.nan_to_num(ctl(p,64)))
for p in ('W5S','DB7'):
    o[p+' - HX1017']={f'last {w}':ci(seg(p,w)-seg('HX1017',w)) for w in (1,4,16,64,128,256,512)}; o[p+' - HX1017']['control 64']=ci(np.nan_to_num(ctl(p,64)-ctl('HX1017',64)))
    u=np.isfinite(ctl(p,64)); x=np.where(u,(seg(p,64)-np.nan_to_num(ctl(p,64)))-(seg('HX1017',64)-np.nan_to_num(ctl('HX1017',64))),0); bb=[x[b].sum()/max(u[b].sum(),1) for b in BS]; f=[round(float(v),3) for v in (x.sum()/u.sum(),*np.percentile(bb,[2.5,97.5]))]; o[p+' last 64 minus control, against HX1017']=f+[int(u.sum())]
    q=o[p+' - HX1017']['last 64']; o[p+' verdict']=('LOCAL' if f[0]<=-0.7 and f[2]<0 else 'ORDINARY DEFICIT') if q[0]<=-0.7 and q[2]<0 else 'NOT LOCAL' if q[1]>-0.7 else 'UNDECIDED'
print(json.dumps(o,indent=1)); json.dump(o,open(O+'results/step18.json','w'),indent=1)
