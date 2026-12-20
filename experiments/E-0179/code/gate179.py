import numpy as np, torch, json

def rk(x): return np.argsort(np.argsort(x)).astype(float)
def spearmanr(x,y): return (np.corrcoef(rk(x),rk(y))[0,1], float('nan'))
def kendalltau(x,y):
    n=len(x); s=sum(np.sign(x[i]-x[j])*np.sign(y[i]-y[j]) for i in range(n) for j in range(i+1,n)); return (s/(n*(n-1)/2),)
c=np.load('/SSD/actquant_rloop/E-0179/agg/cost179.npz'); C7=np.load('/SSD/actquant_rloop/E-0128/p52/calib152.npz')['cost'].astype(float)
WL=[2,3,4,6,8]
EXCL=__import__('os').environ.get('EXCL','').split(',')
miss={'HX1017':.87598,'R6':.88574,'R5':.89258,'d':.90332,'R7':.90625,'c':.90918,'SHAM':.91211,'DB7':.91406,'RS':.91895,'R1':.92383,'R2':.92480,'R4':.92578,'b':.92676,'R3':.94141,'a':.94531,'G7':.95312}
miss={k:v for k,v in miss.items() if k not in EXCL}
def bits(f): d=torch.load(f,map_location='cpu',weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
rows={}
for p in miss:
    b=bits(f'/SSD/actquant_rloop/E-0172/plans/{p}.pt'); idx=np.array([WL.index(x) if x in WL else -1 for x in b]); m=idx>=0
    s=lambda T: float(T[np.arange(768)[m],idx[m]].sum())
    e8=float(C7[np.arange(768)[m],idx[m]].sum())
    rows[p]=dict(miss=miss[p],C1=s(c['c1']),C2=s(c['c2']),eq8=e8,n16=int((~m).sum()))
y=np.array([r['miss'] for r in rows.values()])
for k in ('C1','C2','eq8'):
    x=np.array([r[k] for r in rows.values()]); print(k,'spearman %.3f p %.3f'%spearmanr(x,y),'kendall %.3f'%kendalltau(x,y)[0])
# pairs separated by >2 paired SE ~ use |dmiss|>0.02 as resolved
names=list(rows); agree={k:[0,0] for k in ('C1','C2','eq8')}; dis=[0,0]
for i in range(len(names)):
    for j in range(i+1,len(names)):
        a,b=rows[names[i]],rows[names[j]]; dy=a['miss']-b['miss']
        if abs(dy)<0.02: continue
        for k in agree: agree[k][0]+=np.sign(a[k]-b[k])==np.sign(dy); agree[k][1]+=1
        if np.sign(a['C2']-b['C2'])!=np.sign(a['eq8']-b['eq8']): dis[1]+=1; dis[0]+=np.sign(a['C2']-b['C2'])==np.sign(dy)
print({k:'%d/%d'%tuple(v) for k,v in agree.items()},'C2 vs eq8 disagree pairs: C2 right %d/%d'%tuple(dis))
for p,r in rows.items(): print(p, r)
