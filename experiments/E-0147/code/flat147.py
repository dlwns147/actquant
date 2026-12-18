import glob,torch,numpy as np,json
rng=np.random.default_rng(0);res={}
for s in (0,1):
    rows=[]
    for f in sorted(glob.glob(f'/SSD/actquant_rloop/E-0145/out/s{s}_w*_r*.pt')): rows+=torch.load(f,weights_only=False)['rows']
    cells={}
    for r in rows: cells.setdefault((r['layer'],r['head']),{}).setdefault((r['win'],r['t']),{})[r['width']]=abs(r['dL'])
    for c,d in cells.items():
        P={k:v for k,v in d.items() if 2 in v and 3 in v}
        W=sorted({k[0] for k in P}); a=np.array([np.mean([v[2] for k,v in P.items() if k[0]==w]) for w in W]); b=np.array([np.mean([v[3] for k,v in P.items() if k[0]==w]) for w in W])
        n=len(W); idx=rng.integers(0,n,(2000,n)); r=a[idx].mean(1)/b[idx].mean(1)
        lo,hi=np.percentile(r,[2.5,97.5])
        a2=np.array([v[2] for v in P.values()]);b3=np.array([v[3] for v in P.values()])
        res[f's{s} L{c[0]}h{c[1]}']=dict(nwin=n,nsnap=len(P),m2=a.mean(),m3=b.mean(),r=a.mean()/b.mean(),lo=lo,hi=hi,flat=bool(lo<=1<=hi),tail2=a2.max()/np.median(a2),tail3=b3.max()/np.median(b3),med2=float(np.median(a2)),med3=float(np.median(b3)))
        print(s,c,{k:(round(float(v),3) if not isinstance(v,bool) else v) for k,v in res[f's{s} L{c[0]}h{c[1]}'].items()})
