import torch,sys
P={}
for n,f in dict(HX1017='/SSD/actquant_rloop/E-0183/plans/HX1017.pt',A2='/SSD/actquant_rloop/E-0194/A2.pt',DB7='/SSD/actquant_rloop/E-0189/plans/DB7.pt').items():
    d=torch.load(f,map_location='cpu',weights_only=False)
    if n=='HX1017': print(type(d),list(d)[:6] if isinstance(d,dict) else '')
    if n=='HX1017': print({k:(type(v).__name__,getattr(v,'shape',len(v) if hasattr(v,'__len__') else v)) for k,v in d.items()})
    v=d['plan'];v=[v[k] for k in sorted(v,key=lambda z:int(str(z)))]
    if n=='HX1017': print(str(v[0])[:300])
    def fl(a):
        if hasattr(a,'flatten'): return [float(z) for z in a.flatten()]
        if isinstance(a,dict): return fl(a[[k for k in('bits','width','widths','w') if k in a][0]] if any(k in a for k in('bits','width','widths','w')) else [a[k] for k in sorted(a)])
        if isinstance(a,(list,tuple)): return sum((fl(z) for z in a),[])
        return [float(a)]
    d=torch.cat([a[0].flatten().float() for a in v])
    P[n]=d;print(n,P[n].shape,P[n].mean().item(),{int(k):int((P[n]==k).sum()) for k in P[n].unique()})
r=lambda x:x.argsort().argsort().float()
for a,b in(('A2','HX1017'),('DB7','HX1017'),('A2','DB7')):
    x,y=P[a],P[b]
    if len(x)==len(y)==768: print(a,b,'same width',(x==y).float().mean().item(),'within 1 bit',((x-y).abs()<=1).float().mean().item(),'corr',torch.corrcoef(torch.stack([x,y]))[0,1].item())
