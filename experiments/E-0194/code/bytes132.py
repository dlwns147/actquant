import torch
A='/SSD/actquant_rloop/'
HB=lambda b:b*2048+256+(1024 if b==2 else 256)
def fl(x):
    if hasattr(x,'tolist'): x=x.tolist()
    if isinstance(x,dict): x=list(x.values())
    return [z for y in x for z in fl(y)] if isinstance(x,(list,tuple)) else [x]
for n,p in (('E32','E-0194/E32.pt'),('D32e','E-0194/D32e.pt'),('DB7','E-0189/plans/DB7.pt'),('HX1017','E-0183/plans/HX1017.pt'),('I7','E-0194/I7.pt')):
    d=torch.load(A+p,weights_only=False);P=d['plan'];e=P[0] if isinstance(P,(list,tuple)) else list(P.values())[0]
    if n=='E32': print(type(P),type(e),str(e)[:300],d['bits'])
    v=[int(x) for q in P.values() for x in q[0].tolist()];b=sum(map(HB,v))+8*264*768+96
    print(n,len(v),{k:v.count(k) for k in sorted(set(v))},b,b-6997856)
