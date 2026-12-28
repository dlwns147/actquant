import sys;sys.path.insert(0,'.')
import numpy as np,json,sched179 as S
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W0=[int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']]
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu('cells_all.npz',[])
f=np.load(D+'E-0194/feat217.npz');half=f['half']
for c,T in(('a50',5120),('a60',5120),('b50',12288),('b60',12288),('c50',24576)):
    r=json.load(open(D+f'E-0191/specs/q179{c}X0.json'))['rows'];z=sorted(r,key=lambda y:len(y['prompt_ids']))[100];p=len(z['prompt_ids']);M=z['meta']['M']
    E,e=S.solve('Q',M,p,T,st,kv,m,0);w=np.full(768,8)
    fst={}
    for n,k,i,b in E:
        if k=='s': w[i]=b
    two=w==2
    print(c,'p',p,'held',e-p,'end widths',{b:int((w==b).sum()) for b in(8,6,4,3,2)},'| 162 at',{b:int((w[W0]==b).sum()) for b in(8,6,4,3,2)},'| 2 bit: fast',int((two&(half<32)).sum()),'slow',int((two&(half>=32)).sum()),'| layer 0 widths',{b:int((w[:32]==b).sum()) for b in(8,6,4,3,2)},flush=True)
    # price per byte of heads by step at end
    d=[(st[i,4]-st[i,0]) if 0 else 0 for i in range(0)]
print('widths order',S.W, 'damage a token: all at X end b50 vs set162 at 2:',float(sum(st[i,0]-st[i,4] for i in W0)),'all 768 at 2:',float((st[:,0]-st[:,4]).sum()),'KV all 3',float(kv[:,0].sum()),'KV all 2 extra',float(kv[:,1].sum()))
