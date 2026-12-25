"""mk103c.py: step 103c, why wide states are underpriced (container, CPU). Plans from all heads 4 bit: U4S = the heads that HX1017, A2 and DB7 all give >= 6 bits raised to 6; U4R = as many other heads raised to 6 (same layer where it has enough, else the nearest layer; default_rng(1031)); U6 = all heads 6 bit.
Constants from the uniform maps as mk103.py. Specs n103_{U4S,U4R,U6}: rows E, F and the lane without KV narrowing, 32 texts, s 2,048 / 4,096 / 6,144"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M
A,SD,CD,W=M.A,M.SD,M.CD,M.W;L=lambda p:torch.load(A+M.PL[p],map_location='cpu',weights_only=False)
b_=lambda q:np.stack([np.asarray(q['plan'][j][0]) for j in sorted(q['plan'])]).astype(int)
S=np.stack([b_(L(p)) for p in('HX1017','A2','DB7')]).min(0)>=6;g=np.random.default_rng(1031);R=np.zeros_like(S)
for j in range(24):
    for _ in range(int(S[j].sum())):
        for d in range(24):
            c=[(l,h) for l in {j-d,j+d} if 0<=l<24 for h in range(32) if not S[l,h] and not R[l,h]]
            if c: R[c[g.integers(len(c))]]=1;break
assert S.sum()==R.sum()==58 and not (S&(R>0)).any();print('raised heads by layer',S.sum(1).tolist(),'control',R.sum(1).tolist())
U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W};src=json.load(open(SD+'n103_U4.json'));keep=[r for r in src['rows'] if r['meta']['lane'] in('E','F')]
for p,b in dict(U4S=np.where(S,6,4),U4R=np.where(R>0,6,4),U6=np.full((24,32),6)).items():
    q=L('U4');k=sorted(q['plan'])
    for i,j in enumerate(k):
        o=q['plan'][j][0];n=torch.as_tensor(b[i]).to(o.dtype) if torch.is_tensor(o) else b[i].astype(np.asarray(o).dtype);q['plan'][j]=(n,)+tuple(q['plan'][j][1:])
    f=A+f'E-0194/{p}.pt'
    if not os.path.exists(f): torch.save(q,f)
    o=torch.load(f,map_location='cpu',weights_only=False);assert all(np.array_equal(np.asarray(o['plan'][j][1]),np.asarray(q['plan'][j][1])) for j in k);assert (b_(torch.load(f,weights_only=False))==b).all()
    c={x:sum(np.where(b==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')};np.savez(CD+f'P103_{p}_cmp.npz',**c,kap=.5,tau=.05,plan=p)
    F=[r for r in keep if r['meta']['lane']=='F'];rows=keep+[dict(r,rid=f"{r['group']}_none",meta=dict(r['meta'],lane='none',kv=[],null=0)) for r in F]
    json.dump(dict(plan=p,cmp='P103_'+p,s=src['s'],hor=src['hor'],end=src['end'],rows=rows),open(SD+f'n103_{p}.json','w'));B=sum(int(v)*2048+256+(1024 if v==2 else 256) for v in b.ravel())+8*264*768+96;print(p,len(rows),'rows, state bytes',B,'other plan keys',[x for x in q if x!='plan'])
