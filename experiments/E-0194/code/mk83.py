"""mk83.py: step 83. (1) law A2U_lin.npz = mean write law a, b, c of the compensated codec at the widths A2, head by head from the uniform-width maps U{w}u (as FU for F1u in mk66.py, and as mk78.py's own loss of A2). (2) maps b83_{NM,NE,NA,ONE}.npz, s [24, 32].
(3) specs b{NM,NE,NA}_{00..07}.json = rows, seeds, meta, chunks of bA2F_*, freed layers from token 2 (as step 68), n_end 8192. (4) smoke, 8 rows, 1,200 tokens: s83_ref (rcmp78), s83_one, s83_off (rmix83 and mix79), s83_nm, s83_ne, s83_na. Container"""
import json,numpy as np,torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';S=R+'E-0191/specs/';s=open(R+'work/rloop/experiments/E-0194/code/law194.py').read();exec(s[s.index('def law(f):'):s.index('own=')])
p=torch.load(R+'E-0194/A2.pt',weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);assert w.shape==(24,32);BW=(2,3,4,6,8);assert set(np.unique(w))<=set(BW)
mem=np.load(C+'RES16.npz')['mem'];X=np.load(C+'RES78.npz')['A2F'];l=sum(np.where((w==q)[...,None],law(R+f'E-0194/law/U{q}u.jsonl.gain.npz')[0],0) for q in BW);v=np.load(C+'FU_lin.npz');d={k:v[k] for k in v};d.update({x:l[...,i].astype(v[x].dtype) for i,x in enumerate('abc')});assert np.isfinite(l).all();np.savez(C+'A2U_lin.npz',**d)
a=l[...,0];t=(1+a)*(1+X)-1;print('law A2U sums a b c',l.sum((0,1)).round(2).tolist(),'a min %.4f max %.4f'%(a.min(),a.max()),'| with the loss, sum %.2f'%t.sum(),'| heads whose own gain with law and loss exceeds the native decay 1 / memory:',[(int(i),int(h),int(w[i,h]),round(float(t[i,h]),5),round(float(mem[i,h]))) for i,h in np.argwhere(t>1/mem)])
rho=np.vectorize({2:.291,3:.098,4:.045,6:.011,8:.0028}.get)(w);mid=np.zeros((24,32),bool);mid[8:16]=True;rg=np.random.default_rng(83);e=np.zeros(768,bool)
FILL={4:{3:2,6:6}}      # layers 8-15 hold 43 four-bit heads, the other 16 layers only 35: all 35 are taken and the 8 missing ones replaced by 2 three-bit and 6 six-bit heads (squared residual .020 for .016)
want={q:int((mid&(w==q)).sum()) for q in BW};have={q:int((~mid&(w==q)).sum()) for q in BW};print('width: heads in 8-15',want,'outside',have);take=dict(want)
for q in BW:
    if want[q]>have[q]: assert sum(FILL[q].values())==want[q]-have[q];take[q]=have[q];[take.__setitem__(z,take[z]+m) for z,m in FILL[q].items()]
assert sum(take.values())==mid.sum() and all(take[q]<=have[q] for q in BW),(take,have)
for q in BW: e[rg.choice(np.flatnonzero(~mid&(w==q)),take[q],replace=False)]=True
F=dict(NM=mid,NE=e.reshape(24,32),NA=np.ones((24,32),bool),ONE=np.zeros((24,32),bool));LY={}
for n,f in F.items():
    np.savez(S+f'b83_{n}.npz',s=np.where(f,0,1).astype(np.float32));LY[n]=[i for i in range(24) if f[i].any()] or list(range(24));z=lambda m:round(float((rho[f&m]**2).sum()),3);print(n,'freed heads',int(f.sum()),'by width',{q:int((f&(w==q)).sum()) for q in BW},'of',{q:int((w==q).sum()) for q in BW},'| sum of squared one-write residual removed %s of %.3f'%(z(True),(rho**2).sum()),'in slow heads (memory > 40, %d heads) %s'%((f&(mem>40)).sum(),z(mem>40)),'| heads with extra loss among them',int((f&(X<0)).sum()),'their sum x %.2f'%X[f].sum(),'| layers',LY[n],'heads per layer',f.sum(1).tolist())
sc=lambda n:[[1,['rsr']],[2,['stopq@'+','.join(map(str,LY[n]))]]];Q={}
for k in range(8):
    J=json.load(open(S+f'bA2F_{k:02d}.json'));assert J['plan']=='A2'
    for r in J['rows']: assert r['sched']==[[1,['rsr']]] and not r['actions'] and not r['hist'] and r['meta']['res']=='A2F' and r['meta']['gate']==1;Q[r['group']]=r
    for n in('NM','NE','NA'): json.dump(dict(plan='A2',smap='b83_'+n,rows=[dict(r,sched=sc(n),n_end=8192) for r in J['rows']]),open(S+f'b{n}_{k:02d}.json','w'))
assert len(Q)==634;M=[g for g in Q if Q[g]['meta']['task']=='math'][:2];G=['s2fz187000','s2fz187028','s2fz187035','s2fz187077','s2fz187084','s2fz187140']+M;o=lambda n,m={}:[dict(Q[g],sched=sc(n) if n else [[1,['rsr']]],n_end=1200,meta=dict(Q[g]['meta'],**m)) for g in G]
for f,n,m in(('ref',None,{}),('one','ONE',{}),('off','NM',dict(res=None)),('nm','NM',{}),('ne','NE',{}),('na','NA',{})): json.dump(dict(plan='A2',smap=n and 'b83_'+n,rows=o(n,m)),open(S+f's83_{f}.json','w'))
print('specs ok, smoke rows',G)
