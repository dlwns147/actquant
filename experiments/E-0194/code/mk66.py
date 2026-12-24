"""mk66.py: step 66 laws HU, FU, FUm, FUr -> E-0191/out/coef/*_lin.npz; specs t66_{ARM}_{0..3}.json. Container"""
import json,numpy as np,torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';s=open(R+'work/rloop/experiments/E-0194/code/law194.py').read();exec(s[s.index('def law(f):'):s.index('own=')])
wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
U={w:law(R+f'E-0194/law/U{w}u.jsonl.gain.npz')[0] for w in(2,3,4,6,8)};v=np.load(C+'LMa0_lin.npz');print('fields',{k:v[k].shape for k in v});mem=np.load(C+'RES16.npz')['mem']
co=lambda W:sum(np.where((W==w)[...,None],U[w],0) for w in U);h=co(wd('E-0183/plans/HX1017.pt'));f=co(wd('E-0194/F1.pt'));own=law(R+'E-0194/law/F1u.jsonl.gain.npz')[0]
for i,x in enumerate('abc'): print(x,'F1u composed against its own measured law: r %.3f sums %.2f %.2f'%(np.corrcoef(f[...,i].ravel(),own[...,i].ravel())[0,1],f[...,i].sum(),own[...,i].sum()))
mid=np.zeros((24,32),bool);mid[8:16]=True;L=lambda a:1-np.exp(np.minimum(a,0)*np.minimum(mem,16384))
A=dict(HU=(h[...,0],h),FU=(f[...,0],f),FUm=(np.where(mid,h[...,0],f[...,0]),f),FUr=(np.where(mid,f[...,0],h[...,0]),f))
for n,(a,l) in A.items():
    d={k:v[k] for k in v};d.update(a=a.astype(v['a'].dtype),b=l[...,1].astype(v['b'].dtype),c=l[...,2].astype(v['c'].dtype));np.savez(C+n+'_lin.npz',**d);q=L(a)>.5;print(n,'sums a b c %.2f %.2f %.2f'%tuple(d[k].sum() for k in 'abc'),'heads losing over half, layers 0-7 / 8-15 / 16-23:',[int(q[x:x+8].sum()) for x in(0,8,16)],'a > .02:',int((a>.02).sum()),'a max %.3f min %.3f'%(a.max(),a.min()))
rows=[r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bHC_0{k}.json'))['rows'] if r['meta']['task']=='zebra'];assert len(rows)==546
al=json.load(open(R+'E-0191/specs/p45_LMa0_z0.json'))['rows'][0]['actions']
for n in A:
    o=[dict(r,rid=r['group']+'_'+n,actions=al,sched=[],n_end=4200,meta=dict(r['meta'],plan=n)) for r in rows]
    for i in range(4): json.dump(dict(plan='HX1017',rows=o[i::4]),open(R+f'E-0191/specs/t66_{n}_{i}.json','w'))
