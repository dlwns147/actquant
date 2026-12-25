"""mk91.py: step 91. DB7 and HX1017, all 768 heads freed of the codec's residual (rmix83.py, map b83_NA, FP32 slab from token 2), mean law only: as deployed (r) or compensated (c), composed head by head from the uniform maps E-0194/law/U{w}.jsonl / U{w}u.jsonl.
-> coef D0r, D0c, H0r, H0c _lin.npz; specs b{ARM}_{00..07}.json (rows, seeds of bDB7v / bA2F, no extra loss, n_end 8192); smoke s91_{ARM}.json 8 rows, 1,200 tokens. Container"""
import json,numpy as np,torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';S=R+'E-0191/specs/';s=open(R+'work/rloop/experiments/E-0194/code/law194.py').read();exec(s[s.index('def law(f):'):s.index('own=')])
BW=(2,3,4,6,8);U={(q,u):law(R+f'E-0194/law/U{q}{u}.jsonl.gain.npz')[0] for q in BW for u in('','u')};v=np.load(C+'FU_lin.npz');ALL=','.join(map(str,range(24)));sc=[[1,['rsr']],[2,['stopq@'+ALL]]]
rows=[json.load(open(S+f'bA2F_{k:02d}.json'))['rows'] for k in range(8)]
for a,p in(('D0','E-0189/plans/DB7.pt'),('H0','E-0183/plans/HX1017.pt')):
    z=torch.load(R+p,weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(z[k][0]) for k in sorted(z)]).astype(int);assert w.shape==(24,32) and set(np.unique(w))<=set(BW)
    m=np.load(C+('DB7' if a=='D0' else 'HX1017')+'_lin.npz')
    for t,u in(('r',''),('c','u')):
        l=sum(np.where((w==q)[...,None],U[q,u],0) for q in BW);assert np.isfinite(l).all();d={k:v[k] for k in v};d.update({x:l[...,i].astype(v[x].dtype) for i,x in enumerate('abc')});np.savez(C+f'{a}{t}_lin.npz',**d)
        print(a+t,'sum a b c',l.sum((0,1)).round(2).tolist(),'a min/max',l[...,0].min().round(3),l[...,0].max().round(4),'| corr with the law measured inside the deployed plan',[round(float(np.corrcoef(l[...,i].ravel(),m[x].ravel())[0,1]),3) for i,x in enumerate('abc')],'its sums',[round(float(m[x].sum()),2) for x in 'abc'])
        n=a+t;f=lambda r,e:dict(r,sched=sc,n_end=e,meta=dict(r['meta'],res=None))
        for k in range(8): assert all(r['sched']==[[1,['rsr']]] and not r['hist'] and not r['actions'] for r in rows[k]);json.dump(dict(plan='DB7' if a=='D0' else 'HX1017',smap='b83_NA',rows=[f(r,8192) for r in rows[k]]),open(S+f'b{n}_{k:02d}.json','w'))
        json.dump(dict(plan='DB7' if a=='D0' else 'HX1017',smap='b83_NA',rows=[f(r,1200) for r in rows[0][:8]]),open(S+f's91_{n}.json','w'))
print('rows',sum(map(len,rows)))
