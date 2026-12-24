import numpy as np,torch,json,glob,os
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';mem=np.load(C+'RES16.npz')['mem'];A={w:np.load(C+f'U{w}_lin.npz')['a'] for w in(2,3,4,6,8)};b0=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
d=lambda f:{w['id']:w for w in map(json.loads,open(f))}
def br(a,p):
    f=R+(f'E-0190/results/s2/pu_{a}_zebra.jsonl' if a=='RSR' else f'E-0190/results/s3/pu_{a}_zebra.jsonl' if a=='DBR' else f'E-0194/b/results/pu_{a}_zebra.jsonl')
    if not os.path.exists(f): return None
    v=list(d(f).values());return 'finished wrong %d, unparsed %d, capped %d'%(sum(x['value']<1 and not x['hit_cap'] for x in v),sum((not x['parsed']) and not x['hit_cap'] for x in v),sum(x['hit_cap'] for x in v))
for n,f,a in(('HX1017','E-0183/plans/HX1017.pt','RSR'),('DB7','E-0189/plans/DB7.pt','DBR'),('F0','E-0194/F0.pt','F0'),('F1','E-0194/F1.pt','F1'),('C9','E-0194/C9.pt','C9u'),('D9','E-0194/D9.pt','D9u')):
    b=b0(f);a_=sum(np.where(b==w,A[w],0) for w in A);t=(a_<-.01)&(mem>40);print(n,'long-memory heads that forget: layers 0-9 %d, 10-17 %d, 18-23 %d'%tuple(int(t[s].sum()) for s in(slice(0,10),slice(10,18),slice(18,24))),'| sum a x min(mem,300) in 10-17: %.0f'%((a_*np.minimum(mem,300)*(a_<0))[10:18].sum()),'| puzzles',br(a,f))
