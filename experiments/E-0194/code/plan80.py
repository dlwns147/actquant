"""plan80.py: post hoc, records only: the compensated 7 MB plans: two-bit heads and mean one-write residual by band, against right by 8,192 (own answers) and thinking closed by 4,096 / 8,192 on the 546 development puzzles. CPU container"""
import torch,json,glob,os,numpy as np
A='/SSD/actquant_rloop/';W=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
Z=np.load(A+'work/rloop/experiments/E-0128/results/p52/calib152.npz');c=Z['cost'].astype(float);co={int(w):i for i,w in enumerate(Z['widths'])};L=np.arange(768)//32;rho={2:.291**2,3:.098**2,4:.045**2,6:.011**2,8:.0028**2,16:0}
mem=np.load(A+'E-0191/out/coef/RES16.npz')['mem'].ravel()
P=dict(HC=('E-0183/plans/HX1017.pt','HC_0'),C9u=('E-0194/C9.pt','C9u_0'),D9u=('E-0194/D9.pt','D9u_0'),DB7u=('E-0189/plans/DB7.pt','DB7u_0'),DB7v=('E-0189/plans/DB7.pt','DB7v_0'),F1u=('E-0194/F1.pt','F1u_0'),A2u=('E-0194/A2.pt','A2u_0'),DBX=('E-0189/plans/DB7.pt','DBX_0'),HX_bare=('E-0183/plans/HX1017.pt',None),C9_bare=None)
for n,v in P.items():
    if not v or not v[1]: continue
    b=W(v[0]);s=''
    G={}
    for f in glob.glob(A+f'E-0194/b/{v[1]}?.jsonl'):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': g=r['gen'];G[r['group']]=(g.index(248069) if 248069 in g else 10**9,len(r['meta']['gold']['rows']))
    x=np.array(list(G.values()));big=x[:,1]>=5
    for a in(0,8,16): m=(L>=a)&(L<a+8);s+=' | %d-%d: 2 bit %d, 3 bit %d, noise %.2f, noise x slow(mem>40) %.2f, dmg %.2f'%(a,a+7,(b[m]==2).sum(),(b[m]==3).sum(),sum(rho[int(w)] for w in b[m]),sum(rho[int(w)] for w in b[m&(mem>40)]),sum(c[i,co[int(b[i])]] for i in np.where(m)[0]))
    print('%-5s'%n,len(x),'closed 4,096 %.1f; 5-6 houses by 8,192 %.1f'%(100*(x[:,0]<=4096).mean(),100*(x[big,0]<=8192).mean()),s)
