"""mk78.py (dry|go): step 78. RES78.npz = extra loss of old content x = min((1 + a_target) / (1 + a_own) - 1, 0) per head, so that a plan's measured mean loss is at least the target's; laws composed from the uniform-width maps (as mk66.py's FU, HU). A2F = widths A2, F1's loss; A2H = widths A2, HX1017's loss; A2P = widths A2, 5 % per write in the published 77 slowest heads (2612.29580); HCF = widths HX1017, F1's loss. All only while thinking (gate 1). Specs t78_{ARM}_{0..3}.json (546 puzzles, step 68's items and seeds, 4,200 tokens), t78_smoke.json. Container"""
import sys,json,numpy as np,torch
R='/SSD/actquant_rloop/';s=open(R+'work/rloop/experiments/E-0194/code/law194.py').read();exec(s[s.index('import sys'):s.index('own=')]);C=R+'E-0191/out/coef/';S=R+'E-0191/specs/'
wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
U={w:law(R+f'E-0194/law/U{w}u.jsonl.gain.npz')[0] for w in(2,3,4,6,8)};mem=np.load(C+'RES16.npz')['mem'];l=np.arange(24)[:,None]*np.ones((1,32));W=dict(A2=wd('E-0194/A2.pt'),HX=wd('E-0183/plans/HX1017.pt'),F1=wd('E-0194/F1.pt'));a={k:sum(np.where(w==q,U[q][...,0],0) for q in U) for k,w in W.items()}
s77=np.load(C+'S77_lin.npz')['a']!=0;assert s77.sum()==77;ex=lambda o,t:np.minimum((1+t)/(1+o)-1,0);X=dict(A2F=ex(a['A2'],a['F1']),A2H=ex(a['A2'],a['HX']),A2P=np.where(s77,np.minimum(.95/(1+a['A2'])-1,0),0),HCF=ex(a['HX'],a['F1']));PL=dict(A2F='A2',A2H='A2',A2P='A2',HCF='HX1017')
rho={2:.291**2,3:.098**2,4:.045**2,6:.011**2,8:.0028**2}
for n,x in X.items():
    x[x>-5e-4]=0;o=a['HX' if n=='HCF' else 'A2'];w=W['HX' if n=='HCF' else 'A2'];t=(1+o)*(1+x)-1;assert np.isfinite(x).all() and x.min()>=-1
    print(n,'heads with extra loss',int((x<0).sum()),'slow (memory > 40)',int(((x<0)&(mem>40)).sum()),'sum x %.2f, min %.2f'%(x.sum(),x.min()),'by band',[(int(((x<0)&(l>=b)&(l<b+8)).sum()),round(float(x[(l>=b)&(l<b+8)].sum()),2)) for b in(0,8,16)],'mean law a: own %.2f -> %.2f (F1 %.2f, HX %.2f)'%(o.sum(),t.sum(),a['F1'].sum(),a['HX'].sum()),'| noise in slow heads of 8-15: %.2f'%sum(rho[int(q)] for q in w[(l>=8)&(l<16)&(mem>40)]))
if sys.argv[1]=='go':
    np.savez(C+'RES78.npz',**X)
    for n in X:
        for i in range(4):
            J=json.load(open(S+f't68_K1_{i}.json'));o=[dict(r,rid=r['group']+'_'+n,actions=[],sched=[[1,['rsr']]],n_end=4200,meta=dict(r['meta'],plan=n,res=n,gate=1)) for r in J['rows']];json.dump(dict(plan=PL[n],rows=o),open(S+f't78_{n}_{i}.json','w'))
    o=json.load(open(S+'t78_A2F_0.json'));o['rows']=[dict(r,n_end=1200) for r in o['rows'][:6]]+[dict(r,rid=r['group']+'_g0',n_end=1200) for r in json.load(open(S+'t78_A2P_0.json'))['rows'][:2]];json.dump(o,open(S+'t78_smoke.json','w'));print('specs ok')
