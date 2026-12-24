"""mk194p3.py: step 30 specs, as mk194p2.py (step 29) but the 77 heads of largest E (E77 constants): EA everything | EG the model's own tokens only. 88 MATH + 200 random ZebraLogic items of step 26 (rng 0, drawn over all 546, blind to outcomes), exact state; the 77 slowest heads (S77 constants) lose 5 % of old content per write from: PA everything | PG the model's own generated tokens only (prompt part kept) | PP the prompt part only (ZebraLogic only). -> E-0191/specs/p29_ARM_{m,z0,z1}.json; smoke p29_smoke: 4 items x (PA, PG, PP)"""
import json,numpy as np,copy
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=[r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bHF_{k:02d}.json'))['rows']];z=np.load(R+'E-0191/out/coef/E77_lin.npz');H=[[int(l),int(h)] for l,h in np.argwhere(z['a']!=0)];assert len(H)==77 and not z['b'].any() and not z['c'].any(),len(H)
M=sorted((r for r in B if r['meta']['task']=='math'),key=lambda r:r['group']);Z=sorted((r for r in B if r['meta']['task']=='zebra'),key=lambda r:r['group']);assert (len(M),len(Z))==(88,546)
Z=[Z[i] for i in np.random.default_rng(0).choice(546,200,replace=False)];ACT='stopq@'+','.join(map(str,range(24)))
def mk(r,a):
    r=copy.deepcopy(r);r['rid']=f"{r['group']}_{a}";r['actions']=[ACT];r['sched']=[];r['meta']=dict(r['meta'],arm=a,heads=H,prompt=int(a!='EG'),src=[] if False else [[0,64]]);r['meta'].pop('res',None);return r
W=lambda n,rows:(json.dump({'plan':'HX1017','rows':rows},open(R+f'E-0191/specs/p29_{n}.json','w')),print(n,len(rows)))
for a in('EA','EG'):
    W(a+'_m',[mk(r,a) for r in M])
    W(a+'_z0',[mk(r,a) for r in Z[:100]]);W(a+'_z1',[mk(r,a) for r in Z[100:]])
