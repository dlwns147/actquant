"""mk194p4.py: step 32 specs: loss of old content only while thinking (lin194g.py). NEW 200 ZebraLogic items (rng 1, drawn from the 346 not used in steps 29, 30) + the 88 MATH; ET = the 77 heads of largest E, PT = the 77 slowest, EB = E77 with the loss on throughout, new puzzles only (reference for the harm on these items)"""
import json,numpy as np,copy
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=[r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bHF_{k:02d}.json'))['rows']];hd=lambda n:[[int(l),int(h)] for l,h in np.argwhere(np.load(R+f'E-0191/out/coef/{n}_lin.npz')['a']!=0)]
M=sorted((r for r in B if r['meta']['task']=='math'),key=lambda r:r['group']);Z=sorted((r for r in B if r['meta']['task']=='zebra'),key=lambda r:r['group']);u=set(np.random.default_rng(0).choice(546,200,replace=False).tolist());v=[i for i in range(546) if i not in u];assert len(v)==346
Z=[Z[i] for i in np.random.default_rng(1).permutation(v)[:200]];ACT='stopq@'+','.join(map(str,range(24)))
def mk(r,a,H): r=copy.deepcopy(r);r['rid']=f"{r['group']}_{a}";r['actions']=[ACT];r['sched']=[];r['meta']=dict(r['meta'],arm=a,heads=H);r['meta'].pop('res',None);return r
W=lambda n,rows:(json.dump({'plan':'HX1017','rows':rows},open(R+f'E-0191/specs/p32_{n}.json','w')),print(n,len(rows)))
for a,l in(('ET','E77'),('PT','S77'),('EB','E77')):
    H=hd(l);assert len(H)==77
    if a!='EB': W(a+'_m',[mk(r,a,H) for r in M])
    W(a+'_z0',[mk(r,a,H) for r in Z[:100]]);W(a+'_z1',[mk(r,a,H) for r in Z[100:]])
s=[mk(r,'ET',hd('E77')) for r in Z[:4]+M[:4]]
for r in s: r['n_end']=2500
W('smoke',s)
