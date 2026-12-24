"""mk194v.py: step 18. LC9_lin.npz = the full mean write law (a, b, c) of plan C9, head by head from the plan whose width the head took (as mk194t.py: HX1017 first, then DB7, W5S); LD9 the same for D9; specs fLC9_*, fLD9_* = the exact-state specs of the other law arms. Prints how far the laws of a width differ between plans"""
import json,numpy as np,torch
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=R+'E-0191/out/coef/';PF={'HX1017':'E-0183/plans/HX1017.pt','DB7':'E-0189/plans/DB7.pt','W5S':'E-0190/plans/W5S.pt'}
wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']);W={n:wd(f) for n,f in PF.items()};L={n:dict(np.load(C+n+'_lin.npz')) for n in PF}
for p in('C9','D9'):
    w=wd(f'E-0194/{p}.pt');o={x:np.full((24,32),np.nan,np.float32) for x in'abc'};s=np.full((24,32),'',object)
    for n in PF:
        m=(W[n]==w)&(s=='');s[m]=n
        for x in'abc': o[x][m]=L[n][x][m]
    assert (s!='').all() and all(np.isfinite(v).all() for v in o.values());np.savez(C+f'L{p}_lin.npz',**o);print(p,{n:int((s==n).sum()) for n in PF},{x:round(float(o[x].sum()),2) for x in o},'HX',{x:round(float(L['HX1017'][x].sum()),2) for x in'abc'})
    for k in('0a','0b','1a','1b'): open(R+f'E-0191/specs/fL{p}_{k}.json','w').write(open(R+f'E-0191/specs/fL22_{k}.json').read())
for u,v in(('HX1017','DB7'),('HX1017','W5S'),('DB7','W5S')): m=W[u]==W[v];print(u,v,'same width',int(m.sum()),{x:round(float(np.corrcoef(L[u][x][m],L[v][x][m])[0,1]),3) for x in'abc'})
