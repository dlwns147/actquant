"""read300g.py: step 300 b, whole span = the frozen reading of mk300g.py (written before output)"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_fG';I=json.load(open('../info300g.json'));LIM=dict(N4=5120,N8=12288);M={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for f in z.files:
        if '_300g' not in f: continue
        q,a=f[:-2].split('_300g')
        if a!='R': e,t=I[f];M.setdefault(a,{})[q]=(z[f][:,2],t,min(e,LIM[a[1:3]]))
G=sorted(M['XN4_50']);ix=np.random.default_rng(0).integers(0,len(G),(20000,len(G)));print('texts',len(G))
for c in('N4','N8'):
    for u,v0 in(('F','X'),('G','F'),('G','X')):
        R=[]
        for nm,lo in(('last half (frozen)',.5),('whole span',0.),('last tenth, told',.9)):
            x=[];y=[]
            for g in G:
                v,t,e=M[f'{v0}{c}_50'][g];w,_,e2=M[f'{u}{c}_50'][g];E=min(e,e2);a=t+int(lo*max(0,E-t));x.append(v[a:E].sum());y.append(w[a:E].sum())
            x,y=np.array(x),np.array(y);r=y[ix].sum(1)/x[ix].sum(1);R.append((y.sum()/x.sum(),*np.quantile(r,[.025,.975])));print(c,u,'/',v0,nm,'%.3f [%.3f, %.3f]'%R[-1])
