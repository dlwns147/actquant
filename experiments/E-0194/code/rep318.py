"""rep318.py (host): why G does not repeat between fQ (step 317 e) and fN runs, text by text; G, R and E rows only, N is not read"""
import numpy as np,pairsx as P,json
e='.jsonl.sxe.npz';D=P.D
for k in range(1,9):
    a,b=np.load(f'{D}q179c50V_fQ{k}{e}'),np.load(f'{D}q179c50V_fN{k}{e}')
    for f in sorted(set(a.files)&set(b.files)):
        if '_300g' not in f: continue
        x,y=a[f],b[f]
        if x.ndim<2 or x.shape!=y.shape: print(k,f,x.shape,y.shape);continue
        n=x.shape[0];d=x[:,2]!=y[:,2];s=[y[i:i+n//4,2].sum()/max(x[i:i+n//4,2].sum(),1e-9) for i in range(0,n-3,n//4)][:4]
        print(k,f[:26],n,'first differing token',int(np.argmax(d)) if d.any() else None,'sum ratio %.4f'%(y[:,2].sum()/max(x[:,2].sum(),1e-9)),'by quarter',np.round(s,3),'max |diff| %.3f at %d'%(abs(x[:,2]-y[:,2]).max(),abs(x[:,2]-y[:,2]).argmax()))
