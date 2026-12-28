"""read243.py (host): step 243 by the rule frozen in mk243.py. KL (uncut || cut, column 2) summed from the first step to min(text end, reach, class length); texts whose sum has no step in it count 0 for all arms alike and are left out of nothing"""
import json,numpy as np,os,sys;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_s';I=json.load(open('../info243.json'));LIM=dict(N4=5120,N8=12288);M={};R1={}
for k in range(1,9):
    if not os.path.exists(D+f'{k}.jsonl.sx.npz'): print('missing',k);continue
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for f in z.files:
        if '_243' not in f: continue
        q,a=f[:-2].split('_243')
        if a=='R': continue
        e,t=I[f];e=min(e,LIM[a[1:3]]);v=z[f];M.setdefault(a,{})[q]=(v[t:e,2].sum() if e>t else 0.,v[t:e,1].sum() if e>t else 0.,max(0,e-t),v[max(t,e-1024):e,2].sum() if e>t else 0.)
G=sorted(next(iter(M.values())));n=len(G);ix=np.random.default_rng(0).integers(0,n,(10000,n));out=[f'{n} texts; mean summed KL over the real schedule'];A={a:np.array([M[a][q] for q in G]) for a in M};LR={}
for c in('N4','N8'):
    for r in(50,55,60):
        t=f'{c}_{r}';out.append(f'{c} .{r}: '+'  '.join(f'{p} {A[p+t][:,0].mean():.1f} (reverse {A[p+t][:,1].mean():.1f})' for p in 'XNT')+f' ; texts with a step {int((A["X"+t][:,2]>0).sum())}')
        for u,v in(('N','X'),('T','X'),('T','N')):
            for col,nm in((0,''),(1,' reverse')):
                x,y=A[u+t][:,col],A[v+t][:,col];b=np.log(x[ix].mean(1)/y[ix].mean(1));lo,hi=np.exp(np.quantile(b,(.025,.975)))-1;m=x.mean()/y.mean()-1;LR.setdefault((u,v,col),[]).append((np.log(m+1),b));out.append(f'   {u} against {v}{nm}: {100*m:+.1f} % [{100*lo:.1f}, {100*hi:.1f}]'+('' if col else f', lower in {100*(x<y)[A["X"+t][:,2]>0].mean():.0f} % of texts with a step'))
for (u,v,c),L in LR.items(): m=np.mean([a for a,_ in L]);b=np.mean([b for _,b in L],0);lo,hi=np.quantile(b,(.025,.975));out.append(f'MEAN OF SIX {u} against {v}{" reverse" if c else ""}: {100*(np.exp(m)-1):+.1f} % [{100*(np.exp(lo)-1):.1f}, {100*(np.exp(hi)-1):.1f}]')
print('\n'.join(out));open('../read243.txt','w').write('\n'.join(out)+'\n')
