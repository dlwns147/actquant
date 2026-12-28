"""read240b.py (host): step 240 (b) by the frozen rule of mk240.py. KL summed from the cut to the end; ratio of means over texts, bootstrap over texts"""
import json,numpy as np;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_r';M={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for l in open(D+f'{k}.jsonl'):
        x=json.loads(l);q,a=x['rid'][:-2].split('_240')
        if a=='R': continue
        t=x['meta']['tab'][0][0]-len(x['prompt_ids']);v=z[x['rid']][t:];M.setdefault(a,{})[q]=(v[:,2].sum(),v[:,1].sum())
G=sorted(M['X2']);A={a:np.array([M[a][q] for q in G]) for a in M};ix=np.random.default_rng(0).integers(0,len(G),(10000,len(G)));out=[f'{len(G)} texts; mean summed KL (uncut || cut, the frozen one | cut || uncut)'];r2=0;bad=0;C=(1,2)
for a in A: out.append(f'{a:3s} {A[a][:,0].mean():9.1f} {A[a][:,1].mean():9.1f}')
for F in('2','4','6','8','H5','H6','E5','E6'):
    for b in 'XG':
        if b+F not in A: continue
        for c,n in((0,'KL uncut||cut'),(1,'KL cut||uncut')):
            u,v=A['N'+F][:,c],A[b+F][:,c];R=u[ix].mean(1)/v[ix].mean(1)-1;lo,hi=np.quantile(R,(.025,.975));m=u.mean()/v.mean()-1;out.append(f'N{F} against {b}{F}, {n}: {100*m:+.1f} % [{100*lo:.1f}, {100*hi:.1f}], lower in {(u<v).mean()*100:.0f} % of texts')
print('\n'.join(out));open('../read240b.txt','w').write('\n'.join(out)+'\n')
