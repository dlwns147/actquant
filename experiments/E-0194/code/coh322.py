"""coh322.py [texts] (host): is the open-loop KL the COHERENT sum 1/2 mean (sum_folds x)^2, where our price (sol322b.rates) takes 1/2 mean sum_folds x^2 (cross terms of successive folds left out)? x = <adjoint, codec error> a fold, saved prices"""
import json,sys,numpy as np,sol322b as S
D=S.D;I=json.load(open('../info322_nemo4b.json'));T=[int(x) for x in sys.argv[1:]] or [1,3,5,7];X={}
for f in range(4):
    z=np.load(D+f'E-0194/b/pr322b_nemo4b_{f}.jsonl.price.npz');rid=[str(r) for r in z['rids']]
    for i in T:
        if I['A'][i] in rid: k=rid.index(I['A'][i]);X[i]=np.stack([z[q][:,:,-1].astype(float) for q in z.files if q.startswith(f'st_{k}_')])      # draws, L, H, folds
def rd(f): z=np.load(D+f'E-0194/b/{f}.jsonl.kl.npz');return dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)))
O={i:rd(f'fx322_nemo4b_{i}') for i in T};C={i:{**rd(f'fp322_nemo4b_{i}a'),**(rd(f'fp322_nemo4b_{i}b') if len(sys.argv)>1 or 1 else {})} for i in T if __import__('os').path.exists(D+f'E-0194/b/fp322_nemo4b_{i}b.jsonl.kl.npz')}
for h in [n[3:] for n in O[T[0]] if n[:2]=='fq']:
    l,k=map(int,h.split('|'));r=[]
    for i in T: x=X[i][:,l,k];N=x.shape[-1]*9;r.append((.5*(x**2).sum(-1).mean()/N,.5*(x.sum(-1)**2).mean()/N,np.nanmean(O[i]['fq|'+h])*16,np.nanmean(C[i]['s|'+h]) if i in C else np.nan))
    r=np.array(r);print(f'{h:6s} squares {r[:,0].mean():.3g} coherent {r[:,1].mean():.3g} open .25 {r[:,2].mean():.3g} closed {np.nanmean(r[:,3]):.3g} | open/coherent by text',np.round(r[:,2]/r[:,1],2).tolist())
