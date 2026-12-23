"""ana10.py NAME...: step 10. Log ratio of the summed close hazard per arm to 'none', share of full = ratio(arm) / ratio(full) (kept share K = 1 - it), text bootstrap; mean change of log p(close) and of the own tokens"""
import sys,numpy as np
for n in sys.argv[1:]:
    z=np.load(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/{n}.npz');A=list(z['arms']);e=np.cumsum(z['n']);b=e-z['n'];pc,ow=z['pc'],z['ow'];H=np.array([[np.exp(pc[a,i:j]).sum() for i,j in zip(b,e)] for a in range(len(A))]);
    if 'rot0' in A: H=np.vstack([H,H[2:4].mean(0)]);A+=['rot']
    j=np.random.default_rng(0).integers(0,H.shape[1],(4000,H.shape[1]))
    r=np.log(H.sum(1)/H[0].sum());R=np.log(H[:,j].sum(2)/H[0][j].sum(1));print(n,'texts',H.shape[1]);c=lambda x:'[%+.2f, %+.2f]'%tuple(np.percentile(x,[2.5,97.5]))
    for a in range(1,len(A)): print(f'  {A[a]:6} log ratio {r[a]:+.3f} {c(R[a])} up in {np.mean(H[a]>H[0]):.2f}'+(f' | share of full {r[a]/r[1]:+.2f} {c(R[a]/R[1])}' if a>1 else '')+(f' | mean log p(close) {(pc[a]-pc[0]).mean():+.3f}, own tokens {(ow[a]-ow[0]).mean():+.4f}' if a<len(z["arms"]) else ''))
