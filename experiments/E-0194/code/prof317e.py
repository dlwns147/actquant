"""prof317e.py (host, post hoc): where along the path does Q's gain over G lie in the REAL queues (step 317 e), nats a token by distance to G's end, and what the held end plans (317 d) said"""
import pairsx as P,numpy as np
M,rc=P.load('q179c50V_fQ','../info317e.json','_300g',ext='.jsonl.sxe.npz')
for c in('N4','N8'):
    A={a:M[f'{a}{c}_50'] for a in 'GQSC'};gs=[g for g in rc if all(g in A[a] for a in A)]
    L={g:min(len(A[a][g][0]) for a in A) for g in gs};E=[A['G'][g][2] for g in gs];print(c,'texts',len(gs),'len',np.percentile(list(L.values()),[0,50,100]),'e',np.percentile(E,[0,50,100]),'first cut',np.median([A['G'][g][1] for g in gs]))
    n=min(L.values());B=sorted({0,*range(0,int(np.median(list(L.values()))),1024 if c=='N8' else 512)})+[10**6]
    for lo,hi in zip(B[:-1],B[1:]):
        v={a:np.array([A[a][g][0][lo:hi].mean() for g in gs if L[g]>=min(hi,lo+128)])*1e3 for a in A}
        if len(v['G']): print(f'  {lo:6d}- n {len(v["G"])} G {v["G"].mean():6.2f} | '+' '.join(f'{a}/G {v[a].mean()/v["G"].mean():.3f}' for a in 'QSC'))
