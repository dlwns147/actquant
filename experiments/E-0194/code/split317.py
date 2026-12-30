"""split317.py (host, post hoc): share of STATE and KV in the forecast KL of the gradual queues G and P1+ (Q), prices of the 16 texts; no GPU"""
import numpy as np,sched317 as Z,sched179 as S
z=np.load('../pair_price.npz');d,kv=z['d'],z['kv'];m=S.menu('cells_all.npz',[]);p=400
for k,r in(('N4',.5),('N8',.5),('N4',.6),('N8',.6)):
    T=S.LIM[k];M=S.cap(r,k,p)-Z.CNT;o={}
    for nm,ps in(('G',(3,)),('Q',(1,2,3))):
        E,e=Z.solve(M,p,T,d,kv,m,ps);o[nm]=(e,[Z.kl(E,p,T,a,b)[:,:].sum(0) if Z.kl(E,p,T,a,b).ndim==2 else Z.kl(E,p,T,a,b) for a,b in((d,kv*0),(d*0,kv))])
    e=min(min(x[0] for x in o.values())-p,T);print(k,r,'reach',{a:x[0]-p for a,x in o.items()},'sum to G\'s end, nats: '+' | '.join(f'{a} state {x[1][0][:e].sum():.1f} KV {x[1][1][:e].sum():.1f}' for a,x in o.items()),'| last 512: '+' | '.join(f'{a} state {x[1][0][e-512:e].mean()*1e3:.1f} KV {x[1][1][e-512:e].mean()*1e3:.1f}' for a,x in o.items()))
