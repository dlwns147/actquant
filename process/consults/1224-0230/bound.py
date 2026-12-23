"""Zero-GPU bound: value of one KV/state switch under a hard byte cap, from the 634-item runs already scored (one seed; + 88 MATH items x 2 seeds for MATH).
A text that ends before the switch point is identical under 'first plan, then switch' and 'first plan only': its score is known. Texts still open at the switch are bounded: 0 (all lost) ... first plan's own score (switch harmless)."""
import json, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/results/'
A={'S7/K3':('s2','RSR',7.0,6656),'S7/K2':('s4','RH2',7.0,4608),'FP16/K2':('s4','F2',25.2,4608),'FP16/K3':('s4','F3',25.2,6656)}
R={}
for n,(d,a,s,k) in A.items():
    for t in('math','zebra'):
        P={}
        for l in open(f'{D}{d}/rows_{a}_{t}.jsonl'):
            x=json.loads(l);P[x['id']]=x['prompt_len']
        for l in open(f'{D}{d}/pu_{a}_{t}.jsonl'):
            u=json.loads(l);R[n,u['id']]=(float(u['value']),min(u['n_gen'],16384)+P[u['id']],float(u['hit_cap']),t,P[u['id']])
I=sorted(i for n,i in R if n=='S7/K3');assert len(I)==634
rng=np.random.default_rng(0)
for t in('pooled','math','zebra'):
    J=[i for i in I if t=='pooled' or R['S7/K3',i][3]==t];Z={n:np.array([R[n,i][:3] for i in J]) for n in A}
    print('##',t,len(J),'prompt max',max(R['S7/K3',i][4] for i in J),{n:(round(100*z[:,0].mean(),1),'len med/p75/p90/p95',np.percentile(z[:,1],(50,75,90,95)).astype(int).tolist()) for n,z in Z.items()})
    for B in(48,56,64,72,80,96,112,128):
        out=[]
        for n,(d,a,s,k) in A.items():
            T=(B-s-8.4)*1e6/k;z=Z[n];ok=z[:,1]<=T
            out.append((n,int(T),round(100*(z[:,0]*ok).mean(),1),round(100*z[:,0].mean(),1),round(100*(~ok).mean(),1)))
        print(B,'MB |',' | '.join(f'{n} runs out at {T}: right if cut there {lo}, no cut {hi}, still open {op}%' for n,T,lo,hi,op in out))
