"""why164.py (host, numpy): POST HOC, after exch164.txt. Why did the price fail at the first KV cut? Measured over price (k = 1/2 I alone, state and KV profile of the state fit) for every kind of row, FIT and withheld texts apart; and F8 against 2 x the price at 8 bit (forecast without a constant, why_floor164.py)"""
import numpy as np,price164 as P4,exch164m as X
F,PR=P4.F,P4.PR;P=P4.load();SV=PR.surv(H=8192,scale=12288);P=dict(P,k_kv=P['k_st']);E=X.eight();r=np.random.default_rng(3)
def md(a,b): i=[r.integers(0,len(a),len(a)) for _ in range(4000)];q=[a[j].sum()/b[j].sum() for j in i];return f'{a.sum()/b.sum():.2f} [{np.percentile(q,2.5):.2f}, {np.percentile(q,97.5):.2f}]'
for role in('fit','test'):
    R={};fl=[];ev=[]
    for g,h,n,p,d,_ in P4.forks(PR.D+'b/',role,('f164_',)):
        A=P4.Price(P,p,SV);G=A.G(n);w=SV[np.arange(n,n+len(d['R'][1]))-(p-1)];f8=(w*d['F8'][1]).sum();ast,akv=A.a('a_st',n),A.a('a_kv',n);D={};C={}
        for s,(m,v) in d.items():
            if s in('R','F8') or '+' in s: continue
            q=s if s in 'ABC' else s[0]+s[2:];a,b=P4.vec(m['u'],ast,akv);D[q]=(w*v).sum()-f8;C[q]=a*G[0]+b*G[1]
        for a in 'KV':
            for z in('cheap','dear'): k=f'{a}.{z}';R.setdefault(f'{k} 4>3',[]).append((D[k+'.3'],C[k+'.3']));R.setdefault(f'{k} 3>2 alone',[]).append((D[k+'.2']-D[k+'.3'],C[k+'.2']-C[k+'.3']))
        for a in 'ABC': R.setdefault('state '+a,[]).append((D[a],C[a]))
        fl.append((d['F8'][1][:2048].mean(),E[g][h]))
    print(role,'texts, measured over price (state k and profile for all rows: 1 = one constant would do)')
    for k,v in R.items(): v=np.array(v);print(f'  {k:18} {md(v[:,0],v[:,1])}   measured {v[:,0].mean():.2f} nats, price {v[:,1].mean():.2f}')
    fl=np.array(fl);q=fl[:,0]/fl[:,1];b=[np.median(q[r.integers(0,16,16)]) for _ in range(4000)];print(f'  F8 over 2 x price at 8 bit: median text {np.median(q):.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}], inside 15 %: {int((abs(q-1)<.15).sum())} of 16')
