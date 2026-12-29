"""why285.py (host): why the gradual queue with kept rows loses though one cut won. Forecast (plan285's additive prices) against measured KL by 512 tokens after the first step, N4 .50 and .60; what K holds then"""
import json,numpy as np,plan285 as Q;S=Q.S
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';I=json.load(open('../info285.json'));V={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for n in z.files:
        if '_285' in n: q,a=n[:-2].split('_285');V.setdefault(a,{})[q]=z[n][:,2].astype(float)
for c in(.5,.6):
    t=f'N4_{int(100*c)}';p=300;M=S.cap(c,'N4',p);T=5120;EX,eX=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);EK,eK,_=Q.solve(M,p,T)
    for nm,E in(('X',EX),('K',EK)):
        d,_=Q.rates(E,p,T);f=E[0][0]-p;print(t,nm,'first step',f)
        for u in range(0,4096,512):
            a=f+u;b=a+512
            if b>4500: break
            m=np.mean([V[nm+t][q][I[f'{q}_285{nm}{t}#1'][1]+u:][:512].mean() for q in V[nm+t]]);cur={};kv_=0
            for n,k,i,w in E:
                if n-p<=a+256:
                    if k=='s': cur[i]=w if isinstance(w,tuple) else (int(w),128)
                    else: kv_+=1
            w=np.array([cur.get(i,(8,128)) for i in range(768)]);print(f'  +{u:4d}: measured {1e3*m:6.2f} | forecast {1e3*d[:,a:b].sum(0).mean():6.2f} = state {1e3*d[0,a:b].mean():5.2f} + KV {1e3*d[1,a:b].mean():5.2f} | bits {w[:,0].mean():.2f} rows {w[:,1].mean():.0f}; 8 bit with fewer rows {((w[:,0]==8)&(w[:,1]<128)).sum()}, rows<128 {(w[:,1]<128).sum()}; KV steps {kv_}')
