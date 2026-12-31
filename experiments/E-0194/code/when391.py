"""when391.py (host, saved answers, POST HOC; round i31, Codex's question): WHEN in the text does Og win over each PM-KVQ form at .50? right answers whose text ended by t: phase 1 = up to the FIRST cut of either arm (there Og = 8-bit state + 4-bit KV, the same as arm N, so Og - N there is sampling alone; Og - H there is state 8 bit against mean 5), phase 2 = to the rival's length limit, phase 3 = beyond. 200 items x 2 seeds, items resampled, 95 % each"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';g=np.random.default_rng(0);R=lambda c,a:json.load(open(B+f'E-0194/b/results/side_q179{c}50{a}.json'))['rows']
def lims(c,a):
    o={}
    for s in '01':
        for x in json.load(open(B+f'E-0191/specs/q179{c}50{a}{s}.json'))['rows']:
            p=len(x['prompt_ids']);m=x['meta']
            if 'pmk' in m:
                nb=m['pmk']['nb'];n4=next(n for n in range(1,400) if n*17408>nb*9216);o[p]=(128*n4-p,min(p+x['n_end'],128*nb+127)-p)
            else: o[p]=(m['tab'][0][0]-p,)
    return o
for c in 'ruv':
    OG=['Og','Ov'] if c=='u' else ['Og'];X=[R(c,a) for a in OG];lo=lims(c,'Og');J=sorted({i.split('#')[0] for i in X[0]})
    for a in 'NAHI':
        P=R(c,a);lp=lims(c,a);Y=np.zeros((3,len(J)));Z=np.zeros((3,2))
        for q,T in enumerate(X+[P]):
            for i,x in T.items():
                t1=min(lo[x['p']][0],lp[x['p']][0])-1;t2=lp[x['p']][1]+1;k=0 if x['n']<=t1 else 1 if x['n']<=t2 else 2;w=x['right']*(1/(2*len(X)) if q<len(X) else -.5)*100;Y[k,J.index(i.split('#')[0])]+=w;Z[k,int(q==len(X))]+=abs(w)/len(J)
        I=g.integers(len(J),size=(20000,len(J)));f=lambda v:'%+.1f [%.1f, %.1f]'%(v.mean(),*np.percentile(v[I].mean(1),[2.5,97.5]))
        print(c,'Og -',a,'| before any cut (median %d tokens)'%np.median([min(lo[p][0],lp[p][0]) for p in lp]),f(Y[0]),'(%.1f / %.1f)'%tuple(Z[0]),'| then to its limit',f(Y[1]),'(%.1f / %.1f)'%tuple(Z[1]),'| beyond',f(Y[2]))
