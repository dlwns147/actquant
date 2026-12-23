"""mk194g.py: step 1d, texts that closed the thinking before T but were still writing the answer, no box yet (partner p3): recorded tokens to T, then the opened box. specs/h_ARM_x.json; counts of those already boxed / ended"""
import json
from multiprocessing import Pool
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0190/';X=json.load(open(D+'E-0193/specs/b_F3.json'))['rows'][0]['hist'];X=X[len(X)-X[::-1].index(248069)+1:]
def go(z):
    a,p,o=z;R=[];c={}
    for s,f,k in [(p%c_,o%c_,0) for c_ in range(8)]+[(f'm{a}_{k}',f'm/{a}_{k}',k) for k in(1,2)]:
        J=json.load(open(f'{E}specs/{s}.json'));S={x['rid']:x for x in J['rows']}
        for l in open(f'{E}out/{f}.jsonl'):
            if '"math"' not in l: continue
            r=json.loads(l);x=S[r['rid']]
            if x['meta']['task']!='math': continue
            g=r['gen']
            for T in(2048,4096,8192,14336):
                n=T-len(x['prompt_ids'])-2
                if len(g)<=n or 248069 not in g[:n]: continue
                q=g[g.index(248069):n];b=any(q[i:i+2]==X[-2:] for i in range(len(q)));c[T,b]=c.get((T,b),0)+1
                if b: continue
                h=g[:n]+[271]+X;R.append(dict(x,rid=f"{x['rid']}@{T}x",hist=h,t_b=len(h),n_end=len(h)+64,meta=dict(x['meta'],rep=k,T=T,src=x['rid'])))
    json.dump(dict(plan=J['plan'],rows=R),open(f'{D}E-0193/specs/h_{a}_x.json','w'));return a,len(R),'(T, box already open): texts',c
if __name__=='__main__':
    with Pool(3) as p: [print(*o) for o in p.map(go,(('RSR','s2RSR_%02d','s2/RSR_%02d'),('DBR','s3DBR_%02d','s3/DBR_%02d'),('F3','jF3_%02d','j/F3_%02d')))]
