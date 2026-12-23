"""mk194f.py: step 1d specs. MATH texts of RSR (HX1017), DBR (DB7), F3 (FP16 state): at T cached tokens </think> and the opened box. h_ARM_lo.json: T = 0, 2048, 4096, 8192; h_ARM_hi.json: 14336. T = 0: empty thinking"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0190/';X=json.load(open(D+'E-0193/specs/b_F3.json'))['rows'][0]['hist'];X=X[len(X)-X[::-1].index(248069)-1:];print('tail',X)
for a,p,o in (('RSR','s2RSR_%02d','s2/RSR_%02d'),('DBR','s3DBR_%02d','s3/DBR_%02d'),('F3','jF3_%02d','j/F3_%02d')):
    W={'lo':[],'hi':[]};al=0;cnt={};plan=None
    for s,f,k in [(p%c,o%c,0) for c in range(8)]+[(f'm{a}_{k}',f'm/{a}_{k}',k) for k in(1,2)]:
        J=json.load(open(f'{E}specs/{s}.json'));plan=J['plan'];S={x['rid']:x for x in J['rows']}
        for l in open(f'{E}out/{f}.jsonl'):
            if '"math"' not in l: continue
            r=json.loads(l);x=S[r['rid']]
            if x['meta']['task']!='math': continue
            al+=1
            for T in (0,2048,4096,8192,14336):
                n=max(0,T-len(x['prompt_ids'])-2)
                if T and (len(r['gen'])<=n or 248069 in r['gen'][:n]): continue
                h=r['gen'][:n]+(X if n else [198]+X);W['hi' if T==14336 else 'lo'].append(dict(x,rid=f"{x['rid']}@{T}",hist=h,t_b=len(h),n_end=len(h)+64,meta=dict(x['meta'],rep=k,T=T,src=x['rid'])));cnt[T]=cnt.get(T,0)+1
    assert al==264,al
    for w,R in W.items(): assert len({x['rid'] for x in R})==len(R);json.dump(dict(plan=plan,rows=R),open(f'{D}E-0193/specs/h_{a}_{w}.json','w'))
    print(a,cnt,'prompt end',x['prompt_ids'][-5:],'first tokens',r['gen'][:4],x.get('actions'),x.get('sched'),type(x['rid']))
