"""mk193d.py: every recorded MATH text (88 items x 3 seeds) of S7/KV3 (RSR), S7/KV2 (RH2), FP16/KV3 (F3) still thinking at 14,336 cached tokens: recorded tokens forced to there, then </think>, then free to the original limit"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0190/';T=14336
for a,p,o in (('RSR','s2RSR_%02d','s2/RSR_%02d'),('RH2','jRH2_%02d','j/RH2_%02d'),('F3','jF3_%02d','j/F3_%02d')):
    R=[];al=end=ans=0;F=[(p%c,o%c,0) for c in range(8)]+[(f'm{a}_{k}',f'm/{a}_{k}',k) for k in(1,2)]
    for s,f,k in F:
        J=json.load(open(f'{E}specs/{s}.json'));S={x['rid']:x for x in J['rows']}
        for l in open(f'{E}out/{f}.jsonl'):
            if '"math"' not in l: continue
            r=json.loads(l);x=S[r['rid']]
            if x['meta']['task']!='math': continue
            al+=1;n=T-len(x['prompt_ids'])-2
            if len(r['gen'])<=n: end+=1;continue
            if 248069 in r['gen'][:n]: ans+=1;continue
            h=r['gen'][:n]+[248069,271];R.append(dict(x,hist=h,t_b=len(h),meta=dict(x['meta'],rep=k)))
    assert al==264 and len({x['rid'] for x in R})==len(R),(al,len(R));json.dump(dict(plan=J['plan'],rows=R),open(f'{D}E-0193/specs/d_{a}.json','w'));print(a,'texts',al,'ended before',end,'already answering',ans,'forced',len(R),[sum(x['meta']['rep']==k for x in R) for k in range(3)])
