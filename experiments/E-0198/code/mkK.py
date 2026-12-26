"""mkK.py: bd40{a,b}H_KK -> bd40{a,b}K_KK: arm K = arm H, all parts on L40S (card kind of S, O, P and of the lead's step 144); only names change"""
import json,os
import mk140h as X
for c,n in(('b',4),('a',8)):
    for k in range(n):
        d=X.rd(f'bd40{c}H_{k:02d}')
        for x in d['rows']: assert f'_40{c}H' in x['rid'];x['rid']=x['rid'].replace(f'_40{c}H',f'_40{c}K');x['meta']['arm']=f'd40{c}K'
        p=X.R+f'bd40{c}K_{k:02d}.json';assert not os.path.exists(p);json.dump(d,open(p,'w'));print(os.path.basename(p),len(d['rows']))
