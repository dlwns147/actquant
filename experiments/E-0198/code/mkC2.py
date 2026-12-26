"""mkC2.py: bd40bH_KK -> bd40bC_KK (reference C = H with an unreachable limit). First proves that it rebuilds parts 00 to 03 exactly, then writes 04 to 07 (seed 2)"""
import json,os
import mk140h as X
def C(k):
    s=open(X.R+f'bd40bH_{k:02d}.json').read();d=json.loads(s)
    for x in d['rows']: x['rid']=x['rid'].replace('_40bH','_40bC');x['meta'].update(arm='d40bC',M=1<<40)
    return d
for k in range(4):
    o=X.rd(f'bd40bC_{k:02d}');c=C(k)
    if o!=c:
        print(k,[(a,o[a],c[a]) for a in o if a!='rows' and o[a]!=c.get(a)],[(a,o['rows'][0][a],c['rows'][0][a]) for a in o['rows'][0] if a!='prompt_ids' and o['rows'][0][a]!=c['rows'][0].get(a)]);raise SystemExit(1)
for k in range(4,8):
    p=X.R+f'bd40bC_{k:02d}.json';assert not os.path.exists(p);json.dump(C(k),open(p,'w'))
print('parts 00 to 03 rebuilt equal; 04 to 07 written')
