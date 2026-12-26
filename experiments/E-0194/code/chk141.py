"""chk141.py DIR: smoke of step 141 against the plain drivers: row U = cmp191.py with plan U8, row S0 = cmp191.py with plan S141S, bit for bit (log-probabilities and the four other recorded numbers of every step); S<s>, K<s> = U before s and different after"""
import json,sys
O=sys.argv[1]+'/';rd=lambda n:[json.loads(l) for l in open(O+n+'.jsonl')];a,u,p=rd('s141'),rd('s141u'),rd('s141p');A=[x['meta']['arm'] for x in a];bad=0;K=A.index('E',1);PL={x['rid']:len(x['prompt_ids']) for x in json.load(open('/SSD/actquant_rloop/E-0191/specs/s141.json'))['rows']}
def first(x,y): return next((i for i,(v,w) in enumerate(zip(x['st'],y['st'])) if v!=w),-1)
for i,j in enumerate(A):
    t=i//K*K;ref={'U':u[i],'S0':p[i]}.get(j)
    if ref: assert ref['rid'].startswith(a[i]['rid']);n=len(a[i]['st']);f=first(a[i],ref);ok=f<0 and n==len(ref['st'])>1000;s='the plain driver'
    elif j[0] in 'SKC' and j[1:]!='0': f=first(a[i],a[t+1]);n=int(j[1:])-PL[a[i]['rid']];ok=n<=f<=n+40;s='row U'
    else: continue
    bad+=not ok;print(a[i]['rid'],'against',s,': steps',len(a[i]['st']),'first other step',f,f'(switch at step {n})' if s=='row U' else '','PASS' if ok else 'FAIL')
sys.exit(bad>0)
