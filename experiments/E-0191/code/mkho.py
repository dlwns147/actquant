"""mkho.py: step 14 specs: handover rows (text of plan P to t, HX1017 goes on). -> specs/ho_0..N.json (200 rows each, prompts and arms mixed), hos.json (smoke: same plan, original seed), ho_done.json (closed before t)"""
import json, random
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; R=[]; done=[]; sm=[]
for ai,(a,n) in enumerate((('DB7','DBR'),('W5S','W5S'),('HX1017','RSR'))):
    for k in (0,1):
        for x in map(json.loads,open(D+f'E-0190/out/d/{n}_{k}.jsonl')):
            g=x['gen']
            for ti,t in enumerate((512,2048,6144)):
                key=dict(P=a,t=t,k=k,group=x['group'])
                if 248069 in g[:t] or len(g)<=t: done.append({**key,'closed':248069 in g[:t]}); continue
                R.append(dict(rid=f"{x['group']}_{a}_t{t}_k{k}",group=x['group'],prompt_ids=x['prompt_ids'],hist=g[:t],kind='Q',t_b=t,actions=[],sched=[[1,['rsr']]],after='free',seed=int(x['seed'])+1000003*(1+3*ai+ti),n_end=16384,klref=None,arm=None,probe=0,meta={**x['meta'],'arm':'HO','P':a,'t':t,'k':k}))
                if a=='HX1017' and k==0 and t==512 and len(sm)<6: sm.append({**R[-1],'rid':R[-1]['rid']+'_same','seed':x['seed'],'n_end':1400})
random.Random(0).shuffle(R); n=-(-len(R)//200)
for i in range(n): json.dump(dict(plan='HX1017',rows=sorted(R[i*200:(i+1)*200],key=lambda r:-r['t_b'])),open(D+f'E-0191/specs/ho_{i}.json','w'))
json.dump(dict(plan='HX1017',rows=sm),open(D+'E-0191/specs/hos.json','w')); json.dump(done,open(D+'E-0191/specs/ho_done.json','w')); print('rows',len(R),'jobs',n,'closed before t',len(done),'last job',len(R)-(n-1)*200)
