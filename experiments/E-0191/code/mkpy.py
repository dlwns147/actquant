"""mkpy.py: step 20 specs. The 98 closed exact texts, forced to 64 tokens before </think>, then free for up to 1,024 tokens, 2 seeds: closes from an identical prefix, whatever the wording. specs/py_{HX1017,W5S,DB7,EX}.json (EX = exact state, W5S engine)"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; Z=[r for r in json.load(open(D+'E-0191/specs/px_W5S.json'))['rows'] if r['meta']['arm']=='P']
for p in ('HX1017','W5S','DB7','EX'):
    R=[]
    for s in (0,1):
        for i,r in enumerate(Z):
            t=r['meta']['c']-64; R.append({**r,'rid':f"{r['rid']}_s{s}",'hist':r['hist'][:t],'t_b':t,'after':'free','sched':[[1,['stopq' if p=='EX' else 'rsr']]],'seed':91000000+1000*s+i,'n_end':t+1024,'meta':{**r['meta'],'t':t,'s':s,'arm':p}})
    json.dump(dict(plan='W5S' if p=='EX' else p,rows=sorted(R,key=lambda r:-r['n_end'])),open(D+f'E-0191/specs/py_{p}.json','w'))
print(len(R))
