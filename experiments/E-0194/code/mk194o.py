"""mk194o.py: step 8b plans. D1 = DB7 with head (17,28) at HX1017's width, H1 = HX1017 with it at DB7's width (whole per-head entry of the plan copied); specs = halves of the d-runs' prompts"""
import torch,json,copy
R='/SSD/actquant_rloop/';d=torch.load(R+'E-0189/plans/DB7.pt',weights_only=False);h=torch.load(R+'E-0183/plans/HX1017.pt',weights_only=False);L=sorted(h['plan'])[17];H=28
t=h['plan'][L];print('layer key',L,'entries',[(type(x).__name__,getattr(x,'shape','')) for x in t]);print('width DB7',d['plan'][L][0][H],'HX1017',t[0][H],'same other fields',[torch.equal(x,y) if torch.is_tensor(x) else x==y for x,y in zip(t[1:],d['plan'][L][1:])],{k:(d[k],h[k]) for k in d if k!='plan' and d[k]!=h[k]})
for n,b,o in(('D1',d,h),('H1',h,d)):
    y=copy.deepcopy(b);y['plan'][L][0][H]=o['plan'][L][0][H];df=[(i,j) for i,k in enumerate(sorted(b['plan'])) for j in range(32) if y['plan'][k][0][j]!=b['plan'][k][0][j]];assert df==[(17,H)];torch.save(y,R+f'E-0194/{n}.pt');print(n,df,'sum of bits',sum(int(y['plan'][k][0].sum()) for k in y['plan']),'base',sum(int(b['plan'][k][0].sum()) for k in b['plan']))
for k in(0,1):
    J=json.load(open(R+f'E-0190/specs/dRSR_{k}.json'));Q=J['rows'];K=json.load(open(R+f'E-0190/specs/dDBR_{k}.json'));print('spec',J.get('plan'),len(Q),'same prompts as DBR',[x['group'] for x in Q]==[x['group'] for x in K['rows']],'seeds',[x['seed'] for x in Q]==[x['seed'] for x in K['rows']],{a:b for a,b in Q[0].items() if a not in('hist','prompt_ids')} if k==0 else '')
