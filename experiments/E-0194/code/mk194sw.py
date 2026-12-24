"""mk194sw.py: specs of the real plan switch (sw194.py; name mk194w.py was taken by step 21). From E-0191/specs/ansK_A2F1ub_{0..3}.json (thinking of plan F1 + compensation up to and with </think>, then free)
-> ansW_{0..7}.json: plan F1, sched rsr at 1 and toB at t_b (B reads </think>, the last history token), seeds, histories, caps unchanged, spread by length; rid GROUP_Wb, meta.arm W
-> ansW_s0.json (6 shortest rows, n_end = t_b + 200, no toB), ansW_s1.json (the same with toB)"""
import json
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';TE=248069;o=[]
for i in range(4):
    d=json.load(open(R+f'ansK_A2F1ub_{i}.json'));assert d['plan']=='A2'
    for x in d['rows']:
        t=x['t_b'];assert x['sched']==[[1,['rsr']]] and x['actions']==[] and x['after']=='free' and len(x['hist'])==t>1 and x['hist'][-1]==TE and x['n_end']>t,x['rid']
        x.update(rid=x['group']+'_Wb',sched=[[1,['rsr']],[t,['toB']]]);x['meta']['arm']='W';o.append(x)
o.sort(key=lambda x:(len(x['hist']),x['rid']));assert len({x['rid'] for x in o})==len(o)
w=lambda n,r:json.dump(dict(plan='F1',rows=r),open(R+f'ansW_{n}.json','w'))
for i in range(8): w(i,o[i::8])
s=[dict(x,n_end=x['t_b']+200) for x in o[:6]];w('s1',s);w('s0',[dict(x,sched=[[1,['rsr']]]) for x in s])
print(len(o),'rows; per spec',[len(o[i::8]) for i in range(8)],'history tokens',[sum(x['t_b'] for x in o[i::8]) for i in range(8)],'longest',max(x['t_b'] for x in o),'smoke t_b',[x['t_b'] for x in s])
