"""mk194y.py: step 23. RES23.npz: HF, DF = extra scale that brings the total loss of old content of the 77 slowest heads to 5 % per write in HX1017 / DB7: 1 + x = .95 / (1 + a_plan), never > 1. Specs fHF_*, fDF_* (free runs), f23_s (smoke: 12 rows of kR_s, both arms cannot share a plan, so one file per plan)"""
import json,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=R+'E-0191/out/coef/';A=lambda n:np.load(C+n+'_lin.npz')['a'].astype(float);S=A('S77');T=S!=0;assert T.sum()==77;o=dict(S77=S)
for n,p in(('HF','HX1017'),('DF','DB7')): x=np.where(T,np.minimum(.95/(1+A(p))-1,0),0);o[n]=x;print(n,'heads with extra loss',int((x<0).sum()),'median extra',np.median(x[T]).round(4),'own loss median',np.median(A(p)[T]).round(4),'own already >= 5 %',int((A(p)[T]<=-.05).sum()))
np.savez(C+'RES23.npz',**o)
for n,p,src in(('HF','HX1017','fC9_%s'),('DF','DB7','fD22_%s')):
    for k in('0a','0b','1a','1b'):
        J=json.load(open(R+f'E-0191/specs/{src%k}.json'));J['plan']=p
        for r in J['rows']: r['rid']=f"{r['group']}_{n}_k{k[0]}";r['meta']=dict(r['meta'],res=n);assert r['sched']==[[1,['rsr']]] and not r['hist'] and not r['actions']
        json.dump(J,open(R+f'E-0191/specs/f{n}_{k}.json','w'))
    J=json.load(open(R+'E-0191/specs/kR_s.json'));J['plan']=p;q=[r for r in J['rows'] if r['meta']['res']=='D0'];J['rows']=[dict(r,rid=r['rid']+'_'+m,meta=dict(r['meta'],res=m)) for r in q for m in('none',n)];json.dump(J,open(R+f'E-0191/specs/k23_{n}.json','w'));print(len(J['rows']),'smoke rows')
