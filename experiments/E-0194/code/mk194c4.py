"""mk194c4.py: step 36. RES36.npz: HPT = extra scale that brings the loss of old content of the 77 slowest heads to 5 % per write in HX1017 WITH compensated writes (law measured after the cure), HET = the same for the 77 heads of largest E; 1 + x = .95 / (1 + a), never > 1. Specs b{HPT,HET}_0k (634 benchmark items of bHC), f{HPT,HET}_{0a..1b} (200 development prompts x 2), p36_smoke; meta.gate = 1 (only while thinking)"""
import json,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=R+'E-0191/out/coef/';S=R+'E-0191/specs/';s=open('experiments/E-0194/code/law194.py').read();exec(s[s.index('import sys'):s.index('own=')])
y,_=law('experiments/E-0191/calls/law_out/HX1017_u2.jsonl.gain.npz');a=y[...,0];o={}
for n,f in(('HPT','S77'),('HET','E77')):
    t=np.load(C+f+'_lin.npz')['a']!=0;assert t.sum()==77;x=np.where(t,np.minimum(.95/(1+a)-1,0),0);o[n]=x;print(n,'extra loss in',int((x<0).sum()),'median extra',np.median(x[t]).round(4),'own loss: median',np.median(a[t]).round(4),'own already >= 5 %',int((a[t]<=-.05).sum()))
np.savez(C+'RES36.npz',**o)
for n in o:
    for k in range(8):
        J=json.load(open(S+f'bHC_{k:02d}.json'));assert J['plan']=='HX1017'
        for r in J['rows']: r['meta'].update(res=n,gate=1)
        json.dump(J,open(S+f'b{n}_{k:02d}.json','w'))
    for k in('0a','0b','1a','1b'):
        J=json.load(open(S+f'fC9_{k}.json'));J['plan']='HX1017'
        for r in J['rows']: r['meta'].update(res=n,gate=1);assert r['sched'][0][1]==['rsr']
        json.dump(J,open(S+f'f{n}_{k}.json','w'))
J=json.load(open(S+'bHET_00.json'));J['rows']=J['rows'][:4]+json.load(open(S+'bHPT_00.json'))['rows'][4:8]
for r in J['rows']: r['n_end']=2500
json.dump(J,open(S+'p36_smoke.json','w'));print('ok')
