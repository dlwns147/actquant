"""score14t.py: score14.py per TASK (maths / struct prompts; partner p10, amendment of step 14, written before any handover output was read), written before output. V_P(t) = % closed when P writes to t and HX1017 goes on; prompt bootstrap 10,000 (seeds averaged)"""
import json, glob, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; V={}; TS=(512,2048,6144)
for x in json.load(open(D+'E-0191/specs/ho_done.json')): V.setdefault((x['P'],x['t']),{}).setdefault(x['group'],[]).append(100.*x['closed'])
for f in sorted(glob.glob(D+'E-0191/out/ho_first/ho_*.jsonl')+glob.glob('experiments/E-0191/calls/ho_out/ho_*.jsonl')):
    for r in map(json.loads,open(f)): m=r['meta']; V.setdefault((m['P'],m['t']),{}).setdefault(r['group'],[]).append(100.*(248069 in r['gen']))
dep={}
for P,n in (('DB7','DBR'),('W5S','W5S'),('HX1017','RSR')):
    for k in (0,1):
        for r in map(json.loads,open(D+f'E-0190/out/d/{n}_{k}.jsonl')): dep.setdefault(P,{}).setdefault(r['group'],[]).append(100.*(248069 in r['gen']))
G=sorted(dep['DB7']); A=lambda v:np.array([np.mean(v[g]) for g in G]); n={k:sum(map(len,v.values())) for k,v in V.items()}; assert all(x==400 for x in n.values()),n
import sys; KD={r['group']:r['meta']['task'] for r in map(json.loads,open(D+'E-0190/out/d/RSR_0.jsonl'))}; G=[g for g in G if KD[g]==sys.argv[1]]; NG=len(G); print(sys.argv[1],NG)
B=np.random.default_rng(0).integers(0,NG,(10000,NG)); ci=lambda d:[round(float(x),1) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]; H=A(dep['HX1017']); o=dict(HX1017_deployed=ci(H))
for t in TS: s=A(V['HX1017',t]); o[f'sham {t}']=ci(s); o[f'sham {t} - deployed']=ci(s-H)
for P in ('DB7','W5S'):
    E=A(dep[P]); gap=ci(H-E); o[f'{P} deployed gap']=gap
    for t in TS:
        base=(H+A(V['HX1017',t]))/2; d=base-A(V[P,t]); b=d[B].mean(1)/np.maximum((H-E)[B].mean(1),1e-9); o[f'{P} t={t}']=dict(V=ci(A(V[P,t])),lost=ci(d),share=[round(float(d.mean()/(H-E).mean()),2),*np.percentile(b,(2.5,97.5)).round(2).tolist()])
    e,l=o[f'{P} t=2048'],o[f'{P} t=6144']; o[P+' verdict']='EARLY' if e['share'][0]>=.5 and e['lost'][1]>0 else 'LATE' if l['share'][0]<=.25 else 'SPREAD'
o['valid']=all(abs(o[f'sham {t} - deployed'][0])<=5 for t in TS)
for k,v in o.items(): print(k,v)
json.dump(o,open('experiments/E-0191/results/step14_'+sys.argv[1]+'.json','w'),indent=1)
