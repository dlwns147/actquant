"""score16.py: step 16 (plan.md), written before output was read. As score14.py at W5S 10,240 / 13,312, DB7 4,096, sham at all three; all / math / struct"""
import json, glob, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; V={}; KD={}; dep={}
for x in json.load(open(D+'E-0191/specs/hq_done.json')): V.setdefault((x['P'],x['t']),{}).setdefault(x['group'],[]).append(100.*x['closed'])
fs=sorted(glob.glob('experiments/E-0191/calls/ho_out/hq_*.jsonl')); assert len(fs)==9,fs
for f in fs:
    for r in map(json.loads,open(f)): m=r['meta']; V.setdefault((m['P'],m['t']),{}).setdefault(r['group'],[]).append(100.*(248069 in r['gen']))
for P,n in (('DB7','DBR'),('W5S','W5S'),('HX1017','RSR')):
    for k in (0,1):
        for r in map(json.loads,open(D+f'E-0190/out/d/{n}_{k}.jsonl')): dep.setdefault(P,{}).setdefault(r['group'],[]).append(100.*(248069 in r['gen'])); KD[r['group']]=r['meta']['task']
assert all(sum(map(len,v.values()))==400 for v in V.values()),{k:sum(map(len,v.values())) for k,v in V.items()}; O={}
for kd in ('all','math','struct'):
    G=[g for g in sorted(KD) if kd in ('all',KD[g])]; A=lambda v:np.array([np.mean(v[g]) for g in G]); B=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); ci=lambda d:[round(float(x),1) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]; H=A(dep['HX1017']); o=O[kd]=dict(deployed=ci(H))
    for t in (4096,10240,13312): o[f'sham {t} - deployed']=ci(A(V['HX1017',t])-H)
    for P,t in (('DB7',4096),('W5S',10240),('W5S',13312)):
        E=A(dep[P]); d=(H+A(V['HX1017',t]))/2-A(V[P,t]); b=d[B].mean(1)/np.maximum((H-E)[B].mean(1),1e-9); o[f'{P} {t}']=dict(V=ci(A(V[P,t])),lost=ci(d),share=[round(float(d.mean()/(H-E).mean()),2),*np.percentile(b,(2.5,97.5)).round(2).tolist()])
    x=o['W5S 13312']; o['W5S']='TEXT GOES BAD LATE' if x['share'][0]>=.5 and x['lost'][1]>0 else 'TEXT STAYS GOOD' if x['share'][0]<=.25 else 'partial'; o['valid']=all(abs(o[f'sham {t} - deployed'][0])<=5 for t in (4096,10240,13312))
    print('##',kd); [print('  ',k,v) for k,v in o.items()]
json.dump(O,open('experiments/E-0191/results/step16.json','w'),indent=1)
