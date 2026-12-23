"""score12.py: step 12 (plan.md, frozen verdict) + the TIME of closing (partner p11; amended before any LS output): closures of LS-LD, LH-LD, HX1017-DB7 cumulative at 512 / 2,048 / 6,144 / 16,384, all / maths / struct. Prompt bootstrap 10,000"""
import json, os, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; T=(512,2048,6144,16384); Z={}; KD={}
F=dict(HX1017=D+'E-0190/out/d/RSR',DB7=D+'E-0190/out/d/DBR',LH=D+'E-0191/out/f/fLH',LD=D+'E-0191/out/f/fLD',LS='experiments/E-0191/calls/f_out/fLS')
for a,f in F.items():
    if not os.path.exists(f+'_1.jsonl'): print(a,'not there yet'); continue
    v={}
    for k in (0,1):
        R=[json.loads(l) for l in open(f'{f}_{k}.jsonl')]; assert len(R)==200
        for r in R: g=r['gen']; p=g.index(248069) if 248069 in g else 10**9; v.setdefault(r['group'],[]).append([100.*(p<t) for t in T]); KD[r['group']]=r['meta']['task']
    G=sorted(v); Z[a]=np.array([np.mean(v[g],0) for g in G])
kd=np.array([KD[g] for g in G]); o={}
for n,s in (('all',kd!=''),('math',kd=='math'),('struct',kd=='struct')):
    m=int(s.sum()); B=np.random.default_rng(0).integers(0,m,(10000,m)); ci=lambda d:[round(float(x),2) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]; o[n]={}
    for a,b in (('HX1017','DB7'),('LH','LD'),('LS','LD')):
        if a in Z:
            d=(Z[a]-Z[b])[s]; o[n][f'{a} - {b}']={**{f'by {t}':ci(d[:,i]) for i,t in enumerate(T)},'after 6144':ci(d[:,3]-d[:,2])}
    d=(Z['LH']-Z['LD']-Z['HX1017']+Z['DB7'])[s]; o[n]['law gap - deployed gap']={'by 6144':ci(d[:,2]),'after 6144':ci(d[:,3]-d[:,2])}
if 'LS' in Z:
    s=o['all']['LS - LD']['by 16384']; h=o['all']['LH - LD']['by 16384'][0]; r=s[0]/h; o['share']=round(r,2); o['verdict']='SPEED CARRIES IT' if r>=.5 and s[1]>0 else 'SELECTIVE LOSS' if r<=.25 and s[1]<=0<=s[2] else 'BOTH'; json.dump(o,open('experiments/E-0191/results/step12.json','w'),indent=1)
for k,v in o.items():
    print('##',k,'' if isinstance(v,dict) else v)
    if isinstance(v,dict):
        for x,y in v.items(): print('  ',x,y)
