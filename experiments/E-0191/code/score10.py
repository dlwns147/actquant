"""score10.py PLAN...: step 10 (plan.md), written before output. e = a M0 + b dm per head from sums pooled over texts; class medians, text bootstrap 1,000"""
import json, sys, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; o={}
def q(s):
    em,ed,mm,md,dd,mo,do,ee,eo=(s[...,i] for i in range(9)); t=mm*dd-md**2; ok=t>1e-9*mm*dd; t=np.where(ok,t,np.nan); a=(em*dd-ed*md)/t; b=(ed*mm-em*md)/t
    return dict(a=a,b=b,old_share=a*mo/eo,new_share=b*do/eo,change_energy=dd/(mm+dd),cos_M0_dm=md/np.sqrt(mm*dd),e_over_dm=ee/dd,r2=(a*em+b*ed)/ee,b_alone=ed/dd)
for p in sys.argv[1:]:
    z=np.load(D+f'usp_{p}.jsonl.gain.npz'); u=z['upd'].astype(float); n=len(u); f=q(u.sum(0)); m=z['mat'].astype(float).sum(0); g=m[...,0]/m[...,1]; o[p]={}; print('##',p,int(z['n']))
    B=[q(u[np.random.default_rng(i).integers(0,n,n)].sum(0)) for i in range(1000)]
    for name,lo,hi in (('2-bit class 3-20 %',.03,.2),('0.3-3 %',.003,.03),('< 0.3 %',0,.003)):
        k=(-g>=lo)&(-g<hi); r=dict(heads=int(k.sum()))
        for v in f: r[v]=[round(float(x),4) for x in (np.nanmedian(f[v][k]),*np.percentile([np.nanmedian(b[v][k]) for b in B],(2.5,97.5)))]
        r['verdict']='LOST UPDATES' if r['b'][0]<=-.2 and r['b'][2]<0 and r['old_share'][0]<=.2 else 'FORGETS OLD' if r['old_share'][0]>=.8 else 'BOTH'
        o[p][name]=r; print(' ',name); [print('    ',x,y) for x,y in r.items()]
json.dump(o,open('experiments/E-0191/results/step10.json','w'),indent=1)
