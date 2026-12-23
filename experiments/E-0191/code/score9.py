"""score9.py PLAN...: step 9 (plan.md), written before output. Sums pooled over texts; medians over heads by one-write shrink class; text bootstrap 1,000 of the class medians. n is taken orthogonal to XM: n' = om - c XM, noise share = (<e,om> - c <e,XM>) / <e,om>; also the raw U - X version and the other-text control"""
import json, sys, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; o={}
def q(a):
    eo,oo,ex,ox,xx,ee,en,nn,ec=(a[...,i] for i in range(9)); g=eo/oo; c=ox/xx
    return dict(g=g,eps=ee/oo,c=c,r=ex/np.where(np.abs(ox)>.05*np.sqrt(oo*xx),ox,np.nan),noise_share=(eo-c*ex)/eo,noise_energy=1-ox**2/(oo*xx),share_raw=en/eo,other_text=ec/xx,own_text=ex/xx)
for p in sys.argv[1:]:
    z=np.load(D+f'sp_{p}.jsonl.gain.npz'); a=z['con'].astype(float); n=len(a); full=q(a.sum(0)); g=full['g']; o[p]=dict(samples=int(z['n']),dmax=float(z['dmax'])); print('##',p,o[p])
    B=[q(a[np.random.default_rng(i).integers(0,n,n)].sum(0)) for i in range(1000)]
    for name,lo,hi in (('2-bit class 3-20 %',.03,.2),('0.3-3 %',.003,.03),('< 0.3 %',0,.003)):
        k=(-g>=lo)&(-g<hi); r=dict(heads=int(k.sum()))
        for m in full: r[m]=[round(float(v),4) for v in (np.nanmedian(full[m][k]),*np.percentile([np.nanmedian(b[m][k]) for b in B],(2.5,97.5)))]
        s,rr,gg=r['noise_share'][0],abs(r['r'][0]),abs(r['g'][0]); r['verdict']='REPLACES NOISE' if s>=.8 and rr<=.2*gg else 'FORGETS' if s<=.2 else 'BOTH'
        o[p][name]=r; print(' ',name); [print('    ',m,v) for m,v in r.items()]
json.dump(o,open('experiments/E-0191/results/step9.json','w'),indent=1)
