"""read432.py (host; step 432): frozen 2027-01-02 before any output
Right (natural answers, unfinished = wrong), (Ok, Or) - (Og, Ov), 200 items, an item's four draws together, 20,000 resamples, 95 %; M = 3
 NO COST   upper end < 3: lowering the widths costs no 3 points on 8K .50 maths + puzzles; arms B and C (FP32 carry) are not built
 COST      point >= 3 and lower end > 0: arms B and C are built
 else      OPEN: KOR logic beside (208 items x 2, same rule), then one doubling only if the point is >= 1.5
Beside: ended; maths / puzzles; right among texts both ended; only draws whose text was open at the first state cut. 'Ended earlier' alone is told as such, never as content
Forecast (lead): +0.5, NO COST or OPEN; counters gave -0.25 lines"""
import json,numpy as np,read429 as R
g=np.random.default_rng(432);A,B=R.load(('Ok','Or')),R.load(('Og','Ov'));T=R.T
c=lambda d:(d.mean(),*np.percentile(d[g.integers(len(d),size=(20000,len(d)))].mean(1),(2.5,97.5)));s=lambda d:'%+.2f [%.2f, %.2f]'%c(d)
print('state kept at 8 bit: right %.1f ended %.1f | the method: right %.1f ended %.1f'%(A['right'].mean(),A['end'].mean(),B['right'].mean(),B['end'].mean()))
d=(A['right']-B['right']).mean(1);print('right',s(d),'| maths',s(d[T=='math']),'| puzzles',s(d[T!='math']),'| new seeds alone',s((A['right']-B['right'])[:,2:].mean(1)));print('ended',s((A['end']-B['end']).mean(1)))
b=A['s']*B['s'];x=100*((A['r']-B['r'])*b).sum(1);n=b.sum(1);I=g.integers(200,size=(20000,200));print('right, both ended %+.2f [%.2f, %.2f]'%(x.sum()/n.sum(),*np.percentile(x[I].sum(1)/n[I].sum(1),(2.5,97.5))),'| draws alike in length',int((A['n']==B['n']).sum()),'of 800')
m,l,h=c(d);print('VERDICT','NO COST' if h<3 else 'COST' if m>=3 and l>0 else 'OPEN')
