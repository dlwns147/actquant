"""mk194e.py: step 4b coefficients (exact model, only a): LDf = LDa with HX1017's values in the HX-only heads, LHf = LHa with DB7's values there. HX-only = a < -0.01 in LHa and not in LDa"""
import numpy as np
D='/SSD/actquant_rloop/E-0191/';C=D+'out/coef/';d,h=(dict(np.load(C+f'{n}_lin.npz')) for n in('LDa','LHa'));s=(h['a']<-.01)&~(d['a']<-.01);print('HX-only heads',s.sum(),'HX sum a',h['a'][s].sum().round(2),'DB7 sum a',d['a'][s].sum().round(2),'| rest: HX',h['a'][~s].sum().round(2),'DB7',d['a'][~s].sum().round(2),'corr',np.corrcoef(h['a'][~s],d['a'][~s])[0,1].round(3))
for n,x,y in(('LDf',d,h),('LHf',h,d)):
    z=dict(x);z['a']=np.where(s,y['a'],x['a']);assert all(not z[k].any() for k in('b','c'));np.savez(C+f'{n}_lin.npz',**z)
    for k in(0,1):open(D+f'specs/f{n}_{k}.json','w').write(open(D+f'specs/fLHa_{k}.json').read())
