"""mkls.py: step 12 (plan.md): LS = DB7's law with only the common speed s = (b + c) / 2 per head taken from HX1017 -> out/coef/LS_lin.npz, specs fLS_0/1"""
import numpy as np, json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/'; h,d=(np.load(D+f'out/coef/{p}_lin.npz') for p in ('HX1017','DB7')); s=lambda z:(z['b']+z['c'])/2; ds=s(h)-s(d); b,c=np.clip(d['b']+ds,-1,.5),np.clip(d['c']+ds,-1,.5)
print('clipped b c',int((b!=d['b']+ds).sum()),int((c!=d['c']+ds).sum()),'| s sum HX %.1f DB %.1f LS %.1f'%(s(h).sum(),s(d).sum(),((b+c)/2).sum()),'| largest |s_LS - s_HX|',np.abs((b+c)/2-s(h)).max().round(3),'heads with |ds|>.05',int((abs(ds)>.05).sum()))
np.savez(D+'out/coef/LS_lin.npz',a=d['a'],b=b,c=c)
for k in (0,1):
    x=open(D+f'specs/fLD_{k}.json').read(); j=json.loads(x); print(k,len(j['rows']),j['rows'][0]['rid'],j['rows'][0]['seed'],j['rows'][0]['meta'].get('arm')); open(D+f'specs/fLS_{k}.json','w').write(x)
