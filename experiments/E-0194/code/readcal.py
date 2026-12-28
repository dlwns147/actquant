"""readcal.py ARMS PAIR,.. (host): calibration forks of steps 219, 221, 223: right by task, difference to hR (or the named pair a-b), items bootstrap; B = mean of the two tasks"""
import json,sys,glob,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';d=json.load(open(B+'side_219.json'))
for f in glob.glob(B+'side_cal_*.json'): d.update(json.load(open(f)))
g=np.random.default_rng(0);J=g.integers(0,100,(10000,100));T=('math','zebra');I={t:sorted({k.split('|')[1] for k,v in d.items() if v['task']==t}) for t in T}
V=lambda a,t,f='right':np.array([np.mean([float(d[f'{a}{s}|{i}'][f]) for s in '12']) for i in I[t]])*100
q=lambda v:'%+.1f [%.1f, %.1f]'%(v[0],*np.percentile(v[1],[2.5,97.5]))
def D(a,b,t,f='right'): v=V(a,t,f)-V(b,t,f);return v.mean(),v[J].mean(1)
for a in sys.argv[1].split(','): print(a,*(f'{t} right %.1f ended %.1f right|ended %.1f;'%(V(a,t).mean(),V(a,t,'stopped').mean(),100*V(a,t).sum()/max(1,V(a,t,'stopped').sum())) for t in T))
for p in sys.argv[2].split(','):
    a,b=p.split('-');x,y=D(a,b,'math'),D(a,b,'zebra');print(p,'maths',q(x),'puzzles',q(y),'B',q(((x[0]+y[0])/2,(x[1]+y[1])/2)))
