"""readM.py (host): label-free early cut + rise (x at N8, XE + e at N16) against PM-KVQ on a fixed 8-bit state WITH added forgetting (M; P at .60): same items and seeds, item bootstrap"""
import json,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_';J=lambda n:json.load(open(R+n+'.json'));g=lambda a:{k:(float(v['right']),v['task']) for k,v in J('q179'+a)['rows'].items()}
for c,b,r,m in(('b50','XC','xb50','M'),('b60','XC','xb60','P'),('c50','XE','ec50','M')):
    W=g(c+b);Y={k.split('|')[1]:float(v['right']) for k,v in J('246_'+r).items()};O={k:Y.get(k,v[0]) for k,v in W.items()};M=g(c+m);assert set(M)==set(O);I=sorted({k.split('#')[0] for k in O});t=np.array([W[i+'#1'][1] for i in I])
    if c=='c50': print('end-rule texts of XE outside the closed ones, right:',sum(v[0] for k,v in W.items() if k not in Y),'of',sum(k not in Y for k in W))
    d=np.array([sum(O[i+s]-M[i+s][0] for s in('#1','#2'))*50 for i in I])
    for n,w in(('all',t!=''),('maths',t=='math'),('puzzles',t=='zebra')): x=d[w];q=x[np.random.default_rng(1).integers(0,len(x),(10000,len(x)))].mean(1);print(c,'ours -',m,n,'%+.1f [%.1f, %.1f]'%(x.mean(),*np.percentile(q,[2.5,97.5])))
