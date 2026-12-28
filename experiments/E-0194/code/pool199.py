"""pool199.py ARM RIVAL [CAP]: mean over N4, N8, N16 of the paired difference in right answers (items resampled inside each length, both seeds together). For X - Z POST HOC: chosen after the three lengths were seen"""
import json,sys,numpy as np
A,Q=sys.argv[1:3];r=sys.argv[3] if len(sys.argv)>3 else '50';D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';g=np.random.default_rng(0);B=[];m=[]
for c in 'abc':
    R,P=[json.load(open(D+f'side_q179{c}{r}{a}.json'))['rows'] for a in(A,Q)];J=sorted({i[:-2] for i in R});d=np.array([sum(R[j+s]['right']-P[j+s]['right'] for s in('#1','#2'))/2 for j in J])*100;m.append(d.mean());B.append(d[g.integers(0,len(d),(10000,len(d)))].mean(1))
b=np.mean(B,0);print(A,'-',Q,'each',np.round(m,2),'mean %.2f [%.1f, %.1f]'%(np.mean(m),*np.percentile(b,[2.5,97.5])))
