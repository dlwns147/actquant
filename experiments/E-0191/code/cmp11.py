import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/'
z={p:np.load(D+p+'_lin.npz') for p in ('W5S','W5E','HG7','HX1017','DB7')}
for n in 'abc': d=z['W5E'][n]-z['W5S'][n]; i=np.argsort(-np.abs(d).ravel())[:6]; print(n,'W5E-W5S: median |d|',np.median(np.abs(d)).round(5),'mean',d.mean().round(5),'top',[(f'{j//32}.{j%32}',round(float(d.ravel()[j]),3)) for j in i])
