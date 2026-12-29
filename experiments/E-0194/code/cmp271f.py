import sys;sys.argv=['x']
import numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import price271 as P
S=P.S;a=S.prices(P.N,np.array([0]));z=np.load(S.O+'p271f_test.npz');U=lambda y:np.moveaxis(y[...,[1,0]],3,2).reshape(1,-1,64,2);g=lambda k:z[k]
x=dict(sI=g('st_I').sum(-1).reshape(1,-1,768,5)/2,sS=g('st_S1').reshape(1,-1,768,5)**2/2,kI=U(g('kv_I').sum(-1))/2,kS=U(g('kv_S1'))**2/2);b=S.prices(x,np.array([0]));print('one text, slow file against fast:',P.cmp(a,b));print('for scale, text 0 against text 1, slow file:',P.cmp(a,S.prices(P.N,np.array([1]))))
I=P.S.prices(dict(x,sS=x['sS']*0),np.array([0]));print('share of state entries (2 to 6 bit) where the squared sum S sets the price, 8 texts, need | ones:',[round(float((y['sS'].mean((0,1))[:,:4]>y['sI'].mean((0,1))[:,:4]).mean()),3) for y in(P.N,P.O)])
print('state 8-text prices from I alone against max(I, S):',P.cmp(P.S.prices(P.O,P.al),P.S.prices(dict(P.O,sS=P.O['sS']*0),P.al)))
