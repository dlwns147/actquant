import sys,numpy as np,multiprocessing as mp,sl164 as X
Q,PR=X.Q,X.PR
def f(a):
    k,p,s,form,tl=a;P=PR.prices(np.load(PR.OUT));H=Q.LIM[k];c=Q.Case(PR.Price(P,p,PR.surv(k,H)),p,H,int(Q.cap(p,H)*(1+s)));x,i=X.program(c,True,tl,1e-4,form);return a,round(i['cost'],4),round(i['bound'],4),i['gap'],round(i['seconds']),'\n   ',[q[1:] for q in X.downs(c,x,Q.F.units())]
J=[(k,p,s,m,300) for k,p,s in(('N8',60,0.),('N8',1024,.2),('N16',60,0.),('N8',4096,0.)) for m in('yf','yg')]
with mp.Pool(8) as q:
    for r in q.imap(f,J,1): print(*r,flush=True)
