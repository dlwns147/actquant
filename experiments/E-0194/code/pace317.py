"""pace317.py (host, CPU; owed 18, from k98): which rule gives back the MEASURED period dependence of a head's damage, d(bits, P) / d(bits, 9): one common (9 / P)^.5 (ours), or PACE's decay form E_h = e_h / (1 - a_h^(2 P)) (2610.29545 Eq. 5), damage ~ E_h or E_h^2 (it does not say how E_h maps to KL: both)? a_h = 2^(-1 / half life), feat217.npz, calibration texts. Written 12-31 01:1x before any number of it was seen.
Measured = sched317.raw (16 pricing texts, periods 2, 4 against 9), without the floor. READ: total damage error by width (sum over heads, forecast / measured) and damage-weighted |log ratio| a head; quartiles of half life apart. If PACE's form has a weighted error lower by >= 10 % in both halves of the texts, it goes into the queue as a rival arm; else the common law stays and PACE's factor is told as the worse rule here"""
import numpy as np,sched317 as Z
I,S1,ids=Z.raw();hl=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz')['half'];n=len(ids);PS=np.array(Z.PS,float);v=lambda t:np.maximum(I[t].mean((0,1)),(S1[t]**2).mean((0,1)))/2/2048
lg=2*PS[None]*np.log(.5)/hl[:,None];E=1/-np.expm1(lg);F={'law .5':np.repeat(np.sqrt(9/PS)[None],768,0),'PACE E':E/E[:,3:],'PACE E^2':(E/E[:,3:])**2,'constant 1':np.ones((768,4)),'9/P':np.repeat((9/PS)[None],768,0)}
Qh=np.digitize(hl,np.quantile(hl,[.25,.5,.75]));print('half life quartiles',np.quantile(hl,[0,.25,.5,.75,1]).round(1));tot={k:[] for k in F}
for nm,t in(('all',np.arange(n)),('texts A',np.arange(0,n,2)),('texts B',np.arange(1,n,2))):
    d=v(t);print('==',nm)
    for w in range(4):
        for j in(1,2):
            x,y=d[:,w,3],d[:,w,j];g=np.arange(768)!=720;s=f'{Z.W[w]} bit P{int(PS[j])} measured total ratio %.2f, by half-life quartile %s |'%(y[g].sum()/x[g].sum(),[round(float(y[g&(Qh==q)].sum()/x[g&(Qh==q)].sum()),2) for q in range(4)])
            print(s,' '.join('%s %.2f'%(k,(x*f[:,j])[g].sum()/y[g].sum()) for k,f in F.items()))
    for k,f in F.items():
        e=[np.average(abs(np.log(np.maximum(d[g,w,j],1e-12)/np.maximum(d[g,w,3]*f[g,j],1e-12))),weights=d[g,w,3]) for w in range(4) for j in(1,2)];tot[k].append(np.mean(e))
print('damage-weighted |log(measured / forecast)| a head: all, A, B');[print(' ',k,np.round(x,3)) for k,x in tot.items()]
