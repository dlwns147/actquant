"""lag300.py (host): recall slips by distance and by third of the text, X against fill (round i13: C3 = fill empties the queue, so near slips up?)"""
import room300 as Q,numpy as np
B=[(1,8),(9,32),(33,420)]
for x,f,t in(('XH','FH','.50'),('XK','FK','.60')):
    e=np.minimum(Q.end[x],Q.end[f])
    for l,h in B:
        r=[]
        for k in(x,f):
            y=Q.Y[k];m=np.arange(420)[None]<e[:,None];m=m&(y[:,:,3]==0)&(y[:,:,5]>=l)&(y[:,:,5]<=h);r.append((((y[:,:,0]>0)&m).sum(1),m.sum(1)))
        g=lambda w:100*(w@r[1][0]/(w@r[1][1])-w@r[0][0]/(w@r[0][1]));b=g(Q.W);print(t,'lag',l,h,'slips a 100: X %.2f fill %.2f'%tuple(100*a.sum()/n.sum() for a,n in r),'diff %+.2f [%.2f, %.2f]'%(g(np.ones(100)),*np.percentile(b,[2.5,97.5])))
    for a,b_ in((0,1/3),(1/3,2/3),(2/3,1)):
        fs=lambda k:np.array([100*(Q.Y[k][i,int(a*e[i]):int(b_*e[i]),:4]>0).any(1).mean() for i in range(100)]);print(t,'third %.1f'%a,'fresh errors X %.2f fill %.2f'%(fs(x).mean(),fs(f).mean()),Q.ci(fs(f)-fs(x)))
