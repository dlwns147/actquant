"""sel169.py (host): two disjoint sets of state heads, X and Y, with EQUAL sum of squares I per width class count and equal bytes; X = heads whose successive writes' errors reinforce, Y = whose do not. The published kind of price (I) says X = Y; ours says X > Y. Written to pair169.json for a fork test on fresh texts"""
import numpy as np,json,coh169b as H
from scipy.optimize import milp,LinearConstraint,Bounds
w,b=H.w,H.b;mt=lambda a,t:2048*H.c*a[t].mean((0,1));p=np.random.default_rng(0).permutation(32)
def choose(t):
    i,s=mt(H.I,t),mt(H.S2,t);u=np.array_split(t,2);lr=[np.log(np.maximum(mt(H.S2,q),1e-9)/np.maximum(mt(H.I,q),1e-9)) for q in u]
    up=[h for h in np.where((w<8)&(b>0)&(i>1e-3)&(i<.35))[0] if min(l[h] for l in lr)>.1];dn=[h for h in np.where((w<8)&(b>0)&(i>1e-3)&(i<.35))[0] if max(l[h] for l in lr)<.1]
    h=np.array(up+dn);z=np.r_[np.ones(len(up)),-np.ones(len(dn))];g=np.sqrt(s[h]*i[h])*0+np.where(z>0,i[h]*((s[h]/i[h])**.5-1),i[h]*(1-np.minimum(1.05,s[h]/i[h])**.5))+.15*i[h]
    A=[z*i[h]]+[z*(w[h]==v) for v in(2,3,4,6)];r=milp(-g,integrality=np.ones(len(h)),bounds=Bounds(0,1),constraints=LinearConstraint(np.array(A),[-.01,0,0,0,0],[.01,0,0,0,0]),options=dict(time_limit=20));x=r.x>.5;return h[x&(z>0)],h[x&(z<0)]
def told(n,X,Y,z):
    i,s=mt(H.I,z),mt(H.S2,z);R=np.maximum(i,s);print(n,len(X),'heads each; widths',dict(zip(*[q.tolist() for q in np.unique(w[X],return_counts=True)])),'slow in X, Y',(b[X]==2).sum(),(b[Y]==2).sum(),'| nats on told texts: I %.2f %.2f, S %.2f %.2f | X / Y: I %.2f S %.2f R %.2f'%(i[X].sum(),i[Y].sum(),s[X].sum(),s[Y].sum(),i[X].sum()/i[Y].sum(),s[X].sum()/s[Y].sum(),R[X].sum()/R[Y].sum()))
if __name__=='__main__':
    for a,z,n in((p[:16],p[16:],'half, held out'),(p[16:],p[:16],'other half, held out')): told(n,*choose(a),z)
    X,Y=choose(np.arange(32));told('all 32 (in sample)',X,Y,np.arange(32));json.dump(dict(X=X.tolist(),Y=Y.tolist()),open('pair169.json','w'))
