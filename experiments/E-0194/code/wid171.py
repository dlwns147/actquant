"""wid171.py (host): last widths of the 768 state heads at A2's bytes, exact: by sum of squares (I) or by our score R = max(mean I, mean S^2). Chosen on 16 texts, priced on the other 16"""
import numpy as np,price164 as P4
from scipy.optimize import milp,LinearConstraint,Bounds
F=P4.F;z=[np.load(F.D+f'E-0191/out/f/p164h_s0_{p}.npz') for p in P4.PARTS];g=lambda k:np.concatenate([x[k] for x in z]);I=g('st_I').sum(-1).reshape(32,3,768,5)/2;S=g('st_S1').reshape(32,3,768,5)**2/2
Wd=np.array([2,3,4,6,8]);sb=np.array([2048*b+256+(1024 if b==2 else 256) for b in Wd],float);A=np.zeros((768,3840))
for i in range(768): A[i,5*i:5*i+5]=1
m=lambda a,t:a[t].mean((0,1));R=lambda t:np.maximum(m(I,t),m(S,t))
def plan(c,B): r=milp(c.ravel(),integrality=np.ones(3840),bounds=Bounds(0,1),constraints=[LinearConstraint(A,1,1),LinearConstraint(np.tile(sb,768)[None],0,B)],options=dict(time_limit=20,mip_rel_gap=1e-4));return r.x.round().reshape(768,5).argmax(1)
B=6998368-8*264*768-96;p=np.random.default_rng(0).permutation(32);w=np.array(F.units()['width']);a2=np.searchsorted(Wd,w);print('A2 bytes',sb[a2].sum(),B)
for a,b,n in((p[:16],p[16:],'half'),(p[16:],p[:16],'other half')):
    P=dict(A2=a2,I=plan(m(I,a),B),R=plan(R(a),B),S=plan(m(S,a),B));q=np.arange(768);print(n,'nats per 2,048 tokens on the other 16 texts:')
    for k,v in P.items(): print(f'  widths by {k:2}: sum of squares {m(I,b)[q,v].sum():6.2f} | squared sum {m(S,b)[q,v].sum():6.2f} | R {R(b)[q,v].sum():6.2f} | heads at 2 3 4 6 8',np.bincount(v,minlength=5).tolist(),'| other width than I:',int((v!=P['I']).sum()))
