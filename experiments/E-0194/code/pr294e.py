"""pr294e.py: check round of step 294 on calibration texts 16 to 32: X; C = the directions that passed Holm in round 2 (clean window: K2 +.48, sall +.46) together; Ch = half of it; beside, chosen after the look: B = every direction with p < .05 at its best step (sslow +.64, N +.29, retaken +1, K3 -1 as well), K = K3 down alone (.972 in round 2)"""
import re;s=open('pr294d.py').read();s=s[:s.index("assert len(D)==19")];exec(s)
E={a:(u,v) for a,u,v in D};fix=lambda s,k:(np.where(np.arange(5)[None]==4,0,s),np.maximum.accumulate(k,1))
mk=lambda c:fix(X[0]*np.exp(sum(t*E[a][0] for a,t in c)),X[1]*np.exp(sum(t*E[a][1] for a,t in c)));C=[('K2',.48),('sall',.46)];B=C+[('sslow',.64),('N',.29),('retaken',1.),('K3',-1.)]
Q=[('X',X),('C',mk(C)),('Ch',mk([(a,t/2) for a,t in C])),('B',mk(B)),('K',mk([('K3',-1.)]))]
np.savez('../pr294e.npz',names=[q[0] for q in Q],st=np.array([q[1][0] for q in Q]),kv=np.array([q[1][1] for q in Q]),sets=[-1]*len(Q),lo=16,hi=32)
