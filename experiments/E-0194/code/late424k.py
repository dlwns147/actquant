# late424k.py: KOR's part of step 424 and the three tasks together at D = 308 (rule in late424.py)
import numpy as np,sys
o=sys.stdout;sys.stdout=open('/dev/null','w');exec(open('late424.py').read().replace("o=sys.stdout;sys.stdout=open('/dev/null','w');","").replace(";sys.stdout=o","",1).replace("split409.py').read())","split409.py').read());KC,KW,KP,KQ,KQ4=C,W,P,Q,Q4"));sys.stdout=o
ids=sorted(KP)
for a,nm in(('W4','W4 alone'),('Oz','nothing lowered')):
    S=KQ4 if a=='W4' else KQ;K=[]
    for i in ids:
        n,t=KP[i];w=KW[t][n];K.append([np.mean([KC[a][i,k][2] and S[f'{a}#{i}#{k}'] and (w<len(KC[a][i,k][1])<=w+d if d>0 else w+d<len(KC[a][i,k][1])<=w) for k in(0,1)]) for d in D])
    K=100*np.array(K);b=np.array([K[g.integers(len(K),size=len(K))].mean(0) for _ in range(4000)]);print(nm,'KOR',' | '.join(f'D {d}: {K[:,i].mean():.2f} [{np.percentile(b[:,i],2.5):.2f}, {np.percentile(b[:,i],97.5):.2f}]' for i,d in enumerate(D)),'|| three tasks, D 308: %.2f'%((2*T[nm][3]+K[:,3].mean())/3))
