"""why118.py (host), post hoc after step 118: is a failure a property of the text? slip of the same plan on the same forced text in two runs that differ only in the batch (step 114, step 118 lane 0), I7 / G7 / I55 / HX fitted and assembled, and where the first large slip sits"""
import io,contextlib,os
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score118.py')).read())
from scipy.stats import spearmanr
a,b=S['I7 step 114'],S['I7 from the start'];print('same plan, other batch: Pearson %.2f Spearman %.2f'%(np.corrcoef(a,b)[0,1],spearmanr(a,b)[0]));o=np.argsort(-(a+b))[:12]
G={k:{**lp(f%0),**lp(f%1)} for k,f in dict(G7='E-0194/b/t114_G7_%d.jsonl',I57='E-0194/b/t117_I57_%d.jsonl',H55='E-0194/b/t117_H55_%d.jsonl',I55='E-0194/b/t117_I55_%d.jsonl',H57='E-0194/b/t117_H57_%d.jsonl').items()};X={k:sl(v) for k,v in G.items()};X={'I7':a,'I7b':b,'P':S['I7 after the prompt'],'S':S['I7 at the price switch'],**X}
print('text        '+' '.join(f'{k:>5s}' for k in X))
for t in o: print(R[t][:11],' '.join('%5.0f'%v[t] for v in X.values()))
K=list(X);print('Spearman between runs over texts');[print(f'{k:4s}',' '.join('%5.2f'%spearmanr(X[k],X[l])[0] for l in K)) for k in K]
# difference of the two runs in the thinking part: how early do they part?
d=[];
for r in R:
    n=min(len(V[r+'_0']),len(O['I7'][r]));u=np.abs(V[r+'_0'][:n]-O['I7'][r][:n]);d.append((np.argmax(u>.001),u.mean(),np.abs(O['I7'][r][:n]-Z[r][:n]).mean()))
d=np.array(d);print('first step where the two runs differ by > .001: median',np.median(d[:,0]),'| mean |difference| of log p',d[:,1].mean().round(4),'against |I7 - exact|',d[:,2].mean().round(4))
