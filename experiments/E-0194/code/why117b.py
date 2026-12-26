"""why117b.py (host), post hoc: within the 36 texts of step 116, does the predicted shift of I7 single out the texts and tokens where I7 slips? per text: measured slip (step 114), measured log-odds drop moments, predicted (first order) and share of the 55 heads"""
import io,contextlib,os,json,numpy as np
from scipy.stats import spearmanr
H=os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): exec(open(H+'/read116.py').read())
q=np.load(A+'E-0194/q117.npz')['q55'].ravel()
def lp(n,f):
    d={}
    for i in(0,1):
        for r in map(json.loads,open(A+f%i)): d[r['rid']]=np.array(r['st'],float)[:,0]
    return d
V={k:lp(k,f) for k,f in dict(I7='E-0194/b/t114_I7_%d.jsonl',HX='E-0194/b/t114_HXp_%d.jsonl',I55='E-0194/b/t117_I55_%d.jsonl').items()}
lo=lambda l:(lambda x:x-np.log(-np.expm1(x)))(np.minimum(l,-5e-5));out=[]
print('text | slip x100 I7 HXp I55 | rms change of capped log-odds I7 I55 | predicted rms per token, first order: I7 all heads, Q55 only, I55 plan | sure tokens')
for t,r in enumerate(R):
    j=np.flatnonzero(wt[r])-1;e=Z[r][j];s={k:100*(np.exp(e)-np.exp(V[k][r][j])).sum() for k in V};c={k:np.sqrt(((lo(V[k][r][j])-lo(e))**2).mean()) for k in V}
    D=[pick(S[w],'I7')[t,:,0] for w in('r1','r2')];Dh=[pick(S[w],'HX1017')[t,:,0] for w in('r1','r2')];rm=lambda f:np.sqrt(np.mean([f(i)**2 for i in(0,1)])/len(j));p=(rm(lambda i:D[i].sum()),rm(lambda i:D[i][q].sum()),rm(lambda i:np.where(q,Dh[i],D[i]).sum()));out.append((s['I7'],s['HX'],s['I55'],c['I7'],c['I55'],*p,len(j)))
o=np.array(out)
for i in np.argsort(-o[:,0])[:12]: print(R[i],' '.join('%8.2f'%x for x in o[i]))
print('mean',' '.join('%8.2f'%x for x in o.mean(0)));print('Spearman over texts, slip of I7 with predicted rms all / Q55:',[round(spearmanr(o[:,0],o[:,k])[0],2) for k in(5,6)],'measured rms',round(spearmanr(o[:,0],o[:,3])[0],2))
al=sorted(V['I7'],key=lambda r:-(lambda j:(np.exp(Z[r][j])-np.exp(V['I7'][r][j])).sum())(np.arange(len(V['I7'][r])) if 0 else np.flatnonzero(Z[r][:len(V['I7'][r])]>=np.log(.99))))[:3]
