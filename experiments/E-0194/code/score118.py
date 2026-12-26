"""score118.py (host): step 118, frozen reading in plan.md, written before output: slip (probability lost at sure answer tokens x 100 a text) of I7 by the time it starts; 36 texts of step 116"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';wt=np.load(A+'E-0194/w116_m.npz');Z={}
def lp(f): return {r['rid']:np.array(r['st'],float)[:,0] for r in map(json.loads,open(A+f))}
for i in(0,1): Z.update(lp(f'E-0191/out/f/t96_{i}_ZERO.jsonl'))
V=lp('E-0194/b/t118_I7.jsonl');O={k:{**lp(f%0),**lp(f%1)} for k,f in dict(I7='E-0194/b/t114_I7_%d.jsonl',HXp='E-0194/b/t114_HXp_%d.jsonl').items()};R=sorted(wt.files)
def sl(d,k=''): return np.array([100*(np.exp(Z[r][j])-np.exp(d[r+k][j])).sum() for r in R for j in [np.flatnonzero(wt[r])-1]])
S={'I7 step 114':sl(O['I7']),'HXp':sl(O['HXp']),**{'I7 '+n:sl(V,'_'+k) for n,k in(('from the start','0'),('after the prompt','P'),('at the price switch','S'))}};g=np.random.default_rng(118)
def c(d): j=g.integers(0,len(d),(10000,len(d)));return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))),np.percentile(d[j].mean(1),2.5)
for k,v in S.items(): print(f'{k:22s}',c(v)[0],'texts > 50:',(v>50).sum(),np.sort(v)[-7:].round().tolist())
a,p,s,h=S['I7 from the start'],S['I7 after the prompt'],S['I7 at the price switch'],S['HXp'];G=(a-h).mean();print('start - after prompt',c(a-p)[0],'| after prompt - price switch',c(p-s)[0],'| start - price switch',c(a-s)[0],'| gap to HXp',c(a-h)[0]);f=(a-s).mean()/G
print('share of the gap that is gone when I7 starts at the price switch %.2f'%f,'| FROZEN:','EARLY WRITES' if f>=.7 and c(a-s)[1]>0 else 'STILL THERE' if f<=.3 else 'BOTH')
