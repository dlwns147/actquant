"""sat237.py (host): POST HOC, why X's price misses: how much of each set's price sits in its few dearest heads, and does a price that saturates a head (x^g, summed) follow the replayed damage FK? No accuracy used in the fit question (target = FK, all texts)"""
import json,numpy as np;from scipy.stats import spearmanr
s=open('rival236.py').read();exec(s[s.index('import'):s.index("P['X, layers")])
c={a:st[v[2],w[v[0]]] for a,v in sx.items()}
for a in A: q=np.sort(c[a])[::-1];print(a,sx[a][0],'bit',len(q),'heads | X %.4f, top 5 heads carry %.0f %%, median head %.1e | FK %.0f RK %.0f, FK/X %.0f | right %+.0f'%(q.sum(),100*q[:5].sum()/q.sum(),np.median(q),F['FK'][a],F['RK'][a],F['FK'][a]/q.sum(),t[a]))
for g in(1,.75,.5,.35,.25): p={a:(c[a]**g).sum() for a in A};print('g',g,'against FK 17 %.3f, unseen 8 %.3f; RK %.3f %.3f; loss of right 17 %.3f, unseen %.3f'%tuple(spearmanr([p[a] for a in B],[y[a] for a in B])[0] for y in(F['FK'],F['RK'],{a:-t[a] for a in A}) for B in(A,U)),'| log-log slope on FK %.2f'%np.polyfit(np.log([p[a] for a in A]),np.log([F['FK'][a] for a in A]),1)[0])
