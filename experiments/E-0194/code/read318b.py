"""read318b.py (host): split with the uncut fill baseline taken off, rule in mk318b.py"""
import numpy as np,pairsx as P
e='.jsonl.sxe.npz';M,rc=P.load('q179c50V_fM','../info318s.json','_300g',parts=range(1,5),ext=e);B={}
for k in(1,2):
    z=np.load(f'{P.D}q179c50V_fB{k}{e}')
    for f in z.files:
        if '_300gB' in f: B[f.split('_300g')[0]]=z[f][:,2]
assert set(B)==set(rc);w=np.random.default_rng(0).integers(0,20,(20000,20))
for c in('N4_50','N8_50'):
    X=[]
    for q in sorted(B): x,t,e_=M['G'+c][q];e_=min(e_,rc[q]);X.append([v[t:e_].sum() for v in(x,M['V'+c][q][0],M['K'+c][q][0],B[q])])
    X=np.array(X);f=lambda x:np.array([x[...,3]/x[...,0],(x[...,1]-x[...,3])/x[...,0],(x[...,2]-x[...,3])/x[...,0],(x[...,0]-x[...,1]-x[...,2]+x[...,3])/x[...,0]]).T
    m=f(X.sum(0));b=np.percentile(f(X[w].sum(1)),[2.5,97.5],0);print(c,' | '.join('%s %.3f [%.3f, %.3f]'%(n,m[i],b[0,i],b[1,i]) for i,n in enumerate(('uncut 8 bit','state cuts','KV cuts','interaction'))))
