"""step 17 primary: change of (HX1017 - DB7) and (HX1017 - exact) from penalty 0 to 1.5, joint prompt bootstrap; definitions of pen17.py"""
import sys,io,contextlib
A0=['w4_EX_0','w4_HX_0','w4_DB_0','w4_EX_1.5','w4_HX_1.5','w4_DB_1.5'];sys.argv=['x']+A0
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('pen17d','pen17')).read())
import os
if os.environ.get('SEEDS')=='01':   # mean of the two seed sets per prompt
    def load1(a):
        fs=[R+f'E-0190/out/d/{Z0[a]}_1.jsonl'] if a in Z0 else [R+f'E-0191/out/f/y_{a}_1{h}.jsonl' for h in 'ab'];return {r['group']:one(r) for f in fs for r in map(json.loads,open(f))}
    D1={a:load1(a) for a in A};ps=lambda g:g[0] if isinstance(g,tuple) else g
    assert all(set(P)<=set(D1[a]) for a in A),'prompt ids differ between seed sets'
    M={a:(M[a]+np.array([D1[a][p][:4] for p in P],float))/2 for a in A}
    for t,s in(('maths',mt),('structured',~mt)):
        for a in A: print(t,a,np.round(np.nanmean(M[a][s],0),1))
rg=np.random.default_rng(1)
for t,s in(('maths',mt),('structured',~mt)):
    n=int(s.sum());J=rg.integers(0,n,(10000,n))
    for x,y in(('HX','DB'),('HX','EX'),('DB','EX')):
        d=((M[f'w4_{x}_1.5']-M[f'w4_{y}_1.5'])-(M[f'w4_{x}_0']-M[f'w4_{y}_0']))[s]
        print(t,f'change of {x}-{y}, 0 to 1.5',{nm:'%+.2f [%.1f, %.1f]'%(d[:,k].mean(),*np.percentile(d[J][:,:,k].mean(1),[2.5,97.5])) for k,nm in enumerate(N) if t=='maths' or k in(0,3)})
