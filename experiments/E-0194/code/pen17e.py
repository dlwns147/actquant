"""pen17e.py: step 17, both seed sets: change 0 -> 1.5 inside each arm (the frozen rule for USE) and the same for the uncompressed reference at both caps; joint prompt bootstrap"""
import os,io,contextlib
os.environ['SEEDS']='01'
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('pen17e','pen17d')).read().replace('__file__',repr(__file__.replace('pen17e','pen17d'))))
rg=np.random.default_rng(2);Q={}
for p in('0','1.5'):
    L=[json.loads(l) for l in open(R+f'E-0191/out/f/ref_w16_{p}.jsonl')]
    for cap in(16384,32768): d={r['group']:one(dict(r,gen=r['gen'][:cap],stopped=r['stopped'] and len(r['gen'])<=cap)) for r in L};Q[p,cap]=np.array([d[g][:4] for g in P],float)
X={a:(M[f'w4_{a}_1.5'],M[f'w4_{a}_0']) for a in('EX','HX','DB')};X.update({f'uncompressed cap {c}':(Q['1.5',c],Q['0',c]) for c in(16384,32768)});X['gap HX - DB at 1.5']=(M['w4_HX_1.5'],M['w4_DB_1.5']);X['gap HX - DB at 0']=(M['w4_HX_0'],M['w4_DB_0'])
for t,s in(('maths',mt),('structured',~mt)):
    n=int(s.sum());J=rg.integers(0,n,(4000,n))
    for a,(x,y) in X.items(): d=(x-y)[s];print(t,a,{nm:'%+.1f [%.1f, %.1f]'%(d[:,k].mean(),*np.percentile(d[J][:,:,k].mean(1),[2.5,97.5])) for k,nm in enumerate(N) if t=='maths' or k in(0,3)})
