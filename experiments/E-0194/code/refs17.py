"""refs17.py FILE...: the vLLM reference (ref17.py), nothing compressed but (w4) the weights: unfinished thinking, cut off, right, at the cap 16,384 and at 32,768; same prompts and grading as pen17.py"""
import sys,io,contextlib
A0=sys.argv[1:];sys.argv=['x','w4_EX_0'];src=open(__file__.replace('refs17','pen17')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
rg=np.random.default_rng(0);O={}
for f in A0:
    Q=[json.loads(l) for l in open(R+f'E-0191/out/f/ref_{f}.jsonl')]
    for cap in(16384,32768): O[f,cap]={r['group']:one(dict(r,gen=r['gen'][:cap],stopped=r['stopped'] and len(r['gen'])<=cap)) for r in Q}
O['engine w4 KV3',16384]=D['w4_EX_0']
for (f,cap),d in O.items():
    for t in(1,0): M_=np.array([d[p][:4] for p in P if d[p][4]==t],float);j=rg.integers(0,len(M_),(4000,len(M_)));print(f,cap,'maths' if t else 'structured',len(M_),{n:'%.1f [%.1f, %.1f]'%(np.nanmean(M_[:,i]),*np.percentile(np.nanmean(M_[j][:,:,i],1),[2.5,97.5])) for i,n in enumerate(N) if t or i in(0,3)})
