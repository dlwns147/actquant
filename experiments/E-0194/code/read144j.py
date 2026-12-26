"""read144j.py (host): step 144 N8, two seeds; written 12-27 08:0x before seed 2 of JS, JK or K is graded. JS - K at 95 % (frozen primary), JK - K at 97.5 % (second candidate, frozen after seed 1, so seed 2 alone is told too): PAYS above 0, DEAD if the upper end < +1.5, else OPEN. Deadlines of p75 beside it come from read144.py b."""
import json,numpy as np
import mk144 as X
E=X.E+'results/pu_';rg=np.random.default_rng(0)
def L(n): return {y['id']:100.*(y['value']>0 and not y['hit_cap']) for t in('math','zebra') for y in map(json.loads,open(E+f'{n}_{t}.jsonl'))}
V={a:L(n) for a,n in dict(K='d40bK',JS='d44bJS',JK='d44bJK').items()};k=sorted(V['K']);assert len(k)==400 and all(sorted(v)==k for v in V.values())
I=sorted({x.split('#')[0] for x in k});S=sorted({x.split('#')[1] for x in k});assert len(I)==200 and len(S)==2;M={a:np.array([[v[f'{i}#{s}'] for s in S] for i in I]) for a,v in V.items()}
def ci(d,a=5.): return d.mean(),*np.percentile(d[rg.integers(0,len(d),(20000,len(d)))].mean(1),(a/2,100-a/2))
v=lambda q:'PAYS' if q[1]>0 else 'DEAD' if q[2]<1.5 else 'OPEN';f=lambda q:'%+.1f [%.1f, %.1f]'%q
print({a:[round(float(x),1) for x in(m.mean(),*m.mean(0))] for a,m in M.items()},'(both, seed 1, seed 2)')
for a,b,p in(('JS','K',5.),('JK','K',2.5),('JK','JS',5.)): d=M[a]-M[b];q=ci(d.mean(1),p);print(f'{a} - {b} at {100-p} %:',f(q),'' if b=='JS' else 'FROZEN '+v(q),'| seed 1',f(ci(d[:,0])),'| seed 2 alone, 95 %',f(ci(d[:,1])))
