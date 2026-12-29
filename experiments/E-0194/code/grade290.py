"""grade290.py (host): steps 290, 291, frozen reading of mk290.py, mk291.py: counters at .50: X, L (WL), P (WP), S (L with the heads of its row cuts permuted): right % of the 420 lines, differences by text bootstrap, new recall errors on matched accesses, lines by position"""
import re
t=open('grade269b.py').read();a=t.index("for c in 'HK':\n    for a in NM: read");b=t.index("lag=np.full");c=t.index("for c in 'HK':\n    l,h=WIN[c]")
exec(t[:a]);[read(k,f'q179t{n}') for k,n in(('X','69XH'),('N','69NH'),('H','69HH'),('L','50WLH'),('P','50WPH'),('S','50WSH'),('M','50WMH'))];exec(t[b:c])
for a in Y: print(f'{a}: right {R(a).mean():.1f} | by 60 lines',' '.join(f'{R(a,u,u+60).mean():.0f}' for u in range(0,420,60)),f'| ends by itself {100*E[a][0]:.0f} % | tokens {E[a][1]:.0f}')
def new(a,b):   # grade269b's count: accesses with right history in both, recall error now, pooled over texts
    m=cl[a]&cl[b]&(lag>0);e=[(m&(Y[z][:,:,0]>0)).sum(1) for z in(a,b)];k=m.sum(1);f=lambda w:100*(w@(e[0]-e[1]))/np.maximum(w@k,1);v=f(W);return f'{e[0].sum()}:{e[1].sum()} of {k.sum()} {f(np.ones(M.NI)):+.2f} [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]'
for a,b in(('M','X'),('M','P'),('M','H'),('L','X'),('P','X'),('L','S'),('P','L'),('L','H'),('P','H')):
    if a in Y and b in Y: print(f'{a} - {b}: right',ci(R(a)-R(b)),'| new recall errors a 100',new(a,b))
g=lambda f:{json.loads(l)['group']:json.loads(l)['gen'] for l in open(G.D+f'E-0194/b/{f}.jsonl')}
if 'L' in Y: x,l=g('q179t69XH'),g('q179t50WLH');print("X's text is the start of L's in",sum(l[k][:len(v)]==v for k,v in x.items()),'of',len(x))
