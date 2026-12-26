"""role114.py (host), post hoc check of partner p56 point 1: slip and loss of step 114 (b) on the 96 puzzle texts by role inside the solution: house label, field name first time in the text / again, assigned value, rest; and the sure tokens that fall below .5"""
import re,io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('role114','score114')).read())
RO=('label','key first','key again','value','punct','before')
def role(k):
    g=SP[k]['hist'];n=g.index(TE);P=[T.decode([x]) for x in g[n+1:]];s=''.join(P);j=s.find('"solution"');o=np.cumsum([0]+[len(p) for p in P]);lab=np.full(len(s),5);seen=set()
    if j>=0:
        lab[j+10:]=4
        for m in re.finditer(r'"((?:[^"\\]|\\.)*)"(\s*:)?',s[j+10:]):
            a,b=j+10+m.start(1),j+10+m.end(1);w=m.group(1)
            if m.group(2): r=0 if w.startswith('House') else 2 if w in seen else 1;seen.add(w)
            else: r=3
            lab[a:b]=r
    c=np.full(len(g)-1,-1)
    for i in range(len(P)): z=lab[o[i]:o[i+1]];c[n+i]=z.min() if len(z) else 5
    return c,P,n
K=[k for k in I if SP[k]['meta']['task']=='zebra'];R={k:role(k) for k in K};print('tokens a text',{r:round(np.mean([(R[k][0]==i).sum() for k in K]),1) for i,r in enumerate(RO)})
for a in D:
    l=np.zeros((len(K),6));q=np.zeros((len(K),6));bad=[]
    for x,k in enumerate(K):
        e,p=Z['ZERO'][k][:,0],Z[a][k][:,0];c,P,n=R[k];sure=e>=np.log(.99)
        for i in range(6): u=c==i;l[x,i]=(e-p)[u].sum();q[x,i]=100*(np.exp(e)-np.exp(p))[u&sure].sum()
        bad+=[(RO[c[i]],P[i-n]) for i in np.flatnonzero(sure&(c>=0)&(p<np.log(.5)))]
    print(f'{a:4s} loss nat '+' '.join(f'{r} {v:.3f}' for r,v in zip(RO,l.mean(0)))+' | slip x100 '+' '.join(f'{r} {v:.1f}' for r,v in zip(RO,q.mean(0)))+f' | texts with key slip > 10: {(q[:,1:3].sum(1)>10).sum()} | below .5: {len(bad)} {bad[:20] if a in("I7","G7") else ""}')
