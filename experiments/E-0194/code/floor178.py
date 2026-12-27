"""floor178.py (host, numpy, no GPU; post hoc on step 177's law files): is the .048 / .033 miss of step 177 a wrong law, or the spread of the measurement itself?
paired difference W - A2F per head on the 16 unused texts; jackknife over texts gives its error; true size = mean of d^2 - error^2; also fit texts against unused texts at IDENTICAL constants (A2F: s149lf, s177lRv)"""
import numpy as np,con177 as C
w=C.widths();m=w!=C.IA;G=C.gram;E=C.E;f=lambda g:C.fit(g)[0].reshape(768,3)
gl,gh,g0=G(E+'s177lW2v'),G(E+'s177lRv'),G(E+'s149lf');n=len(gl);l,h,a=f(gl),f(gh),f(g0);print('texts',n,len(gh),len(g0),'changed heads',m.sum())
J=np.stack([f(np.delete(gl,i,0))-f(np.delete(gh,i,0)) for i in range(n)]);se=np.sqrt((n-1)/n*((J-J.mean(0))**2).sum(0));d=l-h
Ja=np.stack([f(np.delete(g0,i,0)) for i in range(len(g0))]);Jh=np.stack([f(np.delete(gh,i,0)) for i in range(n)])
by=np.abs(C.COST[w]-C.COST[C.IA])
def show(t,s):
    for i,k in((0,'a'),(1,'b'),(2,'c')):
        x,e=d[s][:,i],se[s][:,i];z=np.abs(x)/np.maximum(e,1e-9);print(f'  {t:12} {k}: mean |d| {np.abs(x).mean():.4f}, expected from the measurement error alone {(.798*e).mean():.4f}; signed {x.mean():+.4f}; median |d| {np.median(np.abs(x)):.4f}; true rms (d^2 - se^2) {np.sqrt(max((x**2-e**2).mean(),0)):.4f}, rms {np.sqrt((x**2).mean()):.4f}; heads with |d| > 2 se {100*(z>2).mean():.0f} %; worst 10 heads hold {100*np.sort(np.abs(x))[::-1][:10].sum()/np.abs(x).sum():.0f} % of |d|')
show('all changed',m)
for j in range(5):
    if (m&(w==j)).sum()>4: show(f'{C.WD[j]} bit n={int((m&(w==j)).sum())}',m&(w==j))
print('SAME constants, other texts (A2F, fit against unused, heads changed in W / the rest): mean |difference|',np.abs(a-h)[m].mean(0).round(4),np.abs(a-h)[~m].mean(0).round(4))
