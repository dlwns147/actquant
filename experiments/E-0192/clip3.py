"""clip3.py: loss of old content at 2 bit from the clamp of the dithered grid, Gaussian entries, scale s fitted by least squares for nearest rounding (levels +-1, +-3)"""
import numpy as np
x=np.random.default_rng(0).standard_normal(200000); d=(np.arange(64)+.5)/64-.5
def near(s): return s*np.clip(2*np.floor(x/s/2)+1,-3,3)
def dith(s): y=x/s; return sum(s*np.clip(np.clip(2*np.floor((y+2*e)/2)+1,-3,3)-2*e,-3,3) for e in d)/64, sum((s*np.clip(np.clip(2*np.floor((y+2*e)/2)+1,-3,3)-2*e,-3,3)-x)**2 for e in d)/64
S=np.linspace(.3,1.2,91); s=S[np.argmin([((near(t)-x)**2).mean() for t in S])]
for n,t in (('fit for nearest',s),*((f's x {r}',s*r) for r in (1.1,1.25,1.5,1.75,2.))):
    m,e=dith(t); y=abs(x/t); p=(m-x)*x; print(n,'s/sigma',round(t,3),'| loss of old content a',round(p.sum()/(x*x).sum(),4),'| error energy',round(e.mean(),3),'| share of a from |y|<2, 2-3, >3',[round(p[k].sum()/(x*x).sum(),4) for k in (y<2,(y>=2)&(y<=3),y>3)],'entries',[round(k.mean(),3) for k in (y<2,(y>=2)&(y<=3),y>3)])
