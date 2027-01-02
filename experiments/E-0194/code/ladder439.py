"""ladder439.py (host, seconds; round i58): what the engine's own KV ladder (win179.lowered, one width down at a time) does to a group of 128 rotated values against coding fresh at the low width (KIVI min/max, round to nearest). Synthetic groups; squared error of the stored value, ratio of sums"""
import numpy as np
R=np.random.default_rng(0)
def code(x,w): lo,hi=x.min(-1,keepdims=True),x.max(-1,keepdims=True);s=np.maximum((hi-lo)/(2**w-1),1e-12);return np.round((x-lo)/s)*s+lo
def low(x,w): L=2**(w+1)-1;lo,hi=x.min(-1,keepdims=True),x.max(-1,keepdims=True);u=np.maximum((hi-lo)/L,1e-12);return code((np.floor(np.clip(np.round((x-lo)/u),0,L)/2)*2+.5)*u+lo,w)
for n,x in(('gaussian',R.normal(size=(20000,128))),('laplace',R.laplace(size=(20000,128))),('uniform',R.random((20000,128)))):
    e=lambda y:((y-x)**2).sum();a=code(x,4);b=low(a,3);c=low(b,2);f3,f2=code(x,3),code(x,2);p2=low(code(x,3),2)
    t=(np.floor(np.round((a-a.min(-1,keepdims=True))/((a.max(-1,keepdims=True)-a.min(-1,keepdims=True))/15))/4)*4+1.5)*((a.max(-1,keepdims=True)-a.min(-1,keepdims=True))/15)+a.min(-1,keepdims=True)
    print(f'{n}: 3 bit, ladder / fresh {e(b)/e(f3):.3f} | 2 bit, ladder 4>3>2 / fresh {e(c)/e(f2):.3f} | 2 bit, 4>2 fresh coder on 4-bit values / fresh {e(code(a,2))/e(f2):.3f} | 3>2 ladder / fresh {e(p2)/e(f2):.3f} | ladder = top two bits of the 4-bit code, midpoint: largest difference {abs(t-c).max():.1e}')
