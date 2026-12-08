import numpy as np
def _mlp(a):
    w=a['q']['w'] if 'q' in a else a['w']; return np.mean([w[k] for k in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj')],0)
def g(a):
    b=_mlp(a); L=len(b); return float(np.mean((1-2*np.arange(L)/(L-1))*(b-b.mean())))
def mb(a): return float(_mlp(a).mean())
