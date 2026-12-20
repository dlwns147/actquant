import numpy as np
A=(5**.5-1)/2; rng=np.random.default_rng(1); N=4096; M=20000
psi=rng.random(M); x0=rng.random(M)*5
def d(mode,t):
    if mode=='lin+': return np.mod(psi+t*A,1)-.5
    if mode=='lin-': return np.mod(psi-t*A,1)-.5
    if mode=='quad': return np.mod(t*t*A+t*psi,1)-.5
    if mode=='iid': return rng.random(M)-.5
for mode in ('lin+','lin-','quad','iid'):
    x=x0.copy(); true=x0.copy(); S=[]
    for t in range(N):
        b=rng.standard_normal(M)*0.05      # small real update
        true=true+b; y=x+b; dd=d(mode,t)
        x=np.round(y+dd)-dd                 # no clipping, unit grid
        S.append(np.mean(x-true)), 
        if t in (0,1,2): pass
    e=x-true
    w=np.array(S)
    print(f"{mode:5s} mean signed err @32/128/1024/4096: {w[31]:+.3f} {w[127]:+.3f} {w[1023]:+.3f} {w[-1]:+.3f}   rms@4096 {np.sqrt(np.mean(e**2)):.3f}")
