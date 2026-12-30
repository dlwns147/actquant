"""readfx322.py [texts] (host): p164 point 2, frozen rule in mk322k.py. KL / a^2 of the priced error itself (exact state, exact writes) against the own-text forecast (mean of 8 draws) and the closed loop of fp322"""
import json,sys,numpy as np,sol322b as S
D=S.D;pr=[f'pr322b_nemo4b_{i}' for i in range(4)];I=json.load(open('../info322_nemo4b.json'));T=[int(x) for x in sys.argv[1:]] or [1,3,5,7]
def rd(f): z=np.load(D+f'E-0194/b/{f}.jsonl.kl.npz');return dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)))
X={i:rd(f'fx322_nemo4b_{i}') for i in T};own={i:S.rates(pr,[I['A'][i]])[0].mean(0)[:,:,-1] for i in T}
try: P={i:{**rd(f'fp322_nemo4b_{i}a'),**rd(f'fp322_nemo4b_{i}b')} for i in T}
except FileNotFoundError: P=None
H=[n[3:] for n in X[T[0]] if n[:2]=='fq'];A=B=C=0
for h in H:
    u=tuple(map(int,h.split('|')));m=lambda n:np.mean([np.nanmean(X[i][n+'|'+h]) for i in T]);q,k,o=m('fq')*16,m('fh')*4,m('f1');w=np.mean([own[i][u] for i in T]);s=np.mean([np.nanmean(P[i]['s|'+h]) for i in T]) if P else np.nan
    A+=.5<=q/w<=2;B+=not .5<=o/q<=2;C+=not .5<=s/o<=2;print(f'{h:7s} forecast {w:.3g} | open KL/a^2 at .25 {q:.3g} .5 {k:.3g} 1 {o:.3g} | .25/forecast {q/w:.2f}, 1/.25 {o/q:.3f} | closed {s:.3g}, closed/open {s/o:.2f}','by text .25/forecast',np.round([np.nanmean(X[i]['fq|'+h])*16/own[i][u] for i in T],2).tolist())
print(f'(i) small-error forecast right for {A} of 8 (>= 6: {A>=6}); (ii) curvature / saturation in {B}; (iii) feedback, writes or prompt in {C if P else "?"}')
