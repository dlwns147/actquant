"""read275b.py [KREF..] (p134): does a base's 3 > 2 price order the 64 MEASURED single-unit benefits (step 274 A: X's late state, all KV 2 bit, one unit back at 3 bit)? Against how well one half of the 8 texts orders the other (ceiling)."""
import sys;KR=[int(a) for a in sys.argv[1:]] or [4];sys.argv=sys.argv[:1]
import warnings;warnings.simplefilter('ignore')
import itertools,numpy as np,read274 as R,sched179 as S
o=R.read('y');N0,d=R.N0,1;G=sorted(o);names=list(o[G[0]][0]);n=len(o[G[0]][0]['X0'])-1;BB={}
for kind in('recall','all tokens'):
    D=np.array([[o[g][0][a][:n,2][o[g][1][N0+d:N0+d+n] if kind=='recall' else slice(None)].sum() for a in names] for g in G]);BB[kind]=D[:,[names.index('X0')]]-D[:,[names.index(f'u{u}') for u in range(64)]]
rk=lambda a:np.argsort(np.argsort(a));sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1];K,V=slice(0,32),slice(32,64);A=slice(None)
for k,B in BB.items():
    H=[(list(t),[i for i in range(8) if i not in t]) for t in itertools.combinations(range(8),4)];c=[np.mean([sp(B[a].mean(0)[s],B[b].mean(0)[s]) for a,b in H]) for s in(A,K,V)];print(f'{k}: measured benefit, half of the texts against the other half: all {c[0]:.3f} K {c[1]:.3f} V {c[2]:.3f}; full-set reliability (2r/(1+r)) {2*c[0]/(1+c[0]):.2f}')
def prices(k):
    O=S.O+('p179h_k1' if k==4 else f'p275_r{k}');import glob
    Z=[np.load(f) for f in sorted(glob.glob(O+'_*-*.npz'))];g=lambda q:np.concatenate([z[q] for z in Z]);assert len(set(g('rids').tolist()))==32
    s1=g('kv_S1');I=g('kv_I').sum(-1);u=lambda a:np.moveaxis(a,2,3) if 0 else a
    f=lambda a:np.maximum(0,a).mean((0,1)).transpose(1,0,2).reshape(64)      # [att layer, role, head] -> K units 0..31 then V
    P=dict(X=np.maximum((I[...,0]/2).mean((0,1)),(s1[...,0]**2/2).mean((0,1))).transpose(1,0,2).reshape(64),conv=((s1[...,2]-s1[...,1])**2/2).mean((0,1)).transpose(1,0,2).reshape(64));return P
for k in KR:
    P=prices(k)
    if k==4: x4=P['X'];q=S.prices(S.load(S.O+'p179h_k1')[0],np.arange(32))[1][:,1]*2048;print('layout check, my price against sched179:',float(np.abs(q-x4).max()/x4.max()))
    for nm,p in P.items():
        print(f'base {k} price {nm}: '+' | '.join(f'{kk}: all {sp(p,B.mean(0)):+.3f} K {sp(p[K],B.mean(0)[K]):+.3f} V {sp(p[V],B.mean(0)[V]):+.3f}, a text [{min(sp(p,b) for b in B if b.any()):+.2f}, {max(sp(p,b) for b in B if b.any()):+.2f}]' for kk,B in BB.items()),'| top 7',sorted(np.argsort(-p)[:7].tolist()))
