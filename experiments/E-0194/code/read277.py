"""read277.py (host; rule frozen in log.md): bytes the rank steps free at N4 .50 against the damage they add, chosen on 8 texts, priced on the other 8, both ways, 20 splits"""
import glob,numpy as np,sched179 as S
Z=[np.load(f) for f in sorted(glob.glob(S.O+'p277_B_*.npz'))];s=np.concatenate([z['s'] for z in Z],1);r0=np.concatenate([z['r0'] for z in Z],1);en=np.concatenate([z['en'] for z in Z],1);n=s.shape[1];assert n==16
s=s.transpose(1,2,0,3).reshape(n,9,768);r0=r0.transpose(1,0,2).reshape(n,768);en=en.transpose(1,2,0,3).reshape(n,9,768);RK=Z[0]['ranks'].tolist();BN=Z[0]['bases'].tolist()
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));s2=st[:,0];end=s2.sum()+kv.sum();print(f'X with all at 2 bit: {1e3*end:.3f} m nats a token = state {1e3*s2.sum():.3f} + KV {1e3*kv.sum():.3f}')
for i in range(9): print(f'{BN[i//3]} r {RK[i%3]}: price sum over heads {1e3*(s[:,i]**2).mean(0).sum()/4096:.3f} m nats a token; median read energy lost {np.median(en[:,i].mean(0)):.3f}; heads whose price < half of their 2-bit price {int(((s[:,i]**2).mean(0)/4096<s2/2).sum())}')
print(f'removal: sum {1e3*(r0**2).mean(0).sum()/4096:.2f}; heads cheaper removed than at 2 bit {int(((r0**2).mean(0)/4096<s2).sum())}')
by=lambda r:1344+6144*r/128 if r else 0.
def run(cfg,a,b):
    f=lambda t:np.stack([s2]+[(s[t][:,i]**2).mean(0)/4096+s2*RK[i%3]/128 for i in cfg]+[(r0[t]**2).mean(0)/4096]);B=np.array([7488.]+[by(RK[i%3]) for i in cfg]+[0.]);P,Q=f(a),f(b);E=[]
    for h in range(768):
        c=0
        while 1:
            j=[k for k in range(len(B)) if B[k]<B[c]]
            if not j: break
            k=min(j,key=lambda k:(P[k,h]-P[c,h])/(B[c]-B[k]));E.append(((P[k,h]-P[c,h])/(B[c]-B[k]),B[c]-B[k],Q[k,h]-Q[c,h],P[k,h]-P[c,h],h,B[k]));c=k
    E.sort(key=lambda e:e[0]);fr=np.cumsum([e[1] for e in E]);d=np.cumsum([e[2] for e in E]);dp=np.cumsum([e[3] for e in E]);o=[]
    for lim in(.1,.25,.5,1.): k=np.flatnonzero(d<=lim*end);k2=np.searchsorted(dp,lim*end);o+=[fr[k[-1]] if len(k) else 0.,fr[k2-1] if k2 else 0.]
    return o
G=[np.random.default_rng(q).permutation(16) for q in range(20)]
for name,cfg in(('kq + removal',[0,1,2]),('st + removal',[3,4,5]),('coordinates + removal',[6,7,8]),('removal only',[])):
    v=np.array([run(cfg,*ab) for g in G for ab in((g[:8],g[8:]),(g[8:],g[:8]))]);m=v.mean(0)/1e6;t=lambda M:M*1e6/589824*128
    print(f'{name:22s}',' | '.join(f'+{int(100*l)} % damage: {m[2*i]:.2f} MB = {t(m[2*i]):.0f} tokens (last crossing; as planned {t(m[2*i+1]):.0f})' for i,l in enumerate((.1,.25,.5,1.))),'ALIVE' if t(m[2])>=300 else 'dead')
