"""read277b.py: read277.py's verdict is VOID (reader fault, seen on its output): it set removal priced by S^2 against 2-bit prices by max(I, S^2), and its base (.46 nats a token) is a few heads X never holds at 2 bit. Here: S^2 on both sides; base = X's own queue at N4 .50, widths it really ends at; NO credit for the rounding damage a step takes away (increments >= 0). Same limits, same splits."""
import glob,numpy as np,sched179 as S,price271 as PM
Z=[np.load(f) for f in sorted(glob.glob(S.O+'p277_B_*.npz'))];cat=lambda k:np.concatenate([z[k] for z in Z],1);s=cat('s');n=s.shape[1];s=s.transpose(1,2,0,3).reshape(n,9,768);r0=cat('r0').transpose(1,0,2).reshape(n,768);RK=[96,64,32]
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));T=S.LIM['N4'];p=S.prompts('N4')[0][0];E,e=S.solve('Q',S.cap(.5,'N4',p),p,T,st,kv,PM.m,0);w=np.full(768,8)
for a,k,i,b in E:
    if k=='s': w[i]=b
j=np.array([S.W.index(v) for v in w]);sq=x['sS'].mean((0,1))/2048;sq=sq-sq[:,4:];sv=np.maximum(sq[np.arange(768),j],0);kS=(x['kS'].mean((0,1))/2048).sum()
end=sv.sum()+kS;print('X ends at token',e-p,'state heads at 2 3 4 6 8 bit',[int((w==b).sum()) for b in S.W],f'| rate by max(I, S2): state {1e3*st[np.arange(768),j].sum():.2f} KV {1e3*kv.sum():.2f} m nats a token; by S2: state {1e3*sv.sum():.2f} KV {1e3*kS:.2f}')
P0=(s**2).mean(0)/4096;R0=(r0**2).mean(0)/4096;srt=np.sort(R0)[::-1];print('removal: sum %.1f m nats; top 5 heads %.1f, top 50 %.1f, cheapest 384 together %.3f, cheapest 600 %.3f'%(1e3*R0.sum(),1e3*srt[:5].sum(),1e3*srt[:50].sum(),1e3*srt[384:].sum(),1e3*srt[168:].sum()));print('dearest to remove (layer, head):',[(int(i)//32,int(i)%32,round(1e3*R0[i],2)) for i in np.argsort(-R0)[:8]]);
for i in(1,2,4,5,7,8): v=np.sort(P0[i])[::-1];print(('kq','st','co')[i//3],RK[i%3],'sum %.2f, top 20 heads %.2f, cheapest 700 %.3f m nats'%(1e3*v.sum(),1e3*v[:20].sum(),1e3*v[68:].sum()))
by=np.array([S.B[k] for k in j]);
def run(cfg,a,b):
    # bytes of a head at rank r: fixed part 1,344, the rest scales with r
    B=np.stack([by]+[1344+(by-1344)*RK[i%3]/128 for i in cfg]+[0*by]);f=lambda t:np.stack([0*sv]+[(s[t][:,i]**2).mean(0)/4096 for i in cfg]+[(r0[t]**2).mean(0)/4096]);P,Q=f(a),f(b);E=[]
    for h in range(768):
        c=0
        while B[c,h]>0:
            jj=[k for k in range(len(B)) if B[k,h]<B[c,h]];k=min(jj,key=lambda k:(P[k,h]-P[c,h])/(B[c,h]-B[k,h]));E.append(((P[k,h]-P[c,h])/(B[c,h]-B[k,h]),B[c,h]-B[k,h],Q[k,h]-Q[c,h],k==len(B)-1));c=k
    E.sort(key=lambda e:e[0]);fr=np.cumsum([e[1] for e in E]);d=np.cumsum([e[2] for e in E]);o=[]
    for lim in(.1,.25,.5,1.): k=np.flatnonzero(d<=lim*end);k=k[-1] if len(k) else 0;o+=[fr[k],sum(e[3] for e in E[:k+1])]
    return o
G=[np.random.default_rng(q).permutation(16) for q in range(10)];t=lambda M:M/589824*128
for name,cfg in(('kq + removal',[0,1,2]),('st + removal',[3,4,5]),('coordinates + removal',[6,7,8]),('removal only',[])):
    v=np.array([run(cfg,*ab) for g in G for ab in((g[:8],g[8:]),(g[8:],g[:8]))]);m=v.mean(0);lo=v.min(0)
    print(f'{name:22s}',' | '.join(f'+{int(100*l)} %: {m[2*i]/1e6:.2f} MB = {t(m[2*i]):.0f} tokens [least split {t(lo[2*i]):.0f}], removed heads {m[2*i+1]:.0f}' for i,l in enumerate((.1,.25,.5,1.))),'ALIVE' if t(m[2])>=300 else 'dead')
