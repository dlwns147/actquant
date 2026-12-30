"""grade308.py (host): step 308, the frozen rules of mk308.py; read only when the three arms hold all 100 texts; intervals of the three arms 98.3 %"""
import json,numpy as np,tokenizers,mk305 as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,4000)
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/NI,2.5):.1f}, {np.percentile(W@d/NI,97.5):.1f}]'
A={}
N=dict(K4='q179kx1G',KV4='q179kx2G',KVq='q179kx3G');F=lambda a:'ref305_U' if a=='UL' else N.get(a,'q179t69'+a)
for a in('UL','GL',*N):
    o={}
    for l in open(G.D+f'E-0194/b/{F(a)}.jsonl'): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    assert len(o)==NI,(a,len(o));Y=np.stack([o[i][0] for i in range(NI)]);assert Y.shape[1]==n,Y.shape
    A[a]=Y,np.array([o[i][1] for i in range(NI)]),np.array([o[i][2] for i in range(NI)]),np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)])
right=lambda a,s=0,e=n:100*(A[a][0][:,s:e,4]>0).mean(1);fe=lambda Y:(Y[...,:4]>0).any(-1);Q=range(0,n,n//4)
for a,(Y,st,L,E) in A.items(): print(a,'right %.1f'%right(a).mean(),'quarters',[round(right(a,s,s+n//4).mean(),1) for s in Q],'ends %d %% tokens %d last line %d'%(100*st.mean(),L.mean(),E.mean()),'fresh a 100 lines up to it',{k:round(100*np.mean([(Y[i,:E[i],z]>0).mean() if E[i] else 0 for i in range(NI)]),2) for z,k in enumerate(('recall','op','sum','missing'))})
def both(a,b,f,part=0.):
    e=np.minimum(A[a][3],A[b][3]);g=lambda x,i:100*f(A[x][0][i,int(part*e[i]):e[i]]).mean() if e[i] else 0.;return np.array([g(a,i)-g(b,i) for i in range(NI)])
R=lambda Y:Y[...,4]>0
import brk304 as B
BR={a:B.breaks(F(a)) for a in A};print('texts that leave the form',BR);V=[]
for a in N:
    d=right(a)-right('GL');lo,hi=np.percentile(W@d/NI,[.85,99.15]);V.append((d.mean(),lo,hi));print(a,'- G right %+.2f [%.2f, %.2f] (98.3 %%)'%V[-1])
print('SPLIT of the gain, points of all 720 lines (p155, added 12-30 20:0x before any output of the arms was read): lines BOTH wrote (Y missing = 0 in both; remembering) | the rest (form, reach); 98.3 % intervals')
for a in[*N,'UL']:
    m=(A[a][0][...,3]==0)&(A['GL'][0][...,3]==0);D=(A[a][0][...,4]>0)*1.-(A['GL'][0][...,4]>0)
    z=[(100*(D*w).mean(1)) for w in(m,~m)];print(a,'- G',*('%+.2f [%.2f, %.2f]'%(x.mean(),*np.percentile(W@x/NI,[.85,99.15])) for x in z))
print('VERDICT','WRONG RATE' if any(m>=2 and l>0 for m,l,h in V) else 'RATE RIGHT' if all(h<2 for m,l,h in V) else 'OPEN')
for a,c in(('K4','GL'),('KV4','GL'),('KVq','GL')): print(a,'-',c,'all lines',ci(right(a)-right(c)),'quarters',[ci(right(a,s,s+n//4)-right(c,s,s+n//4)) for s in Q],'| both write: right',ci(both(a,c,R)),'fresh errors',ci(both(a,c,fe)),'last third fresh',ci(both(a,c,fe,2/3)))
