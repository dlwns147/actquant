"""grade305.py (host): step 305 b, the frozen rules of mk305.py; read only when U, ZL, XM and GL hold all 100 texts"""
import json,numpy as np,tokenizers,mk305 as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,4000)
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/NI,2.5):.1f}, {np.percentile(W@d/NI,97.5):.1f}]'
A={}
for a in('UL','ZL','XM','GL'):
    o={}
    for l in open(G.D+('E-0194/b/ref305_U.jsonl' if a=='UL' else f'E-0194/b/q179t69{a}.jsonl')): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    assert len(o)==NI,(a,len(o));Y=np.stack([o[i][0] for i in range(NI)]);assert Y.shape[1]==n,Y.shape
    A[a]=Y,np.array([o[i][1] for i in range(NI)]),np.array([o[i][2] for i in range(NI)]),np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)])
right=lambda a,s=0,e=n:100*(A[a][0][:,s:e,4]>0).mean(1);fe=lambda Y:(Y[...,:4]>0).any(-1);Q=range(0,n,n//4)
for a,(Y,st,L,E) in A.items(): print(a,'right %.1f'%right(a).mean(),'quarters',[round(right(a,s,s+n//4).mean(),1) for s in Q],'ends %d %% tokens %d last line %d'%(100*st.mean(),L.mean(),E.mean()),'fresh a 100 lines up to it',{k:round(100*np.mean([(Y[i,:E[i],z]>0).mean() if E[i] else 0 for i in range(NI)]),2) for z,k in enumerate(('recall','op','sum','missing'))})
def both(a,b,f,part=0.):
    e=np.minimum(A[a][3],A[b][3]);g=lambda x,i:100*f(A[x][0][i,int(part*e[i]):e[i]]).mean() if e[i] else 0.;return np.array([g(a,i)-g(b,i) for i in range(NI)])
R=lambda Y:Y[...,4]>0
import brk304 as B
BR={a:B.breaks('ref305_U' if a=='UL' else 'q179t69'+a) for a in A};b=lambda d:(d.mean(),np.percentile(W@d/NI,2.5))
u=right('UL')-right('XM');use=100*A['UL'][1].mean()>=90 and u.mean()>=5;print('SETTING usable:',use,'ends',100*A['UL'][1].mean(),'UL - XM',ci(u))
d=right('GL')-right('XM');print('GAIN GL - XM',ci(d),'passes:',b(d)[0]>=3 and b(d)[1]>0,'(beside only)' if not use else '');print('CAUSE texts that leave the form',BR,'holds:',max(BR['ZL'],BR['UL'])<=15 and BR['XM']>=50)
for a,c in(('GL','XM'),('UL','XM'),('ZL','XM'),('UL','ZL'),('ZL','GL')): print(a,'-',c,'all lines',ci(right(a)-right(c)),'quarters',[ci(right(a,s,s+n//4)-right(c,s,s+n//4)) for s in Q],'| both write: right',ci(both(a,c,R)),'fresh errors',ci(both(a,c,fe)),'last third fresh',ci(both(a,c,fe,2/3)))
