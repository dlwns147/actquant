"""grade304.py (host): step 304, the frozen rules of mk304.py; read only when XZ, XL and FL hold all 100 texts"""
import json,numpy as np,tokenizers,mk304 as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,4000)
ci=lambda d:f'{d.mean():+.1f} [{np.percentile(W@d/NI,2.5):.1f}, {np.percentile(W@d/NI,97.5):.1f}]'
A={}
for a in('XZ','XL','FL'):
    o={}
    for l in open(G.D+f'E-0194/b/q179t69{a}.jsonl'): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(G.one(*I[i],T.decode(r['gen'])),bool(r.get('stopped')),len(r['gen']))
    assert len(o)==NI,(a,len(o));Y=np.stack([o[i][0] for i in range(NI)]);assert Y.shape[1]==n,Y.shape
    A[a]=Y,np.array([o[i][1] for i in range(NI)]),np.array([o[i][2] for i in range(NI)]),np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)])
right=lambda a,s=0,e=n:100*(A[a][0][:,s:e,4]>0).mean(1);fe=lambda Y:(Y[...,:4]>0).any(-1);Q=range(0,n,n//4)
for a,(Y,st,L,E) in A.items(): print(a,'right %.1f'%right(a).mean(),'quarters',[round(right(a,s,s+n//4).mean(),1) for s in Q],'ends %d %% tokens %d last line %d'%(100*st.mean(),L.mean(),E.mean()),'fresh a 100 lines up to it',{k:round(100*np.mean([(Y[i,:E[i],z]>0).mean() if E[i] else 0 for i in range(NI)]),2) for z,k in enumerate(('recall','op','sum','missing'))})
def both(a,b,f,part=0.):
    e=np.minimum(A[a][3],A[b][3]);g=lambda x,i:100*f(A[x][0][i,int(part*e[i]):e[i]]).mean() if e[i] else 0.;return np.array([g(a,i)-g(b,i) for i in range(NI)])
R=lambda Y:Y[...,4]>0
print('GATE XZ ends >= 90, right >= 55:',100*A['XZ'][1].mean()>=90 and right('XZ').mean()>=55)
d=both('XZ','XL',R);print('ROOM XZ - XL over lines both write',ci(d),'| >= 8 shows, 4 to 8 weak, < 4 ceiling')
d=right('FL')-right('XL');print('FILL FL - XL of all lines',ci(d),'| gain:',d.mean()>=3 and np.percentile(W@d/NI,2.5)>0)
for a,b in(('FL','XL'),('XZ','XL')): print(a,'-',b,'all lines',ci(right(a)-right(b)),'quarters',[ci(right(a,s,s+n//4)-right(b,s,s+n//4)) for s in Q],'| both write: right',ci(both(a,b,R)),'fresh errors',ci(both(a,b,fe)),'last third fresh',ci(both(a,b,fe,2/3)))
