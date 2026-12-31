"""pool343.py (host): p173 point 1. Prize of all cuts (uncut fill - G) on the TWO counter sets on file, lines both wrote within G's reach (10,881 tokens): 305b (ZL - GL) and 318 (C8 - G); post hoc, pooled by text (200)"""
import json,numpy as np,tokenizers,mk305 as S5,mk318c as S8,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');rng=np.random.default_rng(0);O=[];P=[]
def load(f,S):
    o={int(r['group'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==100;return np.stack([G.one(*S.gen(i),T.decode(o[i]['gen'][:10881])) for i in range(100)])
for n,S,u,g in(('305b',S5,'q179t69ZL','q179t69GL'),('318',S8,'q179ku8G','q179kd1G')):
    A,B=load(u,S),load(g,S);l=lambda Y,i:max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1;e=[min(l(A,i),l(B,i)) for i in range(100)]
    d=np.array([[100*((A[i,:k,4]>0).mean()-(B[i,:k,4]>0).mean()),100*((B[i,:k,:4]>0).any(-1).mean()-(A[i,:k,:4]>0).any(-1).mean())] if k else [0,0] for i,k in enumerate(e)]);O.append(d);print(n,'lines',sum(e))
W=[rng.multinomial(100,[.01]*100,20000)/100 for _ in O]
for j,m in enumerate(('right lines, uncut - G','fresh errors, G - uncut')):
    b=[w@d[:,j] for w,d in zip(W,O)]
    for n,x,d in(('305b',b[0],O[0][:,j].mean()),('318',b[1],O[1][:,j].mean()),('pooled',(b[0]+b[1])/2,(O[0][:,j].mean()+O[1][:,j].mean())/2),('305b - 318',b[0]-b[1],O[0][:,j].mean()-O[1][:,j].mean())): print(m,n,'%+.2f [%.2f, %.2f]'%(d,*np.percentile(x,[2.5,97.5])))
