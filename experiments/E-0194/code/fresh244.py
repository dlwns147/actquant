"""fresh244.py (host, no GPU): step 244b, rule in log.md before this was run"""
import json,numpy as np
from scipy.stats import spearmanr
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_';A='AWGQPVDFCJKLSTUYZ';TE=248069;M={a:[] for a in A};n=0
for k in range(1,9):
    z=np.load(D+f'k{k}.jsonl.sx.npz');cut={}
    for l in open(D+f'k{k}.jsonl'):
        x=json.loads(l)
        if x['rid'].endswith('_234A#1'): cut[x['group']]=x['meta']['tab'][0][0]-len(x['prompt_ids'])
    for q,c in cut.items():
        n+=1
        for a in A:
            v=z[f'{q}_234{a}#1'][c:];p=np.exp(v[:,12]);u=p<.5;s=p>=.9;h=v[:,4]-v[:,3];M[a].append((-h[u].mean(),h[s].mean(),v[:,2].sum(),h.mean()))
L={};C={};W={}
for a in 'R'+A:
    t=[];c=[]
    for l in open(D+f'j{a}1.jsonl'): x=json.loads(l);g=x['gen'];o=TE in g;t.append((g.index(TE) if o else len(g))-2048);c.append(o)
    L[a]=np.mean(t);C[a]=100*np.mean(c)
print(n,'texts; nothing lowered: length %.0f, closed %.1f'%(L['R'],C['R']))
F={a:np.mean(M[a],0) for a in A}
for a in A: print(a,'drop at unsure %+.4f | rise at sure %+.4f | KL %.0f | mean entropy %+.4f || length %+.0f closed %.1f'%(*F[a],L[a]-L['R'],C[a]))
for nm,S in(('UNSEEN','JKLSTUYZ'),('all 17',A)):
    y=[-L[a] for a in S];c=[C[a] for a in S];print(nm,'Spearman with shorter length / closed: '+' ; '.join('%s %.3f / %.3f'%(w,spearmanr([s*F[a][j] for a in S],y)[0],spearmanr([s*F[a][j] for a in S],c)[0]) for w,j,s in(('drop',0,1),('minus rise at sure',1,-1),('minus KL',2,-1),('minus mean entropy',3,-1))))
