"""mk322b.py KEY MODEL (host): step 322 b (b), rank over single cuts. 40 state heads and 24 KV units, each alone at 2 bit from the prompt's end, all else exact, on the 8 texts of set A (T 3,072).
CHOICE  evenly over the rank of the forecast damage a token (sol322b.rates on set B only; KV at the text's mean number of blocks), so the sample stands for all units, not for the dear ones
RULE    (frozen, i19) rank correlation (Spearman) of forecast and measured KL a token, mean over the 8 texts, >= .60; told for state heads, KV units and all 64 together: state AND KV each have to hold it, since one queue orders them together
SPECS   rs322_KEY_{0..7}{a,b}: one text, 32 arms each beside its own exact row"""
import json,sys,numpy as np,sol322b as S
D=S.D;key,m=sys.argv[1:3];I=json.load(open(f'../info322_{key}.json'));s,k,_=S.rates([f'pr322b_{key}_{i}' for i in range(4)],I['B']);s,k=s.mean(0)[:,:,-1],k.mean(0)[:,:,:,-1]
pick=lambda x,n:[tuple(map(int,np.unravel_index(j,x.shape))) for j in np.argsort(x,axis=None)[np.linspace(0,x.size-1,n).round().astype(int)]]
A=[dict(name=f's|{l}|{h}',state=[[l,h,2]]) for l,h in pick(s,40)]+[dict(name=f'k|{a}|{r}|{h}',kv=[[a,r,h,2]]) for a,r,h in pick(k,24)];A=[A[i] for i in np.random.default_rng(1).permutation(64)]
X={r['rid']:r for i in range(4) for r in json.load(open(D+f'E-0191/specs/pr322_{key}_{i}.json'))['rows']}
for i,t in enumerate(I['A']):
    for j,p in enumerate('ab'):
        with open(D+f'E-0191/specs/rs322_{key}_{i}{p}.json','x') as f: json.dump(dict(model='/dev/shm/aqrl_hyb/'+m,T=3072,arms=[dict(name='exact')]+A[32*j:32*j+32],rows=[X[t]]),f)
print(len(A),'arms, 16 specs')
