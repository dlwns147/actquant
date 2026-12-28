"""hinge232.py (host): step 229's given texts at the HINGE = tokens from the last word of the "reasoning" string to '"solution"' (the comma whose loss makes W's right grids unparsable; key231b). Loss and entropy a cut adds there, against nothing lowered"""
import numpy as np,json
t=open('read229.py').read();exec(t.split("rg=np.random")[0]);Z={};ex=[]
for k in K:
    g=R['R'][k]['gen'];c=g.index(TE);ids=g[c+1:];s=T.decode(ids,skip_special_tokens=False);j=s.find('"solution"')
    if j<0: continue
    off=[0]+[len(T.decode(ids[:i+1],skip_special_tokens=False)) for i in range(len(ids))];b=next(i for i in range(len(ids)) if off[i+1]>j);a=b
    while a>0 and '"' not in T.decode(ids[a-1:b],skip_special_tokens=False): a-=1
    a-=1;Z[k]=(c+1+a,c+1+b+1)      # from the token that holds the closing quote to the one that opens "solution
    if len(ex)<4: ex.append([T.id_to_token(q) for q in ids[a:b+1]])
print(len(Z),ex);rg=np.random.default_rng(232)
for a in A:
    L=[];H=[];P=[]
    for k,(i,j) in Z.items():
        u=S['R'][k][i-1:j-1];v=S[a][k][i-1:j-1];L.append((u[:,0]-v[:,0]).sum());H.append((v[:,3]-u[:,3]).max());P.append(v[:,0].sum())
    L,P=np.array(L),np.array(P);b=L[rg.integers(0,len(L),(4000,len(L)))].mean(1);print(a,'chance of the whole hinge as given: mean %.3f, below .5 in %d'%(np.exp(P).mean(),(P<np.log(.5)).sum()),'| loss a text %.4f [%.4f, %.4f] nats, largest %.2f'%(L.mean(),*np.percentile(b,[2.5,97.5]),L.max()),'| largest entropy rise, mean %.4f'%np.mean(H))
