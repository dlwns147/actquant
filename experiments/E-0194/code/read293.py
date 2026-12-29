"""read293.py (host): STEP 293. Summed KL from a_mid to X's three-quarter point (primary), then to the common end; ratio to X by text, bootstrap over 40 texts. FROZEN (log 12-30 06:00): GO = G or D at least 3 % below X with the interval below 1; DEAD = the interval's lower end above .97 for both G and D (or 90 % of the bytes in the same units, printed by mk293.py)"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';I={}
for q in 'ng':
    if os.path.exists(f'../info293{q}.json'): I.update(json.load(open(f'../info293{q}.json')))

V={}
for k in [a+str(b) for a in 'ng' for b in range(1,9)]:
    f=D+f'{k}.jsonl.sx.npz'
    if not os.path.exists(f): print('missing',k);continue
    z=np.load(f)
    for n in z.files:
        if '_293' in n: q,a=n[:-2].split('_293');V.setdefault(a,{})[q]=z[n][:,2].astype(float)
g=np.random.default_rng(0);v={}
def ci(x): b=x[g.integers(0,len(x),(20000,len(x)))];return x.sum(0),np.quantile(b.sum(1)[:,1]/b.sum(1)[:,0],(.025,.975))
for nm in('to three quarters','to the common end','the last part alone'):
    print('==',nm)
    for a in 'GDFWN':
        if a not in V: continue
        R=[]
        for q in sorted(V['X']):
            e,n0,n1=I[f'{q}_293X#1'];c=min(e,I[f'{q}_293{a}#1'][0]);lo,hi=((n0,min(n1,c)),(n0,c),(n1,c))[('to three quarters','to the common end','the last part alone').index(nm)]
            if hi-lo>=128: R.append((V['X'][q][lo:hi].sum(),V[a][q][lo:hi].sum()))
        R=np.array(R);s,(l,h)=ci(R);r=s[1]/s[0];v[nm,a]=(r,l,h);print(f'{a} / X = {r:.3f} [{l:.3f}, {h:.3f}] ({len(R)} texts, lower in {(R[:,1]<R[:,0]).sum()}); nats a text {R[:,0].mean():.2f} -> {R[:,1].mean():.2f}')
p=[v['to three quarters',a] for a in 'GD' if ('to three quarters',a) in v];p and print('FROZEN RULE:','GO' if any(r<=.97 and h<1 for r,l,h in p) else 'DEAD' if all(l>.97 for r,l,h in p) else 'BETWEEN: the 3 % is neither shown nor excluded')
