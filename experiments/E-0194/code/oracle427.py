"""oracle427.py (host, small files; step 427, i48, Codex's test; FROZEN 01-02 08:0x before it was run): how much could a perfect choice, item by item, between saved orders of cuts win by the CONTENT of answers alone?
Qwen .50, 8K and 16K equal weight. Reference Og, then Ow (PM-KVQ's measured KV order in our queue); alternatives: the others of Og, Op (our head order), Ow, Oy (KV heads permuted). Rows matched by item and draw; kept only where seed, cap M and prompt length agree.
d(a,i,s) = [both finish] x ([a right] - [reference right]); mean over draws; U = 100 mean_i max(0, max_a d). HELD OUT: a chosen on one draw (ties to the reference), its d read on the other, both ways. 95 %, 10,000, items inside length.
READING (M = 3): upper end of U < 3 against BOTH references = this menu is closed as a lever of content; lower end of U >= 3 and held out above 0 with its interval = owed 25 (cuts from one lowered prefix); else OPEN. U by the same draws is too high by noise (a maximum), so a U under 3 is safe, a U over 3 is not. Beside, no verdict: the same without the both-finish condition (natural right). Expected before: under 3, since 95 to 100 % of finished texts are right.
Diagnostic with grades: no score learns from it. It bounds these four orders only, not every allocation."""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';A=('Og','Op','Ow','Oy');g=np.random.default_rng(427)
R={(c,a):json.load(open(B+f'side_q179{c}50{a}.json'))['rows'] for c in'uv' for a in A};v=[]
def D(c,ref,alts,both):
    I=sorted({k.split('#')[0] for k in R[c,ref]});X=np.zeros((len(I),len(alts),2));bad=0
    for n,i in enumerate(I):
        for j,a in enumerate(alts):
            for s in(0,1):
                p,q=R[c,ref][f'{i}#{s+1}'],R[c,a][f'{i}#{s+1}']
                if (p['seed'],p['M'],p['p'])!=(q['seed'],q['M'],q['p']): bad+=1;X[n,j,s]=np.nan;continue
                X[n,j,s]=(q['right']-p['right'])*(1 if not both else p['stopped'] and q['stopped'])
    if bad: print(c,ref,alts,'not matched',bad,'of',X.size)
    return np.nan_to_num(X)
def est(F):
    b=sum(f[g.integers(0,len(f),(10000,len(f)))].mean(1) for f in F)/2;return sum(f.mean() for f in F)/2,*np.percentile(b,(2.5,97.5))
U=lambda X:100*np.maximum(0,X.mean(2).max(1))
def H(X):
    o=0
    for s in(0,1): k=X[:,:,s].argmax(1);w=X[:,:,s].max(1)>0;o=o+50*np.where(w,X[np.arange(len(X)),k,1-s],0)
    return o
f=lambda t:'%+.2f [%.2f, %.2f]'%t
for ref in('Og','Ow'):
    al=[a for a in A if a!=ref]
    for both in(True,False):
        for S in([al]+[[a] for a in al] if both else [al]):
            X=[D(c,ref,S,both) for c in'uv'];u=est([U(x) for x in X]);h=est([H(x) for x in X]);print('reference',ref,'against',','.join(S),'| CONTENT' if both else '| natural right, beside','| U',f(u),'| held out',f(h),'| 8K, 16K U %.2f %.2f'%tuple(U(x).mean() for x in X))
            if both and S is al: v.append((u,h))
for c in'uv': print({'u':'8K','v':'16K'}[c],{a:'ended %.1f right %.1f'%tuple(100*np.mean([r[k] for r in R[c,a].values()]) for k in('stopped','right')) for a in A})
print('VERDICT','MENU CLOSED FOR CONTENT' if all(u[2]<3 for u,_ in v) else 'ROOM' if all(u[1]>=3 and h[1]>0 for u,h in v) else 'OPEN')
