"""read318n.py (host; owed 17), written 12-31 01:0x before any output of fN, interval put right after p161 (12-31 02:2x, own reading not yet made; p161 told of 30 texts): rule in mk318n.py's docstring. Q comes from q179c50V_fQ1..8 (step 317 e), N, G, R from q179c50V_fN1..8, same texts and engine. GATE: G's KL in both runs must agree within 1 % in total and every text within 5 %, else the two runs are not compared"""
import numpy as np,pairsx as P
e='.jsonl.sxe.npz';A,ra=P.load('q179c50V_fQ','../info317e.json','_300g',ext=e);B,rb=P.load('q179c50V_fN','../info318n.json','_300g',ext=e);assert ra==rb and len(ra)==40,(len(ra),len(rb))
for c in('N4_50','N8_50'):
    g='G'+c;s=np.array([[M[g][q][0][M[g][q][1]:M[g][q][2]].sum() for M in(A,B)] for q in sorted(A[g])]);d=abs(s[:,1]/s[:,0]-1);t=s[:,1].sum()/s[:,0].sum();print(c,'G again / G %.4f, largest text %.3f'%(t,d.max()));l=np.log(s[:,1]/s[:,0]);w=np.random.default_rng(1).integers(0,40,(20000,40));z=s[w].sum(1);print('   total %s, per text %s; repeat noise a text: mean log %+.3f, sd %.3f; total ratio 95 %% [%.3f, %.3f]'%('PASS' if abs(t-1)<=.01 else 'FAIL','PASS' if d.max()<=.05 else 'FAIL (gate not met: read below only as a comparison across runs)',l.mean(),l.std(ddof=1),*np.quantile(z[:,1]/z[:,0],[.025,.975])))
    B['Q'+c]=A['Q'+c]
def upto(u,v,c,part):
    """p161: the frozen interval is G's first cut to G's END (mk318n.py); 'added' = from there to the shorter of u and v"""
    x=[]
    for q in sorted(B['G'+c]):
        _,t,e=B['G'+c][q];r=rb[q];e=min(e,r);f=min(B[u+c][q][2],B[v+c][q][2],r);a,b=(t,e) if part=='G' else (e,max(e,f)) if part=='added' else (t,f);x.append([B[u+c][q][0][a:b].sum(),B[v+c][q][0][a:b].sum()])
    x=np.array(x);w=np.random.default_rng(0).integers(0,len(x),(20000,len(x)));z=x[w].sum(1);y=z[:,0]/np.maximum(z[:,1],1e-9);return x[:,0].sum()/x[:,1].sum(),*np.quantile(y,[.025,.975]),len(x)
CC=('N4_50','N8_50');T={k:[upto('N','Q',c,k) for c in CC] for k in('G','added','whole')};T['N / G, to G']=[upto('N','G',c,'G') for c in CC]
for k,x in T.items(): print(k if '/' in k else 'N / Q '+dict(G="to G's end (FROZEN)",added='added span only',whole='whole common reach')[k],*('%.3f [%.3f, %.3f] texts %d'%y for y in x))
r=T['G'];print('FROZEN RULE:','TAKE THE LAW' if all(x[0]<=1.02 and x[2]<=1.05 for x in r) else 'HEAD PRICES STAY' if any(x[1]>1.02 for x in r) else 'OPEN')
a=T['added'];print('ADDED SPAN (p161, beside):','as good' if all(x[2]<=1.05 for x in a) else 'NOT shown as good: direct prices stay for the extension')
