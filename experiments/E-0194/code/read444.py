"""read444.py (host): frozen reading of mk444.py; side_ files of ga414.sh"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179u50';R={a:json.load(open(B+a+'.json'))['rows'] for a in('Og','Ov','Of','Oi','Cn','Cm','Kn','Km')}
J=sorted({i[:-2] for i in R['Og']});assert len(J)==200 and all({i[:-2] for i in R[a]}==set(J) and len(R[a])==400 for a in R),{a:len(R[a]) for a in R}
W=np.random.default_rng(0).multinomial(200,[1/200]*200,20000)/200;T=np.array([R['Og'][next(k for k in R['Og'] if k[:-2]==j)]['task']=='math' for j in J])
def A(P,k): return np.array([[float(R[a][f'{j}#{d}'][k]) for a in P for d in D[a]] for j in J])
D={a:sorted({i[-1] for i in R[a]}) for a in R};assert all(len(v)==2 for v in D.values()),D
G=dict(C=('Cn','Cm'),K=('Kn','Km'),W1=('Og','Ov'),W9=('Of','Oi'));r={g:A(p,'right') for g,p in G.items()};s={g:A(p,'stopped') for g,p in G.items()}
ci=lambda d:(100*d.mean(),*(100*np.percentile(W@d,(2.5,97.5))));f=lambda d:'%+.2f [%.2f, %.2f]'%ci(d)
def sub(d,m): w=W*m;w=w/w.sum(1,keepdims=True);return '%+.2f [%.2f, %.2f]'%(100*d[m].mean(),*(100*np.percentile(w@d,(2.5,97.5))))
for g in G: print(g,'right %.1f'%(100*r[g].mean()),'ended %.1f'%(100*s[g].mean()),'maths %.1f puzzles %.1f'%(100*r[g][T].mean(),100*r[g][~T].mean()),'draws',(100*r[g].mean(0)).round(1).tolist())
for a,b in(('C','K'),('C','W1'),('C','W9'),('K','W1'),('K','W9'),('W9','W1')):
    d=r[a].mean(1)-r[b].mean(1);q=(s[a]>0)&(s[b]>0);z=np.where(q,r[a]-r[b],0).sum(1);print(a,'-',b,'right',f(d),'| ended',f(s[a].mean(1)-s[b].mean(1)),'| maths',sub(d,T),'puzzles',sub(d,~T),'| right among draws both ended %+.2f of %d'%(100*z.sum()/max(1,q.sum()),q.sum()))
x,y=ci(r['C'].mean(1)-r['K'].mean(1)),ci(r['C'].mean(1)-r['W1'].mean(1));print('VERDICT','PASS' if x[0]>=3 and x[1]>0 and y[1]>-3 else 'DEAD' if x[2]<3 else 'OPEN')
