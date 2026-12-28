"""pool201.py: step 201's frozen six-cell reading. Mean over cells (caps .50, .60 x N4, N8, N16) of the paired X - O in right %; one item is resampled with all its caps and seeds together, inside its length class and task (partner p100)"""
import json,sys,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0);C=[(r,c) for r in('50','60') for c in 'abc'];miss=[r+c for r,c in C if not os.path.exists(D+c+r+'O.json')]
if miss: sys.exit(f'NOT COMPLETE: {miss}')
def cells(task=None):
    o={}
    for c in 'abc':
        M=[]
        for r in('50','60'):
            x,y=(json.load(open(D+c+r+a+'.json'))['rows'] for a in 'XO');assert set(x)==set(y);d={}
            for k in x: d.setdefault((x[k]['task'],k.split('#')[0]),[]).append(100*(x[k]['right']-y[k]['right']))
            M.append(d)
        K=sorted(M[0]);assert K==sorted(M[1]) and len(K)==200;o[c]=([k[0] for k in K],np.array([[np.mean(m[k]) for m in M] for k in K]))
    return o
Z=cells()
for t in(None,'math','zebra'):
    p=[];B=[]
    for c,(ta,v) in Z.items():
        G=[v[[i for i,q in enumerate(ta) if q==s]] for s in('math','zebra') if t in(None,s)];n=sum(map(len,G));p.append(sum(q.sum(0) for q in G)/n);B.append(sum(q[g.integers(len(q),size=(20000,len(q)))].sum(1) for q in G)/n)
    p,B=np.array(p),np.stack(B,1);f=lambda q:[round(float(v),1) for v in np.percentile(q,[2.5,97.5])]
    sd=B.std(0);q=[np.percentile((abs(B[:,:,r]-p[:,r])/sd[:,r]).max(1),95) for r in(0,1)]
    if t is None: print('simultaneous over the three lengths of a cap (max standardised departure):',{('50','60')[r]+c:[round(float(p[k,r]),1),round(float(p[k,r]-q[r]*sd[k,r]),1),round(float(p[k,r]+q[r]*sd[k,r]),1)] for r in(0,1) for k,c in enumerate(('N4','N8','N16'))})
    print(t or 'all','six cells',round(p.mean(),2),f(B.mean((1,2))),'| .50',round(p[:,0].mean(),2),f(B[:,:,0].mean(1)),'| .60',round(p[:,1].mean(),2),f(B[:,:,1].mean(1)),'| cells',p.round(1).tolist())
