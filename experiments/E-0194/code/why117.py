"""why117.py (host), post hoc after step 117: which accuracy-free number on file marks the 55 heads? AUC of Q55 against (a) all other heads, (b) the 57 control heads: price of holding the head at I7's width, for each price; plus S1 cancellation and per-text concentration"""
import io,contextlib,os,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'read116.py')).read())
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';z=np.load(D+'E-0194/q117.npz');q,c57=z['q55'].ravel(),z['q57'].ravel();o=np.load(D+'E-0128/p52/calib152.npz');col={int(w):i for i,w in enumerate(o['widths'])};E8=o['cost'][:,[col[w] for w in(2,3,4,6,8)]].astype(float)
auc=lambda x,p,n:(lambda a,b:((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean()))(x[p],x[n]);i7=IX['I7'];at=lambda c:c[a,i7]
P={'Eq8 (published, old run)':E8}
for k in'GI': P['p103 '+k]=np.nanmean(np.stack([np.concatenate([y['st_'+k] for y in x]) for x in B]).sum(-1),(0,1,2)).reshape(768,5)
S3=np.stack([np.concatenate([y['st_S1'] for y in x]) for x in B]).reshape(-1,768,5);S3=S3[~np.isnan(S3[:,0,0])];P['p103 S1^2 mean']=(S3**2).mean(0);P['p103 S1^2 max text']=(S3**2).max(0)
G=np.stack([np.stack([S[w][r][...,0] for r in R]) for w in('r1','r2')]).reshape(-1,768,5);P['odds S1^2 mean']=(G**2).mean(0);P['odds S1^2 max text']=(G**2).max(0);P['odds I']=np.stack([I[r].sum(-1) for r in R]).mean(0);M_=np.stack([S['m'][r][...,0] for r in R]);P['odds signed drop']=-M_.mean(0)
for k,v in P.items():
    x=at(v);r=v[a,1]/np.maximum(v[a,3],1e-30);ex=x-v[a,IX['HX1017']];print(f'{k:26s} AUC at I7 width: against all {auc(x,q,~q):.2f}, against the 57 {auc(x,q,c57):.2f} | what I7 saves by them: extra price over HX1017 width in Q55 {ex[q].sum():.4g}, in Q57 {ex[c57].sum():.4g}, plan I7 total {x.sum():.4g} | price 3 bit / 6 bit, median Q55 {np.median(r[q]):.1f} Q57 {np.median(r[c57]):.1f} all {np.median(r):.1f}')
