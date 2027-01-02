"""kinds443.py (host; Claude's step 0 of round i61, files only): step 443's slips a 100 lines both arms wrote, by kind: stale = an older value of the same counter (account C), other = the value of another counter, else, op, sum; and recall slips by lag. No verdict frozen on it: it can only speak against C (stale level in Ch and Cc)"""
import io,contextlib,os
b=io.StringIO()
with contextlib.redirect_stdout(b): exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'read443p.py')).read().replace('__file__',repr(__file__)))
N=('stale','other','else','op','sum')
def k(y): return np.stack([y[:,:,0]==1,y[:,:,0]==2,y[:,:,0]==3,y[:,:,1]>0,y[:,:,2]>0],-1)
for a,z in(('Ch','Cc'),('Ch','Og'),('Cc','Og'),('Of','Og'),('Gs','Gp')):
    g=(Y[a][:,:,3]==0)&(Y[z][:,:,3]==0);d=100*((k(Y[a]).astype(float)-k(Y[z]))*g[...,None]).sum(1)/g.sum(1)[:,None]
    print(a,'-',z,'both wrote',int(g.sum()),{n_:f(d[:,i]) for i,n_ in enumerate(N)})
for a in('Og','Of','Ch','Cc'): g=Y[a][:,:,3]==0;print(a,'a 100 written lines',dict(zip(N,(100*(k(Y[a])*g[...,None]).sum((0,1))/g.sum()).round(2).tolist())),'by lag 1-4 5-16 17-64 65+',[round(100*float(((Y[a][:,:,0]>0)&g&(Y[a][:,:,5]>=l)&(Y[a][:,:,5]<=h)).sum()/max(1,(g&(Y[a][:,:,5]>=l)&(Y[a][:,:,5]<=h)).sum())),2) for l,h in((1,4),(5,16),(17,64),(65,999))])
