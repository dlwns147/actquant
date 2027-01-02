"""extra443.py (host): post hoc beside read443.txt, described as such. Ch - Cc in lines both wrote, halves of the texts, quarters; mean first line from which nothing is written to the end"""
import os,sys,io,contextlib
b=io.StringIO()
with contextlib.redirect_stdout(b): exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'read443p.py')).read().replace('__file__',repr(__file__)))
A='Og Of Gs Gr Ch Cc Gp'.split()
print('Ch - Cc both wrote',f(both('Ch','Cc')),'| Cc - Of',f(m('Cc')-m('Of')),'| Gs - Gp both wrote',f(both('Gs','Gp')))
d=m('Ch')-m('Cc');print('Ch - Cc, texts 0-49 / 50-99 %.2f %.2f; texts Ch better %d, worse %d'%(d[:50].mean(),d[50:].mean(),(d>0).sum(),(d<0).sum()))
for a in A:
    w=Y[a][:,:,3]==0;L=w.shape[1];last=[(np.nonzero(x)[0][-1]+1 if x.any() else 0) for x in w];r=Y[a][:,:,4]>0
    print(a,'lines written to the last: mean %.0f of %d; texts that stop before the end %d'%(np.mean(last),L,sum(l<L for l in last)),'| right by eighth',(100*r.reshape(n,8,-1).mean((0,2))).round(1).tolist())
q=lambda a:100*(Y[a][:,:,4]>0).reshape(n,4,-1).mean(2)
for a,b_ in(('Ch','Cc'),('Cc','Og'),('Gp','Gs'),('Of','Og')): print(a,'-',b_,'by quarter',[f(q(a)[:,k]-q(b_)[:,k]) for k in range(4)])
