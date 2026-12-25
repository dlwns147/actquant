"""post103h.py: post hoc on step 103: H = sum over units of (signed sum over ALL writes of that unit)^2, additive over units, beside I (square per write) and S (signed over units too). Two label draws; paired bootstrap over the 32 texts. host"""
import os,sys,numpy as np
C=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,C);s=open(C+'/read103.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
r("('G','I','S1')","('S1','I','S1')");r("x=x.sum(-1) if m<2 else x;v=x.sum((2,3))","x=x**2 if m==0 else x.sum(-1) if m==1 else x;v=x.sum((2,3))");r("y.sum((-1,-2)) if m<2 else y.sum(-1)","(y**2).sum(-1) if m==0 else y.sum((-1,-2)) if m==1 else y.sum(-1)")
ns={'__name__':'m','__file__':C+'/read103.py'};exec(compile(s,'h','exec'),ns);R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
rho=ns['rho'];W0=[]
for sd in((0,),(1,),(0,1)):
    z,miss=ns['load'](R,sd);assert not miss,miss
    D=z['D'][...,0];X=z['X'];fs,fk=z['fs'],z['fk'];n,T,k=D.shape;g=np.random.default_rng(0);i,j=np.triu_indices(n,1);f=np.abs(fs[i]-fs[j])>.01*(24*32*32768-np.minimum(fs[i],fs[j]));ex=(fk[i,0]-fk[j,0])*np.where(f,fs[i]-fs[j],0)<0
    def ev(w): d=(D*w[None,:,None]).sum(1);p=(X*w[None,None,:,None]).sum(2);return np.array([[np.mean([rho(a[:,q],d[:,q]) for q in range(k)]),((a[i[ex]]-a[j[ex]])*(d[i[ex]]-d[j[ex]])>0).mean()] for a in p])
    e=ev(np.full(T,1/T));b=np.array([ev(np.bincount(g.integers(0,T,T),minlength=T)/T) for _ in range(2000)]);ci=lambda x:'%.2f [%.2f, %.2f]'%(x[0],*np.percentile(x[1],(2.5,97.5)))
    print('draws',sd)
    for m,nm in enumerate('HIS'): print('  ',nm,'Spearman',ci((e[m,0],b[:,m,0])),'| exchange pairs',ci((e[m,1],b[:,m,1])))
    print('   H - I',ci((e[0,0]-e[1,0],b[:,0,0]-b[:,1,0])),ci((e[0,1]-e[1,1],b[:,0,1]-b[:,1,1])),'  S - H',ci((e[2,0]-e[0,0],b[:,2,0]-b[:,0,0])),ci((e[2,1]-e[0,1],b[:,2,1]-b[:,0,1])))
    if len(sd)==2:
        m=(X.mean(2)*1).mean(-1);d=D.mean((1,2));print('   price / damage, mean over s:');[print('    ',f'{p:7s}{q:6s}',' '.join('%s %.2f'%(nm,m[a,u]/d[u]) for a,nm in enumerate('HIS'))) for u,(p,q) in enumerate(z['pl'])]
