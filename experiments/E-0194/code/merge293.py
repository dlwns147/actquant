"""merge293.py PART.npz... (host): parts of price293.py -> ../prices293.npz (texts in order) + the two halves of the texts (../prices293_a.npz, _b.npz); prints how far a price repeats between the halves (rank correlation over units with a price, all widths) and the share of bytes freed alike by queues built on either half"""
import sys,numpy as np
P=sorted((np.load(f) for f in sys.argv[1:]),key=lambda z:str(z['rids'][0]));sys.argv=sys.argv[:1];K=[k for k in P[0].files if k[:3] in('st_','kv_') and k!='kv_to' or k in('kl','N')];o={k:np.concatenate([z[k] for z in P]) for k in K};r=np.concatenate([z['rids'] for z in P]);assert len(set(r.tolist()))==len(r)
for z in P: assert (z['plan']==P[0]['plan']).all() and str(z['spec'])==str(P[0]['spec']) and (z['s']==P[0]['s']).all()
fix={k:P[0][k] for k in P[0].files if k not in K and k not in('rids','groups','plen')};g=np.concatenate([z['groups'] for z in P]);u=sorted(set(g.tolist()));half=np.array([u.index(x)%2 for x in g.tolist()])
for n,m in(('',half>=0),('_a',half==0),('_b',half==1)): np.savez(f'../prices293{n}.npz',**{k:v[m] for k,v in o.items()},rids=r[m],groups=g[m],**fix)
print('texts',len(r),'groups',len(u),'halves',(half==0).sum(),(half==1).sum(),'KL of the plan a window, by s',np.nanmean(o['kl'],0).round(2))
rk=lambda x:np.argsort(np.argsort(x)).astype(float);rho=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1];import mk293 as M
A,B_=(M.load(f'../prices293_{h}.npz') for h in 'ab')
for q in('st','kv'):
    for i,nm in((0,'signed first order S1'),(1,'second order max(I, S2)/2'),(2,'sum')):
        a,b=((x[q][0]+x[q][1]) if i==2 else x[q][i] for x in(A,B_));f=np.isfinite(a);print(q,nm,'halves',[f'{w}: {rho(a[:,j][f[:,j]],b[:,j][f[:,j]]):.2f}' for j,w in enumerate((2,3,4,6,8) if q=='st' else(3,2)) if f[:,j].sum()>5],'sum over units',[f'{np.nansum(y[:,j])*2048:+.2f}' for y in(a,b) for j in range(a.shape[1]) if np.isfinite(y[:,j]).any()])
T={}
for h,x in(('a',A),('b',B_)): T['G'+h]=(x['st'][0]+x['st'][1],x['kv'][0]+x['kv'][1]);T['D'+h]=(x['st'][1],x['kv'][1])
T['X']=M.xprices();o,n0=M.tables(300,0,T);n1=M.Z.at(M.CL,M.R_,300,.75)[0];F={}
for a,(E,e) in o.items():
    d={}
    for n,q,i,w in E:
        if 300+n0<n<=300+n1: d[q,int(i)]=int(w)
    F[a]={u:(M.B[M.W.index(int(M.PS[u[1]]))]-M.B[M.W.index(w)] if u[0]=='s' else 4096.*(M.PK[u[1]]-w)*(300+n1)//128) for u,w in d.items()}
sh=lambda x,y:sum(min(v,F[y].get(u,0)) for u,v in F[x].items())/max(1,sum(F[x].values()))
for x,y in(('Ga','Gb'),('Da','Db'),('Ga','X'),('Gb','X'),('Da','X'),('Db','X')): print(x,y,'freed alike',round(sh(x,y),3),round(sh(y,x),3))
