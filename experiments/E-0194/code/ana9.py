"""ana9.py NAMES: step 9a-9c from E-0194/g9_*.npz: gradient of H = log summed p(</think>) against the measured single effects (step6c.txt), sums over known arms, rank of (17,28) among 768, against native memory"""
import sys,re,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';D=D if __import__('os').path.isdir(D) else '/SSD/actquant_rloop/';R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/';C=D+'E-0191/out/coef/'
F=[f for n in sys.argv[1:] for f in sorted(glob.glob(D+f'E-0194/{n}.npz'))];Z=[np.load(f) for f in F];G=np.concatenate([z['G'] for z in Z])[:,0].astype(float);H=np.concatenate([z['H'] for z in Z]);print(len(F),'files, texts',len(H),'reference law sum a',float(Z[0]['ref'][0].sum()))
w=np.exp(H-H.max());w/=w.sum();g=np.tensordot(w,G,1);gm=G.mean(0);co=lambda n:np.stack([np.load(C+n+'_lin.npz')[x] for x in 'abc']).astype(float)
rk=lambda x:np.argsort(np.argsort(x)).astype(float);sp=lambda x,y:np.corrcoef(rk(np.asarray(x)),rk(np.asarray(y)))[0,1]
M={};T={}
for l in open(R+'E-0194/step6c_nolast.txt'):
    m=re.match(r'(\d+)\.(\d+) +log ratio ([-+.\d]+).*mean over texts ([-+.\d]+)',l)
    if m: M[int(m[1]),int(m[2])]=(float(m[3]),float(m[4]))
K=list(M);a=co('L22')[0];p=np.array([[a[k]*g[0][k],a[k]*gm[0][k]] for k in K]);q=np.array([M[k] for k in K]);print('9a head: predicted / measured (hazard-weighted) | mean over texts')
for i in np.argsort(-q[:,0]): print(' ',K[i],f'{p[i,0]:+.3f} / {q[i,0]:+.3f} | {p[i,1]:+.3f} / {q[i,1]:+.3f}')
for n,i in(('hazard-weighted',0),('mean over texts',1)): print(n,'Spearman %.2f Pearson %.2f, sum %.3f against %.3f, first %s'%(sp(p[:,i],q[:,i]),np.corrcoef(p[:,i],q[:,i])[0,1],p[:,i].sum(),q[:,i].sum(),K[int(np.argmax(p[:,i]))]))
print('9b arm: sum a.g | b.g | c.g (hazard-weighted; mean over texts of a.g)')
for n in 'L22 LUa LHa LDf LDa LDo LDp LHf L3 LP0 LP1 S77 T1 T21 HX1017 HG7 DB7 W5S'.split():
    y=co(n);print(f'  {n:7}'+' '.join(f'{(y[i]*g[i]).sum():+.2f}' for i in range(3)),f'({(y[0]*gm[0]).sum():+.2f})')
u=np.load(R+'E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=1/np.clip(-u[...,0,1]/u[...,0,0],1e-4,None);e=-.05*g[0];o=np.argsort(-e.ravel());print('9c a loss of 5 % per write: heads with a positive effect',int((e>0).sum()),'of 768; rank of (17,28)',int(np.where(o==17*32+28)[0][0])+1,'| sum of positive',e[e>0].sum().round(2),'negative',e[e<0].sum().round(2),'| Spearman with native memory: signed %.2f, size %.2f'%(sp(e.ravel(),mem.ravel()),sp(abs(e).ravel(),mem.ravel())))
hx,db=(co(n)[0]<-.01 for n in('HX1017','DB7'));tag=lambda l,h:('HX' if hx[l,h] else '')+('DB' if db[l,h] else '')
for s,O in(('most positive',o[:20]),('most negative',o[::-1][:20])): print(s,[(int(i//32),int(i%32),round(float(e.ravel()[i]),2),int(mem.ravel()[i]),tag(i//32,i%32)) for i in O])
for nm,k in(('b (writes weakened 60 %)',1),('c',2)): f=(-.6*g[k]).ravel();o2=np.argsort(f);print(nm,'sum',f.sum().round(2),'most negative',[(int(i//32),int(i%32),round(float(f[i]),2)) for i in o2[:8]],'most positive',[(int(i//32),int(i%32),round(float(f[i]),2)) for i in o2[::-1][:8]])
r=np.random.default_rng(0);h=len(H)//2;pp=[r.permutation(len(H)) for _ in range(20)];print('split-half Spearman of the 768 signed effects',np.mean([sp(np.tensordot(w[i[:h]],G[i[:h],0],1).ravel(),np.tensordot(w[i[h:]],G[i[h:],0],1).ravel()) for i in pp]).round(2),'plain mean',np.mean([sp(G[i[:h],0].mean(0).ravel(),G[i[h:],0].mean(0).ravel()) for i in pp]).round(2))
