"""ana9t.py PATTERN: step 9 second form (E-0194/PATTERN.npz of tap194.py): against the measured singles, known arms, all 768 heads, native memory"""
import sys,re,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=D+'E-0191/out/coef/';R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/'
Z=[np.load(f) for f in sorted(glob.glob(D+f'E-0194/{sys.argv[1]}.npz'))];E=np.concatenate([z['E'] for z in Z],1).astype(float);H=np.concatenate([z['H'] for z in Z]);LN=list(Z[0]['laws']);w=np.exp(H-H.max());w/=w.sum();hw=lambda e:np.tensordot(w,e,1);e=hw(E[0]);print('files',len(Z),'texts',len(H),'laws',LN)
rk=lambda x:np.argsort(np.argsort(x)).astype(float);sp=lambda x,y:np.corrcoef(rk(np.ravel(x)),rk(np.ravel(y)))[0,1];M={}
for l in open(R+'E-0194/step6c_nolast.txt'):
    m=re.match(r'(\d+)\.(\d+) +log ratio ([-+.\d]+).*mean over texts ([-+.\d]+)',l)
    if m: M[int(m[1]),int(m[2])]=(float(m[3]),float(m[4]))
K=list(M);q=np.array([M[k] for k in K]);p=np.array([[e[k],E[0].mean(0)[k]] for k in K]);print('9a head: predicted / measured, hazard-weighted | mean over texts');[print(' ',K[i],f'{p[i,0]:+.3f} / {q[i,0]:+.3f} | {p[i,1]:+.3f} / {q[i,1]:+.3f}') for i in np.argsort(-q[:,0])]
for n,i in(('hazard-weighted',0),('mean over texts',1)): print(' ',n,'Spearman %.2f Pearson %.2f sum %.3f against %.3f first %s'%(sp(p[:,i],q[:,i]),np.corrcoef(p[:,i],q[:,i])[0,1],p[:,i].sum(),q[:,i].sum(),K[int(np.argmax(p[:,i]))]))
print('9b forgetting arms (law F in the heads whose a < -0.01): sum, hazard-weighted | mean over texts [text bootstrap]');j=np.random.default_rng(0).integers(0,len(H),(2000,len(H)))
for n in 'L22 LUa LHa LDf LDa LDo LDp LHf L3 LP0 LP1 S77 T1 T21'.split(): s=np.load(C+n+'_lin.npz')['a']<-.01;x=(E[0]*s).sum((1,2));print(f'  {n:4} heads {s.sum():3} {w@x:+.2f} | {x.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(x[j].mean(1),[2.5,97.5])))
print('plans, full mean law: '+' '.join(f'{n} {w@E[i].sum((1,2)):+.2f} | {E[i].sum((1,2)).mean():+.2f};' for i,n in enumerate(LN)))
u=np.load(R+'E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);mem=1/np.clip(-u[...,0,1]/u[...,0,0],1e-4,None);em=E[0].mean(0)
for nm,x in(('hazard-weighted',e),('mean over texts',em)):
    o=np.argsort(-x.ravel());print('9c',nm,'positive heads',int((x>0).sum()),'rank of (17,28)',int(np.where(o==17*32+28)[0][0])+1,'sum + %.2f - %.2f'%(x[x>0].sum(),x[x<0].sum()),'Spearman with memory: signed %.2f size %.2f'%(sp(x,mem),sp(abs(x),mem)))
    for s,O in(('  up',o[:14]),('  down',o[::-1][:14])): print(s,[(int(i//32),int(i%32),round(float(x.ravel()[i]),2),int(mem.ravel()[i])) for i in O])
r=np.random.default_rng(0);h=len(H)//2;pp=[r.permutation(len(H)) for _ in range(20)];print('split-half Spearman over 768 heads',np.mean([sp(E[0][i[:h]].mean(0),E[0][i[h:]].mean(0)) for i in pp]).round(2))
