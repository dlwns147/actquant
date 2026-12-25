"""score87x.py grade (container) | read (host): step 87's exact reader CORRECTED (exact state from token 1, partner p39): the 163 items where HX1017 (RSR) and DB7 (DBR), seed 1, were both forced; answers by each plan's own codec (d87_forced.json) and by one exact reader (t87x_*). grade = score85.py's reading of forced answers"""
import sys,os,json
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results'
if sys.argv[1]=='grade':
    s=open(os.path.dirname(os.path.abspath(__file__))+'/score87.py').read()
    s=s.replace("d87_*.json","t87x_*.json").replace("E-0194/b/{j}.jsonl","E-0191/out/f/{j}.jsonl").replace("arm='d87'","arm='t87x'").replace("rows_d87","rows_t87x").replace("pu_d87","pu_t87x").replace("d87_forced.json","t87x_forced.json").replace(".info.json","").replace("print('NOT IN:',j);continue","raise SystemExit('not in '+j)")
    exec(s)
import numpy as np
O=json.load(open(od+'/d87_forced.json'))['forced'];E=json.load(open(od+'/t87x_forced.json'));print(E['info']);E=E['forced'];rg=np.random.default_rng(0);I=sorted(E['DBR']);assert set(I)==set(E['RSR']) and len(I)==163
def c(d): d=np.array(d)/100;j=rg.integers(0,len(d),(10000,len(d)));return '%+d items [%.0f, %.0f]'%(d.sum(),*np.percentile(d[j].sum(1),(2.5,97.5)))
R={}
for t in('','math','zebra'):
    K=[k for k in I if k.startswith(t)];r=lambda X,n:sum(X[n][k]>0 for k in K);dO=[O['RSR'][k]-O['DBR'][k] for k in K];dE=[E['RSR'][k]-E['DBR'][k] for k in K];R[t]=dE;print(t or 'all',len(K),'own codec HX %d DB7 %d: %s | exact reader HX %d DB7 %d: %s | change %s'%(r(O,'RSR'),r(O,'DBR'),c(dO),r(E,'RSR'),r(E,'DBR'),c(dE),c(np.array(dE)-np.array(dO))))
d=np.array(R[''])/100;j=rg.integers(0,len(d),(10000,len(d)));lo=np.percentile(d[j].sum(1),2.5);n=d.sum();print('FROZEN','THE THINKING' if n>=9.5 and lo>0 else "THE ANSWER'S WRITES" if n<9.5 else 'OPEN')
