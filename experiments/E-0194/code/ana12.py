"""ana12.py ARM...: step 12, second form. h = sum of the sampler's own p(close) over the thinking, own close included. Cells h(text writer, reader); calibration: writer read by itself against the observed share closed; STATE and TEXT parts add to the gain"""
import sys,json,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
def ld(p):
    o={}
    for f in sorted(glob.glob(D+f'E-0194/{p}_[01].npz')):
        z=np.load(f);e=np.cumsum(z['n']);[o.__setitem__(str(r).split('_')[0],[z['pf'][a,i:j].astype(float).sum() for a in(0,1)]) for r,i,j in zip(z['rid'],e-z['n'],e)]
    return o
obs={}
for n in('L22','S77'): obs[n]={x['meta']['src']:x['meta']['closed'] for x in json.load(open(D+f'E-0191/specs/x_{n}.json'))['rows']}
for A in sys.argv[1:]:
    X,Y=ld('p12b_EX'+A),ld('p12b_'+A);K=sorted(set(X)&set(Y));print(A,'prompts',len(K));ee,ea=np.array([X[k] for k in K]).T;ae,aa=np.array([Y[k] for k in K]).T;c=np.array([obs[A][k] for k in K],float);j=np.random.default_rng(0).integers(0,len(K),(4000,len(K)));b=lambda v:'%.1f [%.1f, %.1f]'%(100*v.mean(),*np.percentile(100*v[j].mean(1),[2.5,97.5]))
    print(' calibration: exact by itself',b(ee),'observed 15.6 |',A,'by itself',b(aa),'observed',b(c),'| difference',b(aa-c));print(' cells: exact text read by',A,b(ea),'|',A,'text read by exact',b(ae));s=((ea-ee)+(aa-ae))/2;t=((ae-ee)+(aa-ea))/2;g=aa-ee;q=np.percentile(t[j].mean(1)/g[j].mean(1),[2.5,97.5]);print(' gain',b(g),'= STATE',b(s),'+ TEXT',b(t),'| text share %.2f [%.2f, %.2f]'%(t.mean()/g.mean(),*q))
