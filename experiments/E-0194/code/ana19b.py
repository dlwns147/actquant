"""ana19b.py: step 19b, exact's 160 maths texts (p_long) under the mean laws: forced closing chance S = 1 - exp(-summed hazard of p(</think>)) up to the text's own close; paired differences, prompt bootstrap (definitions of ana9e.py)"""
import json,numpy as np
from multiprocessing import Pool
R='/SSD/actquant_rloop/';D=R+'E-0191/'
def load(n):
    S={x['rid']:x['meta'] for x in json.load(open(D+'specs/p_long.json'))['rows']};o={}
    for l in open(D+f'out/f/p_long_{n}.jsonl'):
        r=json.loads(l);m=S[r['rid']];st=r['st'][:(m['think'] or len(r['gen']))-1];p=np.exp(np.array([a[1] for a in st],float));o[r['rid']]=(100*(1-np.exp(np.log1p(-np.clip(p,0,.999999)).sum())),np.log(p.sum()),np.mean([a[0] for a in st]))
    return n,o
if __name__=='__main__':
    L=('ZERO','L22','S77','LH','LC9');M=dict(Pool(5).map(load,L));K=sorted(set.intersection(*[set(v) for v in M.values()]));A={n:np.array([M[n][k] for k in K]) for n in L};j=np.random.default_rng(0).integers(0,len(K),(4000,len(K)));print('texts',len(K))
    for n in L: print(n,'closing chance %.1f'%A[n][:,0].mean(),'mean log-probability of the written token %.4f'%A[n][:,2].mean())
    for a,b in(('LH','LC9'),('LH','ZERO'),('LC9','ZERO'),('L22','ZERO')): d=A[a]-A[b];print(a,'-',b,{n:'%+.3f [%.3f, %.3f]'%(d[:,i].mean(),*np.percentile(d[j][:,:,i].mean(1),[2.5,97.5])) for i,n in enumerate(('closing chance','log hazard','log p of token'))})
