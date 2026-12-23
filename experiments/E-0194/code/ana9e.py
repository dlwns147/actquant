"""ana9e.py: step 9e, random texts (E-0194/r9_q*.npz): predicted against measured forced change of the closing chance (L22, S77: p_long replays) and the order of the real plans; then the same with native memory in place of the measured head effects"""
import json,glob,numpy as np
from multiprocessing import Pool
R='/SSD/actquant_rloop/';D=R+'E-0191/'
def load(n):
    S={x['rid']:x['meta'] for x in json.load(open(D+'specs/r48.json'))['rows']};o={}
    for l in open(D+f'out/f/p_long_{n}.jsonl'):
        r=json.loads(l)
        if r['rid'] in S: m=S[r['rid']];p=np.exp(np.array([a[1] for a in r['st']],float)[:(m['think'] or len(r['gen']))-1]);o[r['rid']]=(p.sum(),-np.log1p(-np.clip(p,0,.999999)).sum())
    return o
if __name__=='__main__':
    Z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/r9_q*.npz'))];E=np.concatenate([z['E'] for z in Z],1).astype(float);H=np.concatenate([z['H'] for z in Z]);X=[str(r) for z in Z for r in z['rid']];LN=list(Z[0]['laws']);M=dict(zip(['ZERO','L22','S77'],Pool(3).map(load,['ZERO','L22','S77'])));m={n:np.array([M[n][x] for x in X]) for n in M};h=m['ZERO'][:,1];j=np.random.default_rng(0).integers(0,len(X),(4000,len(X)));bt=lambda x:'%+.1f [%.1f, %.1f]'%(x.mean(),*np.percentile(x[j].mean(1),[2.5,97.5]))
    print('texts',len(X),'laws',LN,'log H here against replay, median abs difference %.3f'%np.median(abs(H-np.log(m['ZERO'][:,0]))),'exact S %.1f'%(100*(1-np.exp(-h)).mean()));dS=lambda e:100*(np.exp(-h)-np.exp(-h*np.exp(e)));A=lambda n:np.load(D+f'out/coef/{n}_lin.npz')['a']<-.01
    for n in('L22','S77'): e=(E[0]*A(n)).sum((1,2));t=100*(np.exp(-h)-np.exp(-m[n][:,1]));L=np.log(m[n][:,0]/m['ZERO'][:,0]);print(f'(i) {n}: dS predicted',bt(dS(e)),'measured',bt(t),'| mean dlogH predicted %.2f measured %.2f, over texts r %.2f'%(e.mean(),L.mean(),np.corrcoef(e,L)[0,1]))
    for n in 'LUa LHa LDf LDa LDo LDp LHf L3 LP0 LP1 T1 T21 U1 U21 U76'.split(): e=(E[0]*A(n)).sum((1,2));print(f'  arm {n}: dS predicted',bt(dS(e)),'dlogH %.2f'%e.mean())
    for i,n in enumerate(LN): e=E[i].sum((1,2));print(f'(ii) plan {n}: dS predicted',bt(dS(e)),'dlogH %.2f'%e.mean())
    x=E[0].mean(0);o=np.argsort(-x.ravel());print('largest up',[(int(k//32),int(k%32),round(float(x.ravel()[k]),2)) for k in o[:12]],'down',[(int(k//32),int(k%32),round(float(x.ravel()[k]),2)) for k in o[::-1][:8]])
