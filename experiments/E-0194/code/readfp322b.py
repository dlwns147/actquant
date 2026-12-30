"""readfp322b.py = readfp322.py with the own-text forecast grouped by text (p164). readfp322.py (host): single 2-bit cuts of 40 state heads in FP32 (texts 1, 3, 5, 7 of set A) against BF16, our price (own text, set B) and GGA; error size x .25, .5, 1 and open loop on 8 heads
READING written before output (12-31 05:25): BF16 floor real if the cheap half falls by > 10 x in FP32. Price then judged on FP32: rank ours against GGA; measured / forecast of heads J ends at 2 bit in [.5, 2] = no correction there. KL(a) / a^2 flat = first order holds; growing with a = curvature; falling = saturation. closed / open >> 1 = re-encoding an already wrong state adds"""
import json,numpy as np,sol322b as S,sol322c as C
from scipy.stats import spearmanr as sp
def own(pr,texts):
    """own-text state prices at 2 bit, one row a TEXT (mean of its draws): S.rates gives a row a text AND draw, in file order (p164)"""
    return np.array([S.rates(pr,[t])[0].mean(0)[:,:,-1] for t in texts])
D=S.D;I=json.load(open('../info322_nemo4b.json'));pr=[f'pr322b_nemo4b_{i}' for i in range(4)];T=[1,3,5,7]
sB=S.rates(pr,I['B'])[0].mean(0)[:,:,-1];sA=own(pr,I['A']);cg=np.asarray(C.rates(pr)[2]).mean(0)[:,:,-1]
J=[a for a in json.load(open(D+'E-0191/specs/rr322_nemo4b_1.json'))['arms'] if a['name']=='J'][0];w={tuple(x[:2]):x[2] for x in J['state']};[w.__setitem__(tuple(e[2:4]),e[4]) for e in J['ev'] if e[1]=='s']
def rd(f): z=np.load(D+f'E-0194/b/{f}.jsonl.kl.npz');return dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)))
F={i:{**rd(f'fp322_nemo4b_{i}a'),**rd(f'fp322_nemo4b_{i}b')} for i in T};B={i:{**rd(f'rs322_nemo4b_{i}a'),**rd(f'rs322_nemo4b_{i}b')} for i in T}
N=[n for n in F[1] if n[0]=='s'];U=[tuple(map(int,n.split('|')[1:])) for n in N];m=lambda G:np.array([[np.nanmean(G[i][n]) for i in T] for n in N]);y,b=m(F),m(B);own=np.array([[sA[i][u] for i in T] for u in U]);fb=np.array([sB[u] for u in U]);g=np.array([cg[u] for u in U]);W=np.array([w.get(u,8) for u in U])
print('exact row',{i:float(np.nanmean(F[i]['exact'])) for i in T});print('rank in FP32: own text',round(sp(own.mean(1),y.mean(1))[0],3),'set B',round(sp(fb,y.mean(1))[0],3),'GGA',round(sp(g,y.mean(1))[0],3),'halves',round(sp(y[:,::2].mean(1),y[:,1::2].mean(1))[0],3))
for k in(8,6,4,3,2):
    q=W==k
    if q.any(): print(f'J ends at {k}: {q.sum()} heads FP32 {y[q].sum(0).mean():.6f} BF16 {b[q].sum(0).mean():.6f} own forecast {own[q].sum(0).mean():.6f} set B {fb[q].sum():.6f}; FP32/own {y[q].sum()/own[q].sum():.2f}; rank ours {sp(fb[q],y[q].mean(1))[0]:.2f} GGA {sp(g[q],y[q].mean(1))[0]:.2f}')
for j in np.argsort(-y.mean(1)): print(U[j],W[j],'FP32 %.3g BF16 %.3g own %.3g setB %.3g'%(y[j].mean(),b[j].mean(),own[j].mean(),fb[j]),'by text FP32/own',np.round(y[j]/own[j],2).tolist())
for n in [n for n in F[1] if n[0]=='q']:
    h=n[2:];v={t:np.mean([np.nanmean(F[i][f'{t}|{h}']) for i in T]) for t in 'qhos'};print(h,'KL/a^2 at .25 .5 1:',*('%.3g'%x for x in(v['q']*16,v['h']*4,v['s'])),'| own forecast %.3g'%own[N.index('s|'+h)].mean(),'| open %.3g closed/open %.2f'%(v['o'],v['s']/v['o']))
