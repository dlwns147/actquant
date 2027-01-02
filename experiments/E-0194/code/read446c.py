"""read446c.py = read446b.py with the lags put right after output (p223): both kernels read BEFORE they fold, so the current write never is folded at its read; lags 1..8, weight l / 9. The frozen reading below is unchanged otherwise. DOES READ TIMING TELL THE 98 FROM THE CONTROLS ONCE DECAY IS HELD (Codex i61, p222)
SCORE   F(h) = sum_l p_l e_l / sum_l e_l : share of a head's write-read energy on writes that still wait under every write but are already folded under once in 9; lag l = 1..8, p_l = l / 9 (0 .. 8 waiting, each as likely); e_l from hy446.py, exact state, texts pooled by sum within a head
MATCH   inside a layer, pairs of one of the 98 and one control with half lives (feat217.npz) within a factor 1.5, as many as can be, least total |log| distance
READING contrast = mean over pairs of log F(98) - log F(control), pairs resampled by layer, 95 %; counters and maths + puzzles apart
 TELLS   lower end > 0 on BOTH text sets (Codex's direction: the 98 read fresher writes), and still > 0 on both after the part linear in the difference of first-cut time (counters' table) is taken out
 NOT     interval holds 0, or is below 0, on either set -> no read-timing rule is built
BESIDE  the same unmatched; the count of pairs; the slowest 77. Few pairs: TELLS is then a hint only (fewer than 30 pairs: told as such)
Forecast (lead): NOT, 65 %"""
import json,numpy as np
from scipy.optimize import linear_sum_assignment as A
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';h=np.load(R+'E-0194/feat217.npz')['half'].astype(float);S=lambda a:json.load(open(R+f'E-0191/specs/q179kr6{a}.json'))['rows'][0]['meta'];C,K,SL=(np.array(S(a)['wf']) for a in('Ch','Cc','Gr'))
cut=np.full(768,14336.);p=6655
for n,e in reversed(S('Ch')['tab']):
    for b,k,hs in e.get('v',[]): cut[hs]=n-p
P=[]
for l in range(24):
    a,b=C[C//32==l],K[K//32==l]
    if not len(a): continue
    d=np.abs(np.log(h[a])[:,None]-np.log(h[b])[None]);i,j=A(np.where(d<=np.log(1.5),d,1e3));P+=[(a[x],b[y]) for x,y in zip(i,j) if d[x,y]<=np.log(1.5)]
P=np.array(P);L=P[:,0]//32;g=np.random.default_rng(446);ul=np.unique(L);print(len(P),'pairs in',len(ul),'layers; half life medians',np.median(h[P],0).round(1),'first cut medians',np.median(cut[P],0).round(0))
pl=(np.arange(8)+1)/9;ok=[]
for nm,fs in(('maths + puzzles',('rq446_0','rq446_1')),('counters',('rq446c_0','rq446c_1'))):
    e=np.concatenate([np.load(R+f'E-0194/b/{f}.jsonl.sg446.npz')['e'] for f in fs]).sum(0);F=np.log((e[:,1:9]@pl)/e.sum(1));y=F[P[:,0]]-F[P[:,1]];x=(cut[P[:,0]]-cut[P[:,1]])/1e3
    def stat(ix): Y,X=y[ix],x[ix];M=np.stack([np.ones(len(ix)),X],1);return Y.mean(),np.linalg.lstsq(M,Y,rcond=None)[0][0]
    bs=np.array([stat(np.concatenate([np.nonzero(L==q)[0] for q in g.choice(ul,len(ul))])) for _ in range(4000)]);m=stat(np.arange(len(P)));ci=[np.percentile(bs[:,z],(2.5,97.5)) for z in(0,1)]
    print(nm,'F medians 98 / controls / slowest 77',np.exp([np.median(F[q]) for q in(C,K,SL)]).round(4),'| matched log ratio %+.3f [%.3f, %.3f]'%(m[0],*ci[0]),'| at equal first cut %+.3f [%.3f, %.3f]'%(m[1],*ci[1]),'| unmatched %+.3f'%(F[C].mean()-F[K].mean()));ok.append(ci[0][0]>0 and ci[1][0]>0)
print('VERDICT','TELLS' if all(ok) else 'NOT')
