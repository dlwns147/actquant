"""read430.py (host; step 430): FROZEN 2027-01-02 before any output but the smoke's checks
QUESTION  R1 (waiting writes as written, oldest folded, matrix rounded at every token) lengthens texts by 9.7 % (puzzles 14.2 %), W9 by 3.3 %, W1 by 1.4 %, against the exact state, in the reverse order of their squared error but for W1. Is a SIGNED error the cause, and made by which part?
MEASURES  (hy430.py) after the first 1,024 tokens, sums over tokens and texts, then a ratio a head, then the mean over the SLOW TENTH: the 77 of 768 heads with the smallest mean decay -log a on the texts of the OTHER task (maths for puzzles)
  rho  E ~ rho G + omega N: share of the forgetting that is undone in the state the rule reads          r  = <Q(X) - X, (I - A) M> / |(I - A) M|^2 the same a step, in the matrix alone
JUDGED ON THE 48 PUZZLES, 95 % intervals, texts resampled 20,000 times; maths beside
  1 SIGN   T = rho(R1) - rho(W1). Interval above 0 AND W9's point between W1's and R1's: retention can carry the order of the lengths. Interval below 0, or its upper end under .005: retention is NOT the cause. Else open
  2 PART   the chain W1 > A > AK > R1 adds up to T: RE-CODING of the waiting vectors (A - W1), FP8 of a new one (AK - A), WHEN the transition is applied (R1 - AK). NAMED: part - T/2 above 0; OUT: part - T/2 below 0. Only if 1 is not refuted
  3 MATRIX (Codex's own statistic) r(R1) - r(AK) against half of r(R1) - r(W1); and r(R1) > 0
  ambiguous (1 open, or no part named and none left but two): the other puzzles once, then no more
BESIDE, no verdict: omega; the same over all heads; squared state and read error; Claude's scores, over all heads: PHI = sum b^2 / (1 - a)^2, PSI = sum var / (1 - a^2), b and var of <E,S>/|S|^2: do they order W1 < W9 < R1; the re-coding error's own share wl
WHAT FOLLOWS (i50): matrix named -> the bias of the matrix rounding taken out alone, in answers; a waiting part named -> W1 with exact left vectors against W1 and R1 in answers; neither -> same-prefix rollouts. Nothing here is a claim: retention and its scale remedy are published (2612.29580)
Forecast (lead): T > 0; RE-CODING named; r alike in all rules that round at every token (so 3 fails)"""
import sys,json,glob,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
F=[B+f'{n}.jsonl.sg430.npz' for n in (sys.argv[1:] or [f'rq430_{i}' for i in range(8)])];Z=[np.load(f) for f in F];A=Z[0]['arms'].tolist();nw=max(z['rt'].shape[3] for z in Z)
cat=lambda k,ax:np.concatenate([np.pad(z[k],[(0,nw-z[k].shape[ax]) if i==ax else (0,0) for i in range(z[k].ndim)]) for z in Z]);rt,wl,sl,ga=cat('rt',3)[:,:,:,1:].sum(3),cat('wl',3)[:,:,:,1:].sum(3),cat('sl',3)[:,:,:,1:].sum(3),cat('ga',2).sum(2)
task={r['rid']:r['task'] for f in F for r in json.load(open(P+f.split('/')[-1].split('.')[0]+'.json'))['rows']};rid=np.concatenate([z['rids'] for z in Z]);math=np.array([task[r]=='math' for r in rid]);print(len(rid),'texts,',int((~math).sum()),'puzzles; tokens',int(sum(z['n'].sum() for z in Z)))
def coef(s):
    """[.., 16] -> rho, omega"""
    EG,GG,EN,NN,GN=(s[...,i] for i in(3,4,5,6,7));d=GG*NN-GN**2;return (EG*NN-EN*GN)/d,(EN*GG-EG*GN)/d
def run(ix,other,label,N=20000):
    dec=-(ga[other,:,0].sum(0)/ga[other,:,1].sum(0));slow=np.argsort(dec)[:77];print(f'\n=== {label}: {len(ix)} texts; slow tenth: half life {np.log(2)/dec[slow].max():.0f} tokens and longer, layers',np.bincount(slow//32,minlength=24).tolist())
    g=np.random.default_rng(430);W=np.stack([np.bincount(g.integers(0,len(ix),len(ix)),minlength=len(ix)) for _ in range(N)]).astype(float);W=np.concatenate([np.ones((1,len(ix))),W])
    def boot(f,x,h): y=x[ix][:,:,h];sh=y.shape[1:];o=[f((w@y.reshape(len(ix),-1)).reshape(len(w),*sh)).mean(-1) for w in np.array_split(W,80)];return np.concatenate(o)      # [1 + N, arm]
    out={}
    for hs,nm in((slow,'slow tenth'),(np.arange(768),'all heads')):
        if nm=='all heads' : W=W[:2001]
        ro=boot(lambda s:coef(s)[0],sl,hs);om=boot(lambda s:coef(s)[1],sl,hs);r=boot(lambda s:s[...,0]/s[...,1],rt,hs);out[nm]=(ro,r);q=lambda x:f'{x[0]:+.4f} [{np.quantile(x[1:],.025):+.4f}, {np.quantile(x[1:],.975):+.4f}]'
        print(f'-- {nm}');[print(f'  {a:3s} rho {q(ro[:,i])} omega {q(om[:,i])} r a step {q(r[:,i])}') for i,a in enumerate(A)]
        i=A.index;T=ro[:,i('R1')]-ro[:,i('W1')];print('  T = rho R1 - W1',q(T),'| W9 - W1',q(ro[:,i('W9')]-ro[:,i('W1')]))
        for n,a,b in(('re-coding of waiting vectors','A','W1'),('FP8 of a new vector','AK','A'),('when the transition is applied','R1','AK')):
            d=ro[:,i(a)]-ro[:,i(b)];e=d-T/2;lo,hi=np.quantile(e[1:],[.025,.975]);print(f'  {n:32s} {q(d)} | less T/2 {q(e)} ->','NAMED' if lo>0 else 'OUT' if hi<0 else 'open')
        d=r[:,i('R1')]-r[:,i('AK')];print('  matrix, a step: r R1 - AK',q(d),'| R1 - W1',q(r[:,i('R1')]-r[:,i('W1')]),'| less half',q(d-(r[:,i('R1')]-r[:,i('W1')])/2))
        if nm=='slow tenth':
            lo,hi=np.quantile(T[1:],[.025,.975]);w=ro[0];btw=w[i('W1')]<w[i('W9')]<w[i('R1')];print('  VERDICT 1:','retention can carry the order' if lo>0 and btw else 'retention is NOT the cause' if hi<.005 else 'OPEN',f'(W9 between: {btw})')
    s=sl[ix].sum(0);b=s[...,13]/s[...,15];var=s[...,14]/s[...,15]-b**2;a=np.exp(-dec);print('-- beside, all heads');
    for k,n in enumerate(A): print(f'  {n:3s} state error median {np.median(s[k,:,0]/s[k,:,2]):.5f}, read error median {np.median(s[k,:,8]/s[k,:,10]):.5f} sum {s[k,:,8].sum()/s[k,:,10].sum():.5f} | <E,S>/|S|^2 mean {b[k].mean():+.5f} slow {b[k][slow].mean():+.5f} | PHI {(b[k]**2/(1-a)**2).sum():.3g} PSI {(var[k]/(1-a*a)).sum():.3g}')
    w=wl[ix].sum(0);print('  waiting vectors, W1 A AK: re-coding <Ew,dw>/|dw|^2',np.round((w[...,0]/np.maximum(w[...,1],1e-30))[:,slow].mean(1),4).tolist(),'<Ew,Y>/|Y|^2',np.round((w[...,2]/np.maximum(w[...,3],1e-30))[:,slow].mean(1),6).tolist(),'| new one <i,B>/|B|^2',np.round((w[...,5]/np.maximum(w[...,6],1e-30))[:,slow].mean(1),5).tolist())
p,m=np.flatnonzero(~math),np.flatnonzero(math)
if len(p)>1: run(p,m if len(m) else p,'PUZZLES (judged)')
if len(m)>1: run(m,p,'maths (beside)')
