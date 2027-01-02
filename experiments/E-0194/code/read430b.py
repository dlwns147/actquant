"""read430b.py (host; step 430, p214): FROZEN 2027-01-02 11:5x before any output of rq430_0..7. Codex's agreed control that read430.py left out: the rounding error of the matrix a step regressed on BOTH what the step removes (d) and what comes in (B): e ~ r d + s B. The marginal r of read430.py mixes them where d and B point alike (R1: cosine .77 on the smoke)
REPLACES read430.py's rule 3: judged on r, s of the joint fit, slow tenth, 48 puzzles, 95 %, texts resampled 20,000 times
  RETENTION of its own      r(R1) > 0, r + s above 0 and r(R1) - r(AK) at least half of r(R1) - r(W1) (interval of the excess above 0): the matrix's decay is the part to repair
  NET UPDATE suppressed     r > 0, s < 0 and r + s holds 0 or is under a quarter of r: the rounding swallows small CHANGES, removal and write alike: the repair to test is of the update (unbiased rounding of the step), not decay alone
  neither                   the matrix is not named by the step statistic; rules 1 and 2 of read430.py (rho, whole state) decide alone, or i50's feedback branch
NOT the engine's emitted read (taken before the new rounding, BF16): 'read error' of hy430 is that of the stored state"""
import numpy as np,read430 as R      # prints read430's reading first
rt,ga,A=R.rt,R.ga,R.A;p,m=np.flatnonzero(~R.math),np.flatnonzero(R.math)
def fit(y): ed,dd,eB,BB,dB=(y[...,i] for i in range(5));D=dd*BB-dB**2;return (ed*BB-eB*dB)/D,(eB*dd-ed*dB)/D
for ix,ot,n in((p,m,'PUZZLES (judged)'),(m,p,'maths (beside)')):
    dec=-(ga[ot,:,0].sum(0)/ga[ot,:,1].sum(0));g=np.random.default_rng(431);W=np.concatenate([np.ones((1,len(ix))),np.stack([np.bincount(g.integers(0,len(ix),len(ix)),minlength=len(ix)) for _ in range(20000)])]);q=lambda x:f'{x[0]:+.5f} [{np.quantile(x[1:],.025):+.5f}, {np.quantile(x[1:],.975):+.5f}]'
    for h,nm in((np.argsort(dec)[:77],'slow tenth'),(np.arange(768),'all heads')):
        y=rt[ix][:,:,h];w=W if len(h)<768 else W[:2001];o=[[z.mean(-1) for z in fit((u@y.reshape(len(ix),-1)).reshape(len(u),*y.shape[1:]))] for u in np.array_split(w,80)];r,s=(np.concatenate([a[i] for a in o]) for i in(0,1));Y=y.sum(0);print(f'\n== joint, {n}, {nm}')
        for i,a in enumerate(A): print(f'  {a:3s} r {q(r[:,i])} s {q(s[:,i])} r + s {q(r[:,i]+s[:,i])} | cosine of d and B {np.mean(Y[i,:,4]/np.sqrt(Y[i,:,1]*Y[i,:,3])):.3f}')
        i=A.index;d=r[:,i('R1')]-r[:,i('AK')];t=r[:,i('R1')]-r[:,i('W1')];print('  r: R1 - AK',q(d),'R1 - W1',q(t),'less half',q(d-t/2))
