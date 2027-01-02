"""lost429.py (Slurm CPU job; step 429, free part; review 0102-0900 D1): step 399 d's counters, state and KV FALLING: first line where the counter program is lost, paired once in 9 (Of) - every write (Og), as lost405.py; each largest text left out in turn (range of the mean)"""
import contextlib,io,sys,numpy as np
for cell,cap in(('kr1','.50'),('kr6','.60')):
    sys.argv=['read399d.py',cell]
    with contextlib.redirect_stdout(io.StringIO()): exec(open('read399d.py').read().split("    ci=lambda")[0])
    ci=lambda d:"%+.1f [%.1f, %.1f]"%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)));jk=lambda d:"leave one out %.1f to %.1f"%(min((d.sum()-d)/(NI-1)),max((d.sum()-d)/(NI-1)))
    a,b='Of','Og';wa,wb=Y[a][:,:,3]==0,Y[b][:,:,3]==0;ra,rb=Y[a][:,:,4]>0,Y[b][:,:,4]>0;e=np.minimum(F[a],F[b]);pre=np.array([100*(ra[i,:e[i]].sum()-rb[i,:e[i]].sum())/n for i in range(NI)]);al=100*(ra.sum(1)-rb.sum(1))/n;d=(F[a]-F[b]).astype(float)
    print(cap,'first cut at token',min(n0),'| line where the program is lost: median',int(np.median(F[a])),int(np.median(F[b])),'difference',ci(d),jk(d),'later / same / earlier',(d>0).sum(),(d==0).sum(),(d<0).sum(),'| right of 100 lines: all',ci(al),'before either lost it',ci(pre),'after',ci(al-pre),'| both wrote',ci(100*((ra&wa&wb).sum(1)-(rb&wa&wb).sum(1))/n),'only one wrote',ci(100*((ra&~wb).sum(1)-(rb&~wa).sum(1))/n))
