"""lost405.py (host; owed from p198; post hoc): when does a text lose its counter program (first line not in the asked form, or a program slip: F of read405.py), paired R1 / Z1 / Z9; and the right lines split: both wrote, only one wrote"""
import contextlib,io,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open('read405.py').read().split("ci=lambda")[0])
ci=lambda d:"%+.1f [%.1f, %.1f]"%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)))
for a,b in(('R1','Z1'),('Z9','R1'),('Z9','Z1')):
    wa,wb=Y[a][:,:,3]==0,Y[b][:,:,3]==0;ra,rb=Y[a][:,:,4]>0,Y[b][:,:,4]>0;e=np.minimum(F[a],F[b]);pre=np.array([100*(ra[i,:e[i]].sum()-rb[i,:e[i]].sum())/n for i in range(NI)]);al=100*(ra.sum(1)-rb.sum(1))/n
    print(a,'-',b,'line where the program is lost',ci((F[a]-F[b]).astype(float)),'later / same / earlier',(F[a]>F[b]).sum(),(F[a]==F[b]).sum(),(F[a]<F[b]).sum(),'| right of 100 lines: all',ci(al),'before either lost it',ci(pre),'after',ci(al-pre),'| both wrote',ci(100*((ra&wa&wb).sum(1)-(rb&wa&wb).sum(1))/n),'only one wrote',ci(100*((ra&~wb).sum(1)-(rb&~wa).sum(1))/n),'| lost it at all %d / %d'%((F[a]<n).sum(),(F[b]<n).sum()))
