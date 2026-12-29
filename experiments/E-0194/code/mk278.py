"""mk278.py (host): step 278, the sets to be MEASURED: chosen by first-order price on texts 16 to 23 only (parts B, first 8), limit +25 % (and +10 %) of X's end damage as priced; X's end widths at N4 .50. -> E-0191/out/f/p278_sets.npz  cfg [name, 768]: 0 whole, 1 2 3 = rank 96 64 32, 4 = removed"""
import re;t=open('read277b.py').read();ns={};exec(compile(t[:t.index('G=[np.random')].replace("k==len(B)-1));c=k","k==len(B)-1,h,k));c=k"),'read277b','exec'),ns);np=ns['np'];s,r0,by,end,w=(ns[k] for k in('s','r0','by','end','w'))
import inspect
src=t[t.index('def run('):t.index('    E.sort(')].replace("k==len(B)-1));c=k","k==len(B)-1,h,k,P[k,h]-P[c,h]));c=k")+"    E.sort(key=lambda e:e[0]);return E\n";exec(src,ns)
a=np.arange(8);o={};RK=(96,64,32)
for n,cfg,lim in(('D25',[],.25),('D10',[],.1),('K25',[0,1,2],.25),('C25',[6,7,8],.25)):
    E=ns['run'](cfg,a,a);d=0;c=np.zeros(768,int);f=0;dq=0
    for e in E:
        if d+e[6]>lim*end: break
        d+=e[6];f+=e[1];h,k=e[4],e[5];c[h]=4 if k==len(cfg)+1 else k
    R0=(r0[8:]**2).mean(0)/4096;p=sum((R0[h] if c[h]==4 else (s[8:,cfg[c[h]-1],h]**2).mean()/4096) for h in np.flatnonzero(c));o[n]=c;print(n,'frees %.2f MB = %.0f tokens; removed %d, ranks 96 64 32 %s; priced on the other 8 texts +%.0f %% of X'%(f/1e6,f/589824*128,(c==4).sum(),[(c==k).sum() for k in(1,2,3)],100*p/end))
g=np.random.default_rng(0);c=np.zeros(768,int);c[g.permutation(768)[:(o['D25']==4).sum()]]=4;o['rnd']=c
np.savez(ns['S'].O+'p278_sets.npz',names=list(o),cfg=np.stack(list(o.values())),w=w,end=end)
