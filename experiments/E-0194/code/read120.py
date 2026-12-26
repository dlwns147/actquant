"""read120.py (host): step 120, frozen reading, written before output: price103 with own against drawn labels, same 16 texts; price per byte of the 55 heads against the 57 controls, and the 7 MB plan"""
import os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import dp110 as DP
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W=DP.W;z=np.load(A+'E-0194/q117.npz');q,c=z['q55'].ravel(),z['q57'].ravel();a=np.arange(768);bt=lambda p:np.searchsorted(W,np.load(next(f for f in(A+f'E-0194/b/n1{k}_{p}.jsonl.n103.npz' for k in('03','10')) if os.path.exists(f)))['bits'].ravel());i7,hx=bt('I7'),bt('HX1017');db=lambda m:(DP.HB[hx[m]]-DP.HB[i7[m]]).sum()
def ld(k,t): return np.concatenate([np.load(A+f'E-0191/out/f/p103_KIVI_s0_{g}{t}.npz')['st_'+k].sum(-1) for g in('0-8','8-16')])      # text, s, 24, 32, width
g=lambda x,m:(x[m,i7[m]]-x[m,hx[m]]).sum()/db(m);ra=lambda x:g(x,q)/g(x,c);V={}
for k in'GI':
    for n,t in(('draw',''),('own','_own')):
        y=ld(k,t);m=lambda s:np.nanmean(y[s],(0,1)).reshape(768,5);x=m(slice(None));o=DP.dp(x,6997856);kp=int((o[q]>=hx[q]).sum());r=(ra(x),ra(m(slice(0,None,2))),ra(m(slice(1,None,2))));V[k,n]=(*r,kp);print(f'{k} {n:4s} per byte 55 / 57: {r[0]:.2f}, halves {r[1]:.2f} {r[2]:.2f} | 7 MB plan keeps {kp} of the 55 at HX width or more, {int((o[q]<=i7[q]).sum())} at I7 width or less; widths {np.bincount(o,minlength=5).tolist()} | by s',[round(ra(np.nanmean(y[:,s],0).reshape(768,5)),2) for s in range(3)])
for k in'GI': u,d=V[k,'own'],V[k,'draw'];print('FROZEN',k,':','LABELS' if min(u[1:3])>=2 and d[0]<=1.3 and u[3]>=35 else 'NOT LABELS' if u[0]<=1.3 else 'PARTLY')
