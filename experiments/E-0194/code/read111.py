"""read111.py: step 111 (host). KL x 1000 of the injected errors by plan-subset and f, KL / f^2, the price S on the same texts, the real KL (n110_PLAN, s = 2,048), H7's r0 and r1 (paired bootstrap over texts) and the frozen verdict (plan.md 'Step 111').
Beside it, not frozen: `live` = f 1 with the damaged run's own K and V rounded again; the direct check of the price per draw, change of the drawn labels' log-probability at f .125 (its second-order part, the KL sum, put back) against the sum of S1"""
import glob,os,numpy as np
D=os.environ.get('R111_ROOT','/data-store1/leesangjun/SSD/SJ/actquant_rloop/');F=sorted(glob.glob(D+'E-0191/out/f/p111_*.npz'));assert F,'no p111 parts';Z=[np.load(f) for f in F];assert all(z['ok'] for z in Z),'a part with a failed check';c=lambda k:np.concatenate([z[k] for z in Z])
g=c('groups').tolist();assert len(set(g))==len(g),'a text twice';sub=Z[0]['subsets'].tolist();f=Z[0]['f'];W=Z[0]['widths'];B,M=Z[0]['bits'],Z[0]['mask'];assert int(Z[0]['hor'])==2048 and all((z['bits']==B).all() and (z['mask']==M).all() for z in Z)
kl=c('kl').astype(float).mean(-1)*1e3;lv=c('kl_live').astype(float).mean(-1)*1e3;S1=c('st_S1');dN=c('dN');o=np.searchsorted(W,B);n=len(g);d1=np.stack([(np.take_along_axis(S1,np.broadcast_to(o[i][None,None,...,None],(*S1.shape[:4],1)),-1)[...,0]*M[i]).sum((2,3)) for i in range(len(sub))],2);S=(d1**2).mean(1)/4.096   # [text, subset]
def real(p):
    q=D+f'E-0194/b/n110_{p}.jsonl.n103.npz'
    if not os.path.exists(q): return None
    z=np.load(q);assert bool(z['ok']) and str(z['plan'])==p and z['lanes'].tolist()==['none'] and z['s'][0]==2048 and (z['bits']==B[sub.index(p+'_all')]).all(),p;t=[str(x) for x in z['texts']];return 1e3*z['dam'][[t.index(x) for x in g],0,0,0]
bt=np.random.default_rng(111).multinomial(n,np.full(n,1/n),10000)/n;ci=lambda a,b:(a.mean()/b.mean(),*np.percentile((bt@a)/(bt@b),(2.5,97.5)));R={}
print(n,'texts',g,'' if n==8 else '-- NOT the 8 of the frozen reading');assert g==sorted(g) or n!=8
for i,p in enumerate(sub):
    k=kl[:,i].mean(0);print(f'{p:10s} KL x 1000 at f',dict(zip(f.tolist(),k.round(3).tolist())),'live f 1: %.1f'%lv[:,i].mean(),'| KL / f^2',(k/f**2).round(1).tolist(),f'(f 1 over f .125: {k[-1]*f[0]**2/k[0]:.2f}) | price S {S[:,i].mean():.1f}',end='')
    r=real(p[:-4]) if p.endswith('_all') else None
    if r is not None: R[p[:-4]]=r;print(f' | real {r.mean():.1f}, injected / real %.2f [%.2f, %.2f], live %.2f [%.2f, %.2f]'%(*ci(kl[:,i,-1],r),*ci(lv[:,i],r)))
    else: print(' | n110 result missing' if p.endswith('_all') else '')
    a=dN[:,:,i,0]/f[0]+kl[:,i,0,None]*2.048/f[0];b=d1[:,:,i];print(f'{"":10s} per draw: (change of log-probability at f .125 + KL) / f against S1: slope {(a*b).sum()/(b*b).sum():.2f}, correlation {np.corrcoef(a.ravel(),b.ravel())[0,1]:.3f} over {a.size}')
i=sub.index('H7_all');r0=ci(kl[:,i,0]/f[0]**2,S[:,i]);r1=ci(kl[:,i,-1],R['H7']);print('H7: r0 %.2f [%.2f, %.2f] (S from %d draws: wide)'%(*r0,S1.shape[1]*n),'; r1 %.2f [%.2f, %.2f]'%r1)
print('FROZEN:' if n==8 else 'not the frozen set, for the record:','(c) THE FIRST-ORDER LIMIT DOES NOT HOLD' if not .5<=r0[0]<=2 else 'CURVATURE' if r1[0]>=.7 else 'FEEDBACK' if r1[0]<=.4 else 'BOTH, in between')
