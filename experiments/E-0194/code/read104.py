"""read104.py [PREFIX]: step 104, frozen reading. r(n) = mean KL of W_s / mean KL of P over texts, n = tokens after s; 10,000 bootstrap draws over texts. The verdict is taken on the three s pooled (sum over s of both means); every s is told beside.
Also the read errors (tot, loc: replay104.py) by layer band. E-0194/b/r104_{0,1}.jsonl.r104.npz"""
import sys,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';F=[np.load(f) for f in sorted(glob.glob(D+(sys.argv[1] if len(sys.argv)>1 else 'r104_[01]')+'.jsonl.r104.npz'))];assert F;ar=F[0]['arms'].tolist();S=[(k,int(s)) for k,(a,s) in enumerate(zip(ar,F[0]['s'])) if a[0]=='W' and s];ip=ar.index('P');W=((0,64),(64,256),(256,1024),(1024,2048));B=((0,8),(8,16),(16,24))
kl=np.concatenate([z['kl'] for z in F]).astype(float);n=len(kl);ids=sum((z['rids'].tolist() for z in F),[]);assert len(set(ids))==n;print('texts',n,'arms',ar,'mean KL of P',np.nanmean(kl[:,ip]).round(5));ix=np.random.default_rng(104).integers(0,n,(10000,n))
def win(x):
    """x [text, arm, pos] -> num, den [text, s, window]"""
    f=lambda k,s,w:x[:,k,s+w[0]:s+w[1]].mean(1) if s+w[1]<=x.shape[2] else np.full(n,np.nan);return tuple(np.stack([np.stack([f(ip if p else k,s,w) for w in W],1) for k,s in S],1) for p in(0,1))
def ratio(a,b): r=a.mean(0)/b.mean(0);z=a[ix].mean(1)/b[ix].mean(1);return r,*np.percentile(z,(2.5,97.5),axis=0)
def show(t,a,b): r,l,h=ratio(a,b);print(f'{t:16s}'+'  '.join(f'{x:6.3f} [{y:.3f}, {z:.3f}]' for x,y,z in zip(r,l,h)));return r,l,h
print(f'{"n after s":16s}'+'  '.join(f'{f"{a}-{b}":>21s}' for a,b in W));a,b=win(kl)
for i,(k,s) in enumerate(S): show(f'KL s {s}',a[:,i],b[:,i])
r,l,h=show('KL pooled',a.sum(1),b.sum(1));print('mean KL, W',a.mean((0,1)).round(5).tolist(),'P',b.mean((0,1)).round(5).tolist())
for q in('loc','tot'):
    x=np.concatenate([z[q] for z in F]).astype(float)
    for u,v in B: a,b=win(x[...,u:v].mean(-1));show(f'{q} layers {u}-{v-1}',a.sum(1),b.sum(1));print(f'{"":16s}relative squared error W',a.mean((0,1)).round(5).tolist(),'P',b.mean((0,1)).round(5).tolist())
o=[]
if (r>1.1).any(): o.append('SWITCH HURTS in '+', '.join(f'{W[i][0]}-{W[i][1]}' for i in np.where(r>1.1)[0]))
if r[3]<.9 and h[3]<.9: o.append('EARLY PRECISION LASTS')
if .9<=r[3]<=1.1 and (r<=1.1).all(): o.append('NO CARRY-OVER')
print('VERDICT (pooled over s):',' + '.join(o) or 'OPEN (r < .9 from 1,024 tokens on, its interval reaches .9)' if np.isfinite(r).all() else 'windows not complete: smoke, no verdict');e=np.concatenate([z['err'] for z in F]);bt=F[0]['bits'];print('one conversion, relative squared error, median by width',{int(w):float(np.median(e[:,:,bt==w]).round(5)) for w in np.unique(bt)})
