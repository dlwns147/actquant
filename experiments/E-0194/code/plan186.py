"""plan186.py (step 186, after partner p96): what is a forgetting chosen per (head, width) worth IN A PLAN, not summed over heads that no plan puts there?  CPU.
For each byte budget: widths {2,3,4,6} per head by the least total damage on the training half (Lagrangian), forgetting policy inside the price; damage on the other half. Both ways, T texts.
P0 none | PG one factor a width skipped | PH4 one x a head used at 2, 3, 4 bit, 0 at 6 | PHW one x per (head, width); also A2's own widths kept for all policies.  Screening: every head held at its width for the window (2,048 tokens), no transition, no KV."""
import numpy as np,glob,sys
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
z=[np.load(f) for f in sorted(glob.glob(B+'E-0191/out/f/f186_c*[0-9].npz'))];W=z[0]['W'].tolist();X=z[0]['X'];s=np.concatenate([a['s'] for a in z]).astype(float);T=len(s);D=(s**2).mean(-1).reshape(T,768,4,6)/2;i0=list(X).index(0);h=np.arange(768)
by=np.array([w*2048+256+(1024 if w==2 else 256) for w in W],float)
def pick(d): b=d.mean(0).argmin(-1);g=d[:,h,i0]-d[:,h,b];return np.where(g.mean(0)>g.std(0,ddof=1)/len(d)**.5,b,i0)
def pol(d):
    ph=pick(d[:,:,:3].sum(2));z0=np.full(768,i0);return dict(P0=[z0]*4,PH4=[ph]*3+[z0],PHW=[pick(d[:,:,w]) for w in range(4)])
def plan(c,b):    # c [768,4]
    lo,hi=0.,1.
    f=lambda l:(c+l*by).argmin(1)
    for _ in range(60):
        m=(lo+hi)/2
        if by[f(m)].sum()>b: lo=m
        else: hi=m
    return f(hi)
R=np.random.default_rng(0);p=R.permutation(T);H=(p[:T//2],p[T//2:]);A2=np.load(sys.argv[1])['w'] if len(sys.argv)>1 else None;out={}
for bits in(2.25,2.5,3,3.5,4):
    b=by[0]*768+(by[3]-by[0])*768*0+ (bits-2)/(6-2)*(by[3]-by[0])*768
    for A,E in(H,H[::-1]):
        for n,q in pol(D[A]).items():
            c=np.stack([D[A].mean(0)[h,w,q[w]] for w in range(4)],1);k=plan(c,b);v=np.array([D[t][h,k,np.array(q)[k,h]].sum() for t in E]);out.setdefault((bits,n),{}).update(zip(E,v));out.setdefault((bits,n,'w'),[]).append(np.bincount(k,minlength=4))
    a={n:np.array([out[bits,n][t] for t in range(T)]) for n in('P0','PH4','PHW')};bt=[R.integers(T,size=T) for _ in range(1000)];ci=lambda y:f'{y.mean():+.2f} [{np.percentile([y[t].mean() for t in bt],2.5):+.2f}, {np.percentile([y[t].mean() for t in bt],97.5):+.2f}]'
    print(f'budget {bits} (state {b/1e6:.2f} MB without the queue): held-out damage '+'  '.join(f'{n} {a[n].mean():.2f}' for n in a)+f' | P0 - PH4 {ci(a["P0"]-a["PH4"])} | P0 - PHW {ci(a["P0"]-a["PHW"])} | PH4 - PHW {ci(a["PH4"]-a["PHW"])} | heads at 2,3,4,6: P0 {out[bits,"P0","w"][0].tolist()} PHW {out[bits,"PHW","w"][0].tolist()}')
if A2 is not None:
    for w in(2,3,4,6):
        j=W.index(w);S=A2==w;r={n:np.zeros(T) for n in('P0','PH4','PHW')}
        for A,E in(H,H[::-1]):
            for n,q in pol(D[A]).items(): r[n][E]=D[E][:,h,j,q[j]][:,S].sum(1)
        print(f'A2 heads at {w} bit: {S.sum()} of 768, '+'  '.join(f'{n} {v.mean():.2f}' for n,v in r.items()),'| all heads',round(D[:,:,j,i0].sum(1).mean(),2))
