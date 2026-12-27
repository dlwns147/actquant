"""opt186.py [FILES..] (step 186; rule frozen in plan.md before any output): is the best forgetting a function of the WIDTH of a head?  D[text, head, width, x] = mean over draws of effect^2 / 2 (nats a window of 2,048 tokens; replay186.py)
policies, chosen on the texts of one half and judged on the other (both ways, summed over the 768 heads, one width at a time = every head at that width):
  P0 the original's law (x = 0) | PG one factor on every head's own decay, all widths (x = g^(k-1) - 1, k from KG) | PGW one factor a width | PH one x a head, the same at every width | PHW one x for every (head, width)
  PH, PHW leave x = 0 only where the training half shows a mean gain above 1 standard error over its texts
interval: 1,000 bootstraps of the texts within the judged halves (choice kept)"""
import sys,glob,numpy as np
fs=sys.argv[1:] or sorted(glob.glob('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/f186_c*.npz'));z=[np.load(f) for f in fs];W=z[0]['W'].tolist();X=z[0]['X'];nx=len(X);s=np.concatenate([a['s'] for a in z]).astype(float);T=len(s);rid=np.concatenate([a['rids'] for a in z]);assert len(set(rid))==T
D=(s**2).mean(-1).reshape(T,768,len(W),nx)/2;lg=np.concatenate([a['lg'] for a in z]).reshape(T,768).mean(0);i0=int(np.where(X==0)[0][0]);od=np.argsort(X);xs=X[od];KG=(.8,.9,1,1.05,1.1,1.25,1.5,2,3,5)
def at(d,x):      # d [.., nx] at x [768] by straight lines between the grid's points, ends held
    d=d[...,od];x=np.clip(x,xs[0],xs[-1]);j=np.clip(np.searchsorted(xs,x)-1,0,nx-2);f=(x-xs[j])/(xs[j+1]-xs[j]);h=np.arange(768);return d[:,h,j]*(1-f)+d[:,h,j+1]*f
fac=lambda k:np.expm1((k-1)*lg)
def pick(d):      # d [texts, 768, nx] -> index a head
    m=d.mean(0);b=m.argmin(-1);h=np.arange(768);g=d[:,h,i0]-d[:,h,b];return np.where(g.mean(0)>g.std(0,ddof=1)/np.sqrt(len(d)),b,i0)
R=np.random.default_rng(0);p=R.permutation(T);H=(p[:T//2],p[T//2:]);V={n:np.zeros((T,len(W))) for n in('P0','PG','PGW','PH','PHW')};CH=[];h=np.arange(768)
for A,B in(H,H[::-1]):
    kg=min(KG,key=lambda k:sum(at(D[A][:,:,w],fac(k)).sum() for w in range(len(W))));ph=pick(D[A].sum(2));c=[]
    for w in range(len(W)):
        d,q=D[B][:,:,w],pick(D[A][:,:,w]);kw=min(KG,key=lambda k:at(D[A][:,:,w],fac(k)).sum());c.append(q);V['P0'][B,w]=d[:,:,i0].sum(1);V['PG'][B,w]=at(d,fac(kg)).sum(1);V['PGW'][B,w]=at(d,fac(kw)).sum(1);V['PH'][B,w]=d[:,h,ph].sum(1);V['PHW'][B,w]=d[:,h,q].sum(1);print(f'half: factor all widths {kg}, at {W[w]} bit {kw}; heads with x other than 0: by width {int((q!=i0).sum())}, one x a head {int((ph!=i0).sum())}; share x < 0 of them {np.mean(X[q[q!=i0]]<0) if (q!=i0).any() else 0:.2f}')
    CH.append(c)
print(f'{T} texts, {s.shape[-1]} draws; damage summed over heads, nats a window, held out');bt=[R.integers(T,size=T) for _ in range(1000)]
for w in range(len(W)):
    a=V['PHW'][:,w];print(f'{W[w]} bit: '+'  '.join(f'{n} {V[n][:,w].mean():.2f}' for n in V)+' | PHW saves '+', '.join(f'over {n} {(V[n][:,w]-a).mean():+.2f} [{np.percentile([(V[n][:,w]-a)[t].mean() for t in bt],2.5):+.2f}, {np.percentile([(V[n][:,w]-a)[t].mean() for t in bt],97.5):+.2f}]' for n in('P0','PG','PGW','PH'))+f' | same choice in both halves {np.mean(CH[0][w]==CH[1][w]):.2f}, among heads chosen in either {np.mean((CH[0][w]==CH[1][w])[(CH[0][w]!=i0)|(CH[1][w]!=i0)]) if ((CH[0][w]!=i0)|(CH[1][w]!=i0)).any() else float("nan"):.2f}')
m=D.mean(0);print('every head at the same x, damage by width (rows) and x',X.tolist());print(np.round(m.sum(0),2))
