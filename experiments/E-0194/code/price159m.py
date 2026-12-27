"""price159m.py (host or gs14 container, numpy only): step 159 M, PRICES OF THE STEPS 8 > 6, 6 > 4, 4 > last of every state group. price159.py (prices of 8 > last and of the KV blocks) is imported and kept to the bit
  fit [--dir B] [--price price159.npz] [--out F]     FIT texts only: f163m_*.r157.npz + f158_*.r157.npz -> F (default code/price159m.npz) and a print with 95 % intervals
  assume KIND [--price P] [--out F]                  NOT MEASURED, for dry runs: real 8 > last prices x assumed shares. KIND = error (6 bit .01, 4 bit .10 of 8 > last: as the encode errors .0005, .0075, .08) | half (.10, .35) | bytes (as the bytes: no gain from the width itself)
  synth DIR [SEED NOISE]    fake records with known prices          test DIR
DEFINITIONS as price159.py: d(u) = KL(R || fork) at delay u after the event, seven windows; each row against R of ITS OWN batch, so the other batch size of f163m does not enter a price (how far the two R's differ is printed)
  d6, d4 = measured rows 8 > 6, 8 > 4; dL = 8 > last of price159.npz, unchanged. Steps: 8 > 6 = d6, 6 > 4 = d4 - d6, 4 > last = dL - d4, each >= 0 in every window: where d6 > d4 both get their mean, and both are held at or below dL (counted). So the three steps add up to the old price exactly, and every plan with 8 > last only costs what it cost before
  last window (4,097 to 7,168): the early texts of f163m stop at delay 5,760. Its value = window before x growth of the group's own row on the tokens seen x (growth of 8 > last to the end over growth on the same tokens)
  ADDITIVE over steps by definition; over groups it is an assumption, as before (157b: two lowerings together do .70 of the sum)"""
import os,sys,glob,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR,forks159m as FM
OUT=os.path.join(HERE,'price159m.npz');NW,NG=PR.NW,PR.NG;KEYS=(*PR.KEYS,'step','bst','mid')
def load(B,role):
    """[(text, time, event, prompt, {sets: KL by delay}, log p of R by position, S by delay)]"""
    S=PR.surv(H=8192,scale=12288);o=[]
    for f in sorted(glob.glob(F.R+'f163m_*.json')):
        X=json.load(open(f))['rows'];q=os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz')
        if not os.path.exists(q): raise SystemExit(f'not complete: {q}')
        z=np.load(q);kl,lp=z['kl'],z['lp'];assert z['rids'].tolist()==[x['rid'] for x in X]
        for g in dict.fromkeys(x['group'] for x in X):
            r=[i for i,x in enumerate(X) if x['group']==g];k=X[r[0]]['meta']['fork']
            if k['role']!=role: continue
            p=len(X[r[0]]['prompt_ids']);e=p-1+X[r[0]]['n_end'];n=k['t'];R=r[0];assert X[R]['meta']['arm']=='R';a={}
            for i in r[1:]: assert np.isfinite(kl[i,p-1:e]).all() and not kl[i,p-1:n].any(),(X[i]['rid'],'not R before its event');a[tuple((v[0],v[1]) for v in X[i]['meta']['fork']['sets'])]=kl[i,n:e].astype(float)
            o.append((g,k['h'],n,p,a,lp[R,p-1:e].astype(float),S[np.arange(n,e)-(p-1)]))
    assert len(o)==16,(role,len(o));return o
def pair(T,O):
    """texts of f163m and f158 side by side: same event, same prompt"""
    D={t[0]:t for t in O};assert set(D)=={t[0] for t in T};o=[(t,D[t[0]]) for t in T];assert all(a[1:4]==b[1:4] for a,b in o);return o
def tables(Q):
    """[text, stage 6 / 4, group, window]; 8 > last on the same tokens and whole [text, group, window]"""
    m=np.full((len(Q),2,NG,NW),np.nan);s=np.full((len(Q),NG,NW),np.nan);w=s.copy()
    for i,(a,b) in enumerate(Q):
        n=len(next(iter(a[4].values())))
        for g in range(NG): v=b[4][f'g{g:02d}'][1];w[i,g]=PR.wins(v);s[i,g]=PR.wins(v[:n]);m[i,0,g],m[i,1,g]=(PR.wins(a[4][((g,q),)]) for q in(6,4))
    return m,s,w,np.array([a[1] for a,_ in Q])
def curves(m,s,w,h,wt=None):
    g=lambda v,t:PR.nmean(v[h==t],None if wt is None else wt[h==t]);gr=lambda e:np.clip(np.where(e[...,-2]>0,e[...,-1]/np.where(e[...,-2]>0,e[...,-2],1),1),.5,3);k=gr(PR.fill(g(m,0)))*gr(PR.fill(g(w,0)))/gr(PR.fill(g(s,0)));d=PR.fill(PR.nmean(m,wt));d[...,-1]=d[...,-2]*np.clip(k,.5,3);return d
def steps(mid,dL):
    """[2, group, window] and 8 > last [group, window] -> [3, group, window] >= 0 that add up to max(dL, 0); how many windows had to be moved"""
    L=np.maximum(dL,0);a,b=mid;t=a>b;c=np.where(t,(a+b)/2,b);a=np.where(t,c,a);n=(int(t.sum()),int((c>L).sum()),int((a<0).sum()));b=np.clip(c,0,L);a=np.clip(a,0,b);return np.stack([a,b-a,L-b]),n
class Price(PR.Price):
    """P as price159 + step [3, group, window], bst [3, group] bytes of the steps"""
    def __init__(s,P,*a,**k): super().__init__(P,*a,**k);s.Bs=s.P['bst'];assert np.allclose(s.Bs.sum(0),s.B) and np.allclose(s.P['step'].sum(0),np.maximum(s.P['pool'],0))
    def steps(s,n): return s.P['step']@s.W(n)      # [3, group]
    def freestep(s): w=np.array([b-a for a,b in PR.WINS],float);return s.P['step']@(w/w.sum())/s.Bs      # ranking without horizon, per byte
def prices(z): return {k:z[k] for k in KEYS}
def bst(): A=FM.stage_bytes();return np.diff(np.concatenate([np.zeros((1,NG)),A]),axis=0)
def pack(z,mid,**k): z=dict(z.items());s,n=steps(mid,z['pool']);return dict(z,step=s,bst=bst(),mid=mid,moved=np.array(n),**k)
def fit(B,old,out,nb=1000,quiet=False):
    z=np.load(old);O=PR.load(B,'fit');Q=pair(load(B,'fit'),O);m,s,w,h=tables(Q);mid=curves(m,s,w,h);r=np.random.default_rng(163);bs=[];bl=[]
    chk=curL(w,h,np.ones(16));assert np.allclose(chk,z['pool'],rtol=1e-6),'price file is not of these f158 records'
    for _ in range(nb): c=np.zeros(16);[np.add.at(c,r.choice(np.nonzero(h==t)[0],(h==t).sum()),1) for t in(0,1)];L=curL(w,h,c);bl.append(L);bs.append(steps(curves(m,s,w,h,c),L)[0])
    P=pack(z,mid,b_step=np.array(bs),assumed='');np.savez(out,**P)
    if not quiet: twins(Q,B);show(P,np.array(bl),m,w)
    return P
def curL(w,h,c):
    """8 > last of a resample, as price159.curves"""
    g=lambda t:PR.nmean(w[h==t],c[h==t]);e=PR.fill(g(0));gr=np.clip(np.where(e[:,-2]>0,e[:,-1]/np.where(e[:,-2]>0,e[:,-2],1),1),.5,3);d=PR.fill(PR.nmean(w,c));d[:,-1]=d[:,-2]*gr;return d
def twins(Q,B):
    """R of f163m (44 rows a batch) against R of f158 (50): last digits only; half the mean square of the log p difference stands for a KL"""
    X={}
    for f in sorted(glob.glob(F.R+'f158_*.json')):
        d=json.load(open(f))['rows'];z=np.load(os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz'))
        for i,x in enumerate(d):
            if x['meta']['arm']=='R': X[x['group']]=z['lp'][i,len(x['prompt_ids'])-1:]
    v=[((a[5]-X[a[0]][:len(a[5])])**2).mean()/2 for a,_ in Q];print(f'R of the two batches: half the mean square of the log p difference, x 1,000 a token, by text: median {1e3*np.median(v):.4f}, largest {1e3*max(v):.4f} (prices do not contain it: each row is read against R of its own batch)')
def show(P,bl,m,w):
    ci=lambda v:np.percentile(v,(2.5,97.5),axis=0);S=PR.surv();U=F.units()['groups'];print('damage x 1,000 a token (mean over the measured delays): 8>6 | 8>4 | 8>last ; share of 8>last and share of its bytes ; price per freed byte of the steps 8>6 / 6>4 / 4>last over that of 8>last at once [95 %]')
    k=np.array([b-a for a,b in PR.WINS],float);k/=k.sum();bs=P['b_step']@k;bl=np.maximum(bl,0)@k;d=P['step']@k;L=d.sum(0);B=P['bst']
    for g,u in enumerate(U): q=lambda j:(lambda c:f'{d[j,g]/B[j,g]/(L[g]/B[:,g].sum()):.2f} [{c[0]:.2f}, {c[1]:.2f}]')(ci(bs[:,j,g]/B[j,g]/(bl[:,g]/B[:,g].sum())));print(f"  {u['name']} {u['mem_band']:6} {1e3*d[0,g]:.3f} | {1e3*d[:2,g].sum():.3f} | {1e3*L[g]:.3f} ; {d[0,g]/L[g]:.2f} of damage for {B[0,g]/B[:,g].sum():.2f} of bytes, {d[:2,g].sum()/L[g]:.2f} for {B[:2,g].sum()/B[:,g].sum():.2f} ; "+' / '.join(q(j) for j in range(3)))
    n=P['moved'];print(f'windows moved so that 0 <= d6 <= d4 <= dL: {n[0]} with d6 > d4, {n[1]} with d4 > dL, {n[2]} below 0, of {NG*NW}');A=Price({k_:P[k_] for k_ in KEYS},60,S)
    for n_ in(4096,8192): c=np.concatenate([(A.steps(n_)/A.Bs).ravel(),A.kv(n_,F.blk(n_)//2)/[262144,253952]])*1e6;nm=[f"{u['name']} {t}" for t in('8>6','6>4','4>L') for u in U]+['KV 4>3 (middle age)','KV 3>2'];print(f'C per freed MB, N8 lengths, prompt 60, at {n_} cached, cheapest first: '+' < '.join(f'{nm[i]} {c[i]:.2f}' for i in np.argsort(c)))
SHARE=dict(error=(.01,.10),half=(.10,.35))
def assumed(kind,old=PR.OUT):
    z=np.load(old);L=np.maximum(z['pool'],0);b=np.cumsum(bst(),0);b=b[:2]/b[2];f=b if kind=='bytes' else np.array(SHARE[kind])[:,None]*np.ones((2,NG));return pack(z,f[:,:,None]*L[None],assumed=f'{kind}: NOT MEASURED')
# ---------------------------------------------------------------- synthetic records
def synth(B,seed=0,noise=.5,fr=None):
    """f158 records by price159.synth, times a text factor; f163m records with d6, d4 = fr [2, group] of the group's true curve"""
    fs,fk,_,_=PR.truth(seed);PR.synth(B,seed,0.);r=np.random.default_rng(seed+5);fr=np.array(SHARE['half'])[:,None]*np.ones((2,NG)) if fr is None else fr;tf={}
    f_=lambda g:tf.setdefault(g,float(np.exp(r.normal(0,noise)-noise**2/2)))
    for f in sorted(glob.glob(F.R+'f158_*.json')):
        X=json.load(open(f))['rows'];q=os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz');z=dict(np.load(q).items());z['kl']*=np.array([f_(x['group']) for x in X],np.float32)[:,None];np.savez(q,**z)
    for f in sorted(glob.glob(F.R+'f163m_*.json')):
        X=json.load(open(f))['rows'];n_=max(len(x['prompt_ids'])+x['n_end'] for x in X);kl=np.full((len(X),n_),np.nan,np.float32);lp=kl.copy();tn={}
        for i,x in enumerate(X):
            p=len(x['prompt_ids']);e=p-1+x['n_end'];k=x['meta']['fork'];n=k['t'];u=np.arange(1,e-n+1);kl[i,p-1:e]=0;lp[i,p-1:e]=-1;t=tn.setdefault(x['group'],r.gamma(2,.5,n_))
            if k['sets']: kl[i,n:e]=sum(fr[0 if s==6 else 1,g]*fs(n,g,u) for g,s in k['sets'])*f_(x['group'])*t[n:e]
        np.savez(os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz'),kl=kl,lp=lp,rids=np.array([x['rid'] for x in X]))
def test(B):
    synth(B,0,.4);PR.fit(B,B+'/price159.npz',nb=2,quiet=True);P=fit(B,B+'/price159.npz',B+'/price159m.npz',nb=50);L=np.maximum(P['pool'],0);e=np.array([P['step'][0]/L,(P['step'][0]+P['step'][1])/L]);print('shares found (put in .10, .35):',e[0].min().round(3),e[0].max().round(3),e[1].min().round(3),e[1].max().round(3));assert abs(e[0]/.10-1).max()<.2 and abs(e[1]/.35-1).max()<.2 and np.allclose(P['step'].sum(0),L)
    a,n=steps(np.array([[[2.,1,-1]],[[1.,9,0]]]),np.array([[4.,4,4]]));assert a[:,0,0].tolist()==[1.5,0,2.5] and a[:,0,1].tolist()==[1,3,0] and a[:,0,2].tolist()==[0,0,4] and n==(1,1,1);print('price159m TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if v[0]=='fit': fit(g('--dir',PR.D+'b/'),g('--price',PR.OUT),g('--out',OUT))
    elif v[0]=='assume': np.savez(g('--out',OUT.replace('.npz',f'_{v[1]}.npz')),**assumed(v[1],g('--price',PR.OUT)))
    elif v[0]=='synth': synth(v[1],int((v+[0,0])[2]),float(v[3]) if len(v)>3 else .5)
    else: test(v[1])
