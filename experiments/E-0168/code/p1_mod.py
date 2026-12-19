"""E-0167 p1: exact per-head DP under different width prices. run from rloop root: python3 experiments/E-0167/code/p1.py"""
import numpy as np, json, hashlib, sys, os
R='experiments/'; OUT=R+'E-0167/results/'
D=128; n=768
def hb(b): return 4*D*D if b==32 else 2*D*D if b==16 else b*D*D//8+2*D+(2*D*D//32 if b==2 else 2*D)
QPH=8*(D+D+8); FIX=QPH*n+96; ALPHA=4.6e-4
menu=[2,3,4,6,8]; units=np.array([hb(w)//128 for w in menu]); hbytes=np.array([hb(w) for w in menu])
by=lambda b:int(sum(hb(int(x)) for x in b)+FIX)
def dp(cost,units,budget):
    N,Cn=cost.shape; v=np.full(budget+1,np.inf); v[0]=0.; back=np.full((N,budget+1),-1,dtype=np.int8)
    for i in range(N):
        nx=np.full_like(v,np.inf)
        for j in range(Cn):
            u=int(units[i,j])
            if u>budget: continue
            t=v[:budget+1-u]+cost[i,j]; bt=t<nx[u:]; nx[u:][bt]=t[bt]; back[i,u:][bt]=j
        v=nx
    rem=int(np.argmin(v)); ch=np.empty(N,dtype=np.int64)
    for i in range(N-1,-1,-1): j=back[i,rem]; ch[i]=j; rem-=int(units[i,j])
    return ch
def plan(cm,REF):
    bu=(REF-FIX)//128
    for dec in range(200):
        ch=dp(cm,np.tile(units,(n,1)),bu-dec); b=np.array([menu[x] for x in ch])
        if by(b)<=REF: return b
    raise RuntimeError
def prices_from(c4):  # c4: [768] anchor
    b=np.array(menu,float); L=np.array([1.5,3,7,31,127.]); sr=7/L
    return dict(lin=c4[:,None]*2.0**(4-b)[None], quad=c4[:,None]*4.0**(4-b)[None],
                lin_step=c4[:,None]*sr[None], quad_step=c4[:,None]*sr[None]**2)
def make_prices(eq8c, cw5=None):
    c=eq8c[:,:5]; P={'native':c}; P.update(prices_from(c[:,2]))
    return P
def rank(a):
    from itertools import groupby
    o=np.argsort(a,kind='stable'); r=np.empty(len(a)); s=a[o]; i=0
    while i<len(a):
        j=i
        while j+1<len(a) and s[j+1]==s[i]: j+=1
        r[o[i:j+1]]=(i+j)/2; i=j+1
    return r
def spear(a,b): return float(np.corrcoef(rank(a),rank(b))[0,1])
def sha(b): return hashlib.sha256(np.asarray(b,dtype=np.int8).tobytes()).hexdigest()
if __name__=='__main__':
    Z=np.load(R+'E-0128/results/p52/calib152.npz'); c7=Z['cost'].astype(float)
    P=make_prices(c7)
    cw=np.load(R+'E-0157/results/data/cw_head.npz')['cw'].reshape(768,5); P['cw']=cw
    P={k:ALPHA*v if k!='cw' else v for k,v in P.items()}
    db7=np.load(R+'E-0128/results/p52/bits_DB7.npy')
    res={'budgets':{}}
    for REF in (6998368,9108064):
        plans={k:plan(v,REF) for k,v in P.items()}
        exact=int((plans['native']==db7).sum()) if REF==6998368 else None
        print(REF,'native vs DB7 same heads',exact,'bytes',by(plans['native']),flush=True)
        if REF==6998368 and exact!=768: print('STOP: native does not reproduce DB7'); 
        names=list(plans); cost=lambda p,k: float(P[k][np.arange(n),[menu.index(int(w)) for w in p]].sum())
        r={'plans':{k:dict(bytes=by(p),hist={int(w):int((p==w).sum()) for w in menu},sha256=sha(p)) for k,p in plans.items()}}
        base=plans['native'] if REF==6998368 else plans['native']
        lay=lambda p:np.array([hbytes[[menu.index(int(w)) for w in p[l*32:(l+1)*32]]].sum() for l in range(24)])
        r['pairs']={}
        for i,a in enumerate(names):
            for b in names[i+1:]:
                pa,pb=plans[a],plans[b]
                r['pairs'][f'{a}|{b}']=dict(changed=int((pa!=pb).sum()),layer_bytes_moved=int(np.abs(lay(pa)-lay(pb)).sum()//2),spearman=spear(pa.astype(float),pb.astype(float)))
        r['cost_matrix']={a:{k:cost(plans[a],k) for k in names} for a in names}  # plan a under price k
        r['own_price_gain_vs_native_plan']={a:dict(own_price_native=cost(plans['native'],a),own_price_new=cost(plans[a],a),ratio=cost(plans[a],a)/cost(plans['native'],a)) for a in names}
        res['budgets'][REF]=r
        for k,p in plans.items(): np.save(f'{OUT}plans/{k}_{REF}.npy',p.astype(np.int8))
        if REF==6998368: PL=plans
    json.dump(res,open(OUT+'p1_main.json','w'),indent=1)
    # step 4 exchanges lin vs native
    a=PL['native']; b=PL['lin']; ex=[]
    for h in range(n):
        if a[h]!=b[h]:
            ia,ib=menu.index(int(a[h])),menu.index(int(b[h]))
            ex.append(dict(head=f'{h//32}/{h%32}',frm=int(a[h]),to=int(b[h]),bytes=int(hbytes[ib]-hbytes[ia]),**{f'd_{k}':float(P[k][h,ib]-P[k][h,ia]) for k in P}))
    don=sorted([e for e in ex if e['bytes']<0],key=lambda e:e['bytes'])[:12]; rec=sorted([e for e in ex if e['bytes']>0],key=lambda e:-e['bytes'])[:12]
    fb=[dict(head=f'{l}/{h}',native=int(a[l*32+h]),lin=int(b[l*32+h]),quad=int(PL['quad'][l*32+h]),cw=int(PL['cw'][l*32+h])) for l,h in [(19,14),(19,15),(22,12),(22,16),(22,17)]]
    json.dump(dict(n_changed=len(ex),donors=don,receivers=rec,feedback=fb,transitions={f'{x}->{y}':sum(1 for e in ex if e['frm']==x and e['to']==y) for x in menu for y in menu if x!=y and any(e['frm']==x and e['to']==y for e in ex)}),open(OUT+'p1_exchanges.json','w'),indent=1)
    json.dump({f'{k}_{r}':sha(np.load(f'{OUT}plans/{k}_{r}.npy')) for k in P for r in (6998368,9108064)},open(OUT+'plans/hashes.json','w'),indent=1)
