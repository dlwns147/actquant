"""read373.py [v | c | all] [folder] (host): step 373 from E-0194/b/rq373_*.jsonl.kl.npz; v = verdict texts 0 .. 7 (default), c = calibration 8 .. 15
ratio  KL summed over the texts and tokens, arm / arm; texts resampled (multinomial, 20,000). 95 % = percentile; simultaneous = largest |t| of the log ratios over the cells of that table at 95 % (10 cells; each / fold: its own 10)
       'by text' = number of texts below 1, and the geometric mean of the texts' own ratios (the pooled one is led by the texts with most KL)
With 8 texts of 4 kinds an interval says how the ratio moves with the choice of THESE texts; it is narrow for so few. KL on given texts: no answers, one model"""
import glob,json,os,sys,numpy as np
h=sys.argv[1] if len(sys.argv)>1 else 'v';D=sys.argv[2] if len(sys.argv)>2 else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b';I=dict(v=range(8),c=range(8,16),all=range(16))[h];Z=[];ids=[];N=None;ref=[];miss=[]
for i in I:
    f=f'{D}/rq373_{i}.jsonl.kl.npz'
    if not os.path.exists(f): miss.append(i);continue
    z=np.load(f);n=json.loads(str(z['names'][0]));N=N or n;assert n==N;Z.append(z['kl'][0].astype(float));ids.append(str(z['rids'][0]));ref.append(float(np.nanmean(z['ref'][0])));r=os.path.join(D,f'rq373r_{i}.jsonl.kl.npz')
if miss: print('MISSING texts',miss,'- no verdict from a part')
if not Z: sys.exit('nothing to read')
DEAD={N[k]:[ids[t] for t,z in enumerate(Z) if (np.isfinite(z[0])&~np.isfinite(z[k])).any()] for k in range(len(N))};DEAD={a:v for a,v in DEAD.items() if v};print('COLLAPSED (KL not finite inside the text; p181): an arm here has no ratio, its cells read nan:',DEAD or 'none')
for k,a in enumerate(N):
    if a in DEAD:
        for z in Z: z[k]=np.where(np.isfinite(z[0]),np.nan,np.nan)
X=np.stack([np.where([N[k] in DEAD for k in range(len(N))],np.nan,np.nansum(z,1)) for z in Z]);T=[int(np.isfinite(z[1]).sum()) for z in Z];ix={n:i for i,n in enumerate(N)};n=len(X);W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);S=W@X
print(n,'texts; exact row against the model itself, mean KL',np.round(ref,5).tolist(),'\nm nats a token, all texts');wd=(8,6,4,3,2);sm=1e3/sum(T)
for r in '19': print(' ','every write' if r=='1' else 'once in 9  ',{a:round(float(X[:,ix[a]].sum()*sm),3) for a in N if a.endswith('/'+r)})
def table(title,cells):
    print('\n'+title);P=np.array([X[:,ix[a]].sum()/X[:,ix[b]].sum() for _,a,b in cells]);B=np.log(np.stack([S[:,ix[a]]/S[:,ix[b]] for _,a,b in cells],1));se=B.std(0).clip(1e-9);q=np.quantile((abs(B-np.log(P))/se).max(1),.95);out={}
    for k,(t,a,b) in enumerate(cells):
        lo,hi=np.exp(np.percentile(B[:,k],[2.5,97.5]));l,u=P[k]*np.exp([-q*se[k],q*se[k]]);e=X[:,ix[a]]/X[:,ix[b]];v='LOWER' if u<1 else 'HIGHER' if l>1 else 'open';out[t]=(P[k],l,u);print(f'  {t:28s} {P[k]:.3f}  95 % [{lo:.3f}, {hi:.3f}]  simultaneous [{l:.3f}, {u:.3f}] {v:6s} by text {(e<1).sum()} of {n} below 1, geometric mean {np.exp(np.log(e).mean()):.3f}, {np.round(e,2).tolist()}')
    return out
table('STOCHASTIC / NEAREST',[(f'{b} bit, '+('every write' if r=='1' else 'once in 9'),f's{b}/{r}',f'n{b}/{r}') for r in '19' for b in wd])
print()
for a,t in(('n4/1','the same numbers twice: bounds the arithmetic of the batch only; 1.0000 says nothing about the chance in one rounding history'),('s4/1','other draws of the same arm: the chance of ONE stochastic run, the floor for the ratios above')): d=X[:,ix[a+'+']]/X[:,ix[a]];print(f"DUPLICATE {a}+ / {a}: {X[:,ix[a+'+']].sum()/X[:,ix[a]].sum():.4f}, by text {np.round(d,4).tolist()}  ({t})")
table('2 BIT, engine dither (d) in the comparison',[(f'{a}2 / {b}2, '+('every write' if r=='1' else 'once in 9'),f'{a}2/{r}',f'{b}2/{r}') for r in '19' for a,b in('dn','sd')])
table('EVERY WRITE / ONCE IN 9 at equal rounding',[(f'{k}{b}',f'{k}{b}/1',f'{k}{b}/9') for k in 'ns' for b in wd])
E=[0,64,256,1024,2048,3072];print('\nBY TOKEN WINDOW, stochastic / nearest (m nats a token of nearest)')
for r in '19':
    for b in wd:
        o=[]
        for u,v in zip(E,E[1:]): s,m=(sum(np.nansum(z[ix[f'{k}{b}/{r}'],u:v]) for z in Z) for k in 'sn');c=sum(int(np.isfinite(z[1,u:v]).sum()) for z in Z);o.append(f'{u}-{v}: {s/m:.2f} ({1e3*m/c:.2f})' if c and m>0 else f'{u}-{v}: -')
        print(f"  {b} bit {'every write' if r=='1' else 'once in 9  '}",'  '.join(o))
Q=[(i,f'{D}/rq373r_{i}.jsonl.kl.npz') for i in I if os.path.exists(f'{D}/rq373r_{i}.jsonl.kl.npz') and i not in miss]
if Q:
    print(f'\nENGINE ROUNDING WITH RSR (r), {len(Q)} texts, pooled ratio, no interval: r / n and s / r; link = n8 of that batch / n8 of the main batch');K=[i for i in I if i not in miss];V={}
    for i,f in Q: z=np.load(f);m=json.loads(str(z['names'][0]));x=np.nansum(z['kl'][0].astype(float),1);[V.setdefault(a,[]).append((x[k],X[K.index(i)])) for k,a in enumerate(m)]
    s=lambda a:sum(p for p,_ in V[a]);t=lambda a:sum(q[ix[a]] for _,q in V['exact'])
    for r in '19': print('  ','every write' if r=='1' else 'once in 9  ',{b:(round(float(s(f'r{b}/{r}')/t(f'n{b}/{r}')),3),round(float(t(f's{b}/{r}')/s(f'r{b}/{r}')),3)) for b in wd},'link',round(float(s(f'n8/{r}')/t(f'n8/{r}')),3))
