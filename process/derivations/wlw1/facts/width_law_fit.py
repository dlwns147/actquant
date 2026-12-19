import numpy as np,glob,os,itertools
tok=[1024,2048,4096,8192]
R={}
for f in sorted(glob.glob('results/data/stat_*.npz')):
    n=os.path.basename(f)[5:-4]
    if n.startswith('F32'): continue
    b=f'results/data/bits_{n}.npy'
    if not os.path.exists(b): b=f'results/plans/{n}.npy'
    z=np.load(f);k=z['key'];v=z['val']
    bits=np.load(b).reshape(24,32)
    s2=np.clip(v[:,:,3]**2,1e-9,1-1e-12); L=np.log(s2/(1-s2))   # logit of sin^2 = log tan^2
    out={}
    for t in tok:
        m=k[:,1]==t
        out[t]=np.stack([np.median(L[m&(k[:,2]==l)],0) for l in range(24)])
    R[n]=(bits,out)
names=list(R); print(names)
W=np.stack([R[n][0] for n in names])            # plan,24,32
for t in tok:
    D=np.stack([R[n][1][t] for n in names])
    print('tok',t,'median tan2 by width',{w:round(float(np.exp(np.median(D[W==w]))),3) for w in(2,3,4,6,8)})
    # same width: spread across plans
    sd=[np.std(D[W[:,l,h]==w,l,h]) for l in range(24) for h in range(32) for w in(2,3,4,6,8) if (W[:,l,h]==w).sum()>=3]
    print('  same head+width sd of log tan2 across plans: median',round(np.median(sd),3))
    for a,b in((2,3),(3,4),(2,4),(4,6),(6,8)):
        r=[D[W[:,l,h]==a,l,h].mean()-D[W[:,l,h]==b,l,h].mean() for l in range(24) for h in range(32) if (W[:,l,h]==a).any() and (W[:,l,h]==b).any()]
        if len(r)>3: print(f'  {a}->{b}: n={len(r)} log tan2 drop per bit, quartiles',np.round(np.percentile(r,[25,50,75])/(b-a),2),' (4^-b law 1.39, 2^-b law 0.69)')
# time law
for w in(2,3,4,6,8):
    print('width',w,'log tan2 growth per doubling of time',[round(float(np.median((np.stack([R[n][1][t2] for n in names])-np.stack([R[n][1][t1] for n in names]))[W==w])),2) for t1,t2 in zip(tok,tok[1:])])
# mix of 8 bit heads
