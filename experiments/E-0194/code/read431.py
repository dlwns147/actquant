"""read431.py (host; step 431): FROZEN 2027-01-02 12:2x before any output but the smoke's checks
QUESTION  is the swallowed net change of slow heads (step 430) present in the method's own state code W1 at 6 4 3 2 bit, and is the published remedy enough
MEASURES  slow tenth = the 77 heads of smallest -log a over the texts of step 430 (the gates do not depend on any rounding); tokens after 1,024; texts resampled 10,000 times, 95 %. rho = forgetting undone, loss = -omega = writing lost (E ~ rho G + omega N, stored state), s = -<e, B - d> / |B - d|^2 = share of a step's net change lost in the matrix, state error |E|^2 / |S|^2 and stored-state read error as sums over the heads
  1 PRESENT at width b: loss(W1, b) - loss(W1, 8) at least .05 with the interval above 0. ABSENT if at no width of 6 4 3 2
  2 PUBLISHED REMEDY ENOUGH at a width where present: W1s (or W1z) has |rho| and |loss| at most half of W1's AND read error not above W1's (ratio's upper end <= 1). Less loss but more read error = the GAP: bias against noise
  3 ROOM: read error of W1c (ideal carry) / W1; >= .9 at every width: no code of this kind can help, told so
CAUTION  E is linear in G and N only while small; at 2 and 3 bit rho and omega are a projection, |E|^2 explained is printed (R2). One fixed width from the prompt on, not the falling schedule
Forecast (lead): present from 4 bit down; W1s and W1z remove the loss and multiply the read error by more than 5; W1c under .3; once in 9 loses less than W1 at every width"""
import sys,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';g30=[np.load(B+f'rq430_{i}.jsonl.sg430.npz')['ga'].sum((0,2)) for i in range(8)];ga=sum(g30);slow=np.argsort(-ga[:,0]/ga[:,1])[:77];print('slow tenth: half life >=',round(float(np.log(2)/(-ga[:,0]/ga[:,1])[slow].max())),'tokens');g=np.random.default_rng(431);KEEP={}
for b in(8,6,4,3,2):
    Z=[np.load(B+f'rq431_{b}_{i}.jsonl.sg431.npz') for i in(0,1)];A=Z[0]['arms'].tolist();assert all(int(z['bits'])==b for z in Z);cat=lambda k:np.concatenate([z[k][:,:,:,1:].sum(3) for z in Z]);rt,sl=cat('rt'),cat('sl');n=len(rt);W=np.concatenate([np.ones((1,n)),g.multinomial(n,[1/n]*n,10000)])
    def bt(f,x,h): y=x[:,:,h];return np.concatenate([f((w@y.reshape(n,-1)).reshape(len(w),*y.shape[1:])) for w in np.array_split(W,40)])
    def co(s): EG,GG,EN,NN,GN=(s[...,i] for i in(3,4,5,6,7));d=GG*NN-GN**2;r,o=(EG*NN-EN*GN)/d,(EN*GG-EG*GN)/d;return np.stack([r.mean(-1),-o.mean(-1),(r*EG+o*EN).sum(-1)/s[...,0].sum(-1)],-1)
    er=lambda s:np.stack([s[...,0].sum(-1)/s[...,2].sum(-1),s[...,8].sum(-1)/s[...,10].sum(-1)],-1);sh=lambda r:(-(r[...,2]-r[...,0])/(r[...,1]+r[...,3]-2*r[...,4])).mean(-1)
    for h,nm in((slow,'slow tenth'),(np.arange(768),'all heads')):
        W_=W
        if nm=='all heads': W=W[:501]
        c,e,s=bt(co,sl,h),bt(er,sl,h),bt(sh,rt,h);W=W_;KEEP[b,nm]=(c,e,s);q=lambda x,f='.3f':f'{x[0]:{f}} [{np.quantile(x[1:],.025):{f}}, {np.quantile(x[1:],.975):{f}}]';i0=A.index('W1');print(f'\n== {b} bit, {nm}, {n} texts')
        for i,a in enumerate(A): print(f'  {a:3s} rho {q(c[:,i,0])} loss {q(c[:,i,1])} R2 {c[0,i,2]:.2f} | net change lost a step {q(s[:,i])} | state error {e[0,i,0]:.4f} read error {e[0,i,1]:.4f}, / W1 {q(e[:,i,1]/e[:,i0,1])}')
        if nm=='slow tenth' and b<8:
            d=c[:,i0,1]-KEEP[8,nm][0][:,i0,1];lo=np.quantile(d[1:],.025);pr=d[0]>=.05 and lo>0;print('  VERDICT 1: loss W1 over 8 bit',q(d),'PRESENT' if pr else 'not shown')
            for a in('W1s','W1z'): i=A.index(a);half=(np.abs(c[0,i,:2])<=.5*np.abs(c[0,i0,:2])).all();up=np.quantile(e[1:,i,1]/e[1:,i0,1],.975);print(f'  VERDICT 2 {a}: half the loss {half}, read error no more {up<=1}')
