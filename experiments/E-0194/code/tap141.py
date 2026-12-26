"""tap141.py: what joint141.py measures. At every token position p = the token just read:
  kl_u, kl_e [text, arm, p] = KL(U || arm), KL(E || arm) of the next-token distribution, full vocabulary (NaN before the prompt's end)
  rd [text, arm, s, window, layer, head, 2] = sums over the window (0-64, 64-256, 256-1,024, 1,024-2,048 tokens after s) of |o_arm - o_U|^2 and |o_U|^2, o = the head's read (own queries: also what the layers below changed)
  err [text, S<s> arm, layer, head] = relative squared error of the one conversion 8 bit -> end plan"""
import numpy as np,torch
W=((0,64),(64,256),(256,1024),(1024,2048))
class T: num=None;kl=None;acc=None;ar=[];K=0;s=[];ru=re=None;prev=None;rows=[];n=0
def install(rows,R):
    T.rows=rows;j=[x['meta']['j'] for x in rows];T.K=K=next((i for i in range(1,len(j)) if j[i]=='E'),len(j));T.ar=j[:K];assert j==T.ar*(len(j)//K) and T.ar[:2]==['E','U'] and all(rows[i][q]==rows[i-i%K][q] for i in range(len(rows)) for q in('prompt_ids','hist','n_end'));T.s=sorted({int(a[1:]) for a in T.ar if a[0] in 'SKC' and a[1:]!='0'});T.prev=R.ls126.step_ls;R.ls126.step_ls=step_ls
def alloc(dev,m):
    """before the graph is captured"""
    T.num=torch.zeros(24,m,32,2,device=dev);i=torch.arange(m,device=dev);T.ru=i//T.K*T.K+1;T.re=i//T.K*T.K
def step_ls(GS,s,j,*a,**k):
    """inside the captured graph: fixed buffers only"""
    r=T.prev(GS,s,j,*a,**k);m=a[10]
    x=a[5].view(m,32,-1).float();y=x[T.ru];T.num[j].copy_(torch.stack([(x-y).square().sum(-1),y.square().sum(-1)],-1));return r
def after(sl,st,toks,m):
    N=len(T.rows);live=[r for r in range(N) if sl.items[r] is not None];p=[int(sl.lens[r]) for r in live];lg=st(sl,toks,m);dev=lg.device;l=torch.log_softmax(lg.reshape(N,-1).float(),-1)
    if T.kl is None: T.end=max(len(x['prompt_ids'])+x['n_end']-1 for x in T.rows);T.kl=torch.full((2,N,T.end),float('nan'),device=dev);T.acc=torch.zeros(N,len(T.s),len(W)+1,24,32,2,device=dev,dtype=torch.float64)
    i,q=torch.tensor(live,device=dev),torch.tensor(p,device=dev)
    for z,ref in enumerate((T.ru,T.re)): T.kl[z,i,q]=torch.cat([(y.exp()*(y-l[b:b+16].double())).sum(-1).float() for b in range(0,N,16) for y in(l[ref[b:b+16]].double(),)])[i]
    x=T.num.transpose(0,1)[i].double()
    for k,s in enumerate(T.s):
        w=[next((c for c,(u,v) in enumerate(W) if u<=a-s<v),len(W)) for a in p]
        if min(w)<len(W): T.acc[i,k,torch.tensor(w,device=dev)]+=x
    T.n+=1;return lg
def finish(out,rows,L,Wb,m,kvfree,stfree):
    N=len(rows);K=T.K;f=lambda x:x.cpu().numpy().reshape(N//K,K,*x.shape[1:]);ku,ke=f(T.kl[0]),f(T.kl[1]);ar=T.ar;p=[len(x['prompt_ids']) for x in rows[::K]];bad=[];late=[k for k,a in enumerate(ar) if a[0]=='S' and a!='S0'];err=np.stack([Wb.sw[t*K+k]['E'] for t in range(N//K) for k in late]).reshape(N//K,len(late),24,32);bits=np.asarray(Wb.bits)
    low=bits[:,1]<bits[:,0];med=[float(np.median(err[:,:,low&(bits[:,1]==w)])) for w in np.unique(bits[:,1][low])];print(f'[r141] texts {N//K}, arms {ar}, m {m}; bytes freed: state {stfree}, KV {kvfree} ({kvfree/stfree-1:+.3%}); conversion 8 -> 3 bit, relative squared error, median {med}; mean KL to U {dict(zip(ar,np.nanmean(ku,(0,2)).round(5).tolist()))}; to E {dict(zip(ar,np.nanmean(ke,(0,2)).round(5).tolist()))}',flush=True)
    if not(.02<med[0]<.09): bad.append(('conversion error',med))
    for t in range(N//K):
        for k,a in enumerate(ar):
            x=ku[t,k];s=int(a[1:]) if a[0] in 'SKC' else 0;l=L[t*K+k]
            if not(np.isnan(x[:p[t]]).all() and np.isfinite(x[p[t]:]).all()): bad.append(('positions',t,a))
            if a=='U' and np.nanmax(np.abs(x))!=0: bad.append(('U is not its own reference',t))
            if s and np.abs(x[p[t]:s]).max()!=0: bad.append((a,'is not U before s',t,float(np.abs(x[p[t]:s]).max())))
            if a[0] in 'SKC' and not x[max(s,256 if a=='K0' else p[t]):].mean()>1e-7: bad.append((a,'changed nothing',t))
            if s and (l.sx if a[0]=='S' else l.first)!=s: bad.append((a,'switched at',l.sx,l.first))
            if a[0] in 'KC' and l.a!=m: bad.append((a,'2-bit blocks',l.a))
    np.savez_compressed(out+'.r141.npz',kl_u=ku,kl_e=ke,rd=f(T.acc[:,:,:len(W)]).astype(np.float32),arms=ar,s=T.s,windows=W,plen=p,rids=[x['group'] for x in rows[::K]],err=err,err_arms=[ar[k] for k in late],bits=bits,m=m,kvfree=kvfree,stfree=stfree);print('[r141] '+('replay checks pass' if not bad else f'FAIL {bad[:6]}'),flush=True);return bad
