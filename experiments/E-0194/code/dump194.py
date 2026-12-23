"""dump194.py OUT_PREFIX SPEC SET LAYER HEADS LO HI [B]: per text q, k, v, decay, gate, exact readout of the heads and d H / d readout (H = log summed p(</think>), all later paths), p(close); one npz per text. For step 11: which earlier tokens a head reads when it holds the closing back"""
import sys,os,time,types,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import grad194 as G
out,sp,st,L,hs,lo,hi=sys.argv[1:8];L=int(L);h=[int(x) for x in hs.split('+')];B=int(sys.argv[8]) if len(sys.argv)>8 else 4;m=G.load();X=G.rows(sp,st)[int(lo):int(hi)];S0=G.Scan;R={}
class Sc:
    @staticmethod
    def apply(q,k,v,g,be,co):
        o=S0.apply(q,k,v,g,be,co*0)
        if int(co[0,0])!=L or 'e' not in R: return o
        n=q.shape[1]//32;ix=(torch.arange(n,device=q.device)[:,None]*32+torch.tensor(h,device=q.device)).reshape(-1);f=lambda z:z[:,ix].detach().float().cpu().numpy().reshape(len(z),n,len(h),*z.shape[2:]);R['d']=dict(q=f(q),k=f(k),v=f(v),g=f(g),be=f(be),o=f(o.detach()));return o.index_add(1,ix,R['e'])
G.Scan=Sc;md=m.model;md.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False));md.train()
for i in range(0,len(X),B):
    t0=time.time();x=X[i:i+B];b=len(x);q=[(y['prompt_ids'],y['hist'][:y['meta']['think'] or len(y['hist'])]) for y in x];T=max(len(u)+len(w) for u,w in q);I=torch.zeros(b,T,dtype=torch.long);M=torch.zeros(b,T-1)
    for r,(u,w) in enumerate(q): I[r,:len(u)+len(w)]=torch.tensor(u+w);M[r,len(u)-1:len(u)+len(w)-1]=1
    I,M=I.to('cuda'),M.to('cuda')
    for j in range(24): G.CO[j]=torch.full((3,b,32),float(j),device='cuda')
    R.clear();R['e']=torch.zeros(T-1,b*len(h),128,device='cuda',requires_grad=True);y=md(inputs_embeds=md.embed_tokens(I[:,:-1]),use_cache=False).last_hidden_state;c=[G.ck.checkpoint(G.tail,m,y[:,a:a+512],I[:,1+a:513+a],use_reentrant=False)[0] for a in range(0,T-1,512)];pc=torch.cat(c,1);H=torch.logsumexp(pc.masked_fill(M==0,-1e9),1);g=torch.autograd.grad(H.sum(),R['e'])[0].reshape(T-1,b,len(h),128).cpu().numpy();d=R['d']
    for r,(u,w) in enumerate(q): n=len(u)+len(w)-1;np.savez(f'{out}_{x[r]["rid"].replace("#","_").replace("@","_")}.npz',**{a:z[:n,r].astype(np.float32) for a,z in d.items()},grad=g[:n,r],pc=pc[r,:n].detach().float().cpu().numpy(),ids=np.array(u+w),np0=len(u),H=float(H[r]),rid=x[r]['rid'])
    print(i,len(X),'tokens',T,f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB',flush=True)
print('ok');open(out+'.done','w').write('ok')
